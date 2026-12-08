"""Analysis of the NACS pilot (plan sections 4.5-4.6).

Reads runs/{main,scale}/<arm>/<set>_s<seed>/{final.csv,anytime.csv,meta.json,contention.json}
and writes to results/:
  summary.md                   all tables + go/no-go verdict
  main_table.csv               mean gap (mean +- s.e. over seeds) per set x arm, at equal samples
  paired_equal_samples.csv     W/T/L + Wilcoxon of every arm vs each reference arm (final costs)
  paired_equal_time.csv        same, both methods truncated at the faster one's wall-clock
  anytime_<set>_<x>.png        mean gap vs samples / vs seconds for the core arms
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

SET_NAMES = {"A": "Pilot A (CVRP100, in-distribution)", "B": "Pilot B (CVRP200, shift)"}
BATCH = {"A": 64, "B": 32}
REFS = ["eas-lora", "eas-lay", "eas-lay-orig", "eas-restarts"]
CORE = ["eas-lora", "nacs-lora", "eas-lay", "nacs-lay", "eas-restarts"]
# fixed entity -> categorical slot (reference palette, light mode), never re-cycled
COLORS = {"eas-lora": "#257de0", "nacs-lora": "#f47230", "eas-lay": "#00b894", "nacs-lay": "#f2a600",
          "eas-restarts": "#ee7fac"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"


def load(runs, phase):
    finals, anys, metas = [], [], []
    for f in sorted(glob.glob(os.path.join(runs, phase, "*", "*_s*", "final.csv"))):
        d = os.path.dirname(f)
        arm = os.path.basename(os.path.dirname(d))
        set_name, seed = os.path.basename(d).rsplit("_s", 1)
        fr = pd.read_csv(f)
        fr["arm"], fr["set"], fr["seed"] = arm, set_name, int(seed)
        finals.append(fr)
        ar = pd.read_csv(os.path.join(d, "anytime.csv"))
        ar["arm"], ar["set"], ar["seed"] = arm, set_name, int(seed)
        anys.append(ar)
        m = json.load(open(os.path.join(d, "meta.json")))
        c = json.load(open(os.path.join(d, "contention.json"))) if os.path.exists(os.path.join(d, "contention.json")) else {}
        ep = m.get("episodes") or []
        metas.append(dict(arm=arm, set=set_name, seed=int(seed), runtime_s=m["runtime_s"],
                          time_back_s=sum(e["time_back_s"] for e in ep) if ep else 0.0,
                          time_level1_s=sum(e["time_level1_s"] for e in ep) if ep else np.nan,
                          back_decodes=ep[0]["back_decodes"] if ep else 0,
                          free_rows=ep[0]["free_rows"] if ep else np.nan,
                          forced_rows=ep[0]["forced_rows"] if ep else np.nan,
                          contention=c.get("samples_with_foreign", 0), contention_samples=c.get("samples", 0),
                          gpu=c.get("gpu", "")))
    if not finals:
        return None, None, None
    final = pd.concat(finals)
    for col in ("diversity_jaccard", "segment_cost_mean", "segment_cost_min"):
        if col not in final:
            final[col] = np.nan
    return final, pd.concat(anys), pd.DataFrame(metas)


def se(x):
    x = np.asarray(x, float)
    return float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def main_table(final, meta, anyt):
    per_seed = final.groupby(["set", "arm", "seed"]).agg(gap=("gap", "mean"),
                                                         div=("diversity_jaccard", "mean")).reset_index()
    wall = anyt.groupby(["set", "arm", "seed", "instance_id"]).wallclock_s.max().reset_index()
    wall["batch"] = wall.instance_id // wall.set.map(BATCH)
    wall = wall.groupby(["set", "arm", "seed", "batch"]).wallclock_s.first().groupby(
        ["set", "arm", "seed"]).mean().rename("sec_per_batch").reset_index()
    samples = anyt.groupby(["set", "arm"]).budget_samples.max().rename("samples_per_inst").reset_index()
    per_seed = per_seed.merge(wall, on=["set", "arm", "seed"], how="left")
    rows = []
    for (s, a), g in per_seed.groupby(["set", "arm"]):
        m = meta[(meta.set == s) & (meta.arm == a)]
        rows.append(dict(set=s, arm=a, n_seeds=len(g), gap_pct=100 * g.gap.mean(), gap_se_pct=100 * se(g.gap),
                         sec_per_batch=g.sec_per_batch.mean(),
                         back_share=float((m.time_back_s / m.runtime_s).mean()) if len(m) else np.nan,
                         back_decodes=m.back_decodes.mean() if len(m) else np.nan,
                         diversity=g["div"].mean(), contention_runs=int((m.contention > 0).sum())))
    t = pd.DataFrame(rows).merge(samples, on=["set", "arm"], how="left")
    return t.sort_values(["set", "gap_pct"])


def cost_at_time(anyt, T):
    """anyt: rows of one (arm, set, seed); T: Series instance_id -> time budget.
    Cost at the last checkpoint with wallclock <= T (the first checkpoint if none, flagged)."""
    a = anyt.merge(T.rename("T"), left_on="instance_id", right_index=True)
    ok = a[a.wallclock_s <= a["T"] + 1e-9]
    last = ok.sort_values("iteration").groupby("instance_id").tail(1).set_index("instance_id")
    out = last[["cost", "gap"]].reindex(T.index)
    missing = out.cost.isna()
    if missing.any():
        first = a.sort_values("iteration").groupby("instance_id").head(1).set_index("instance_id")
        out.loc[missing] = first.loc[missing[missing].index, ["cost", "gap"]]
    return out, int(missing.sum())


def paired(final, anyt, equal_time):
    rows = []
    for s in sorted(final.set.unique()):
        for ref in REFS:
            for arm in sorted(final[final.set == s].arm.unique()):
                if arm == ref:
                    continue
                xs, ys, n_missing = [], [], 0
                seeds = sorted(set(final[(final.set == s) & (final.arm == arm)].seed) &
                               set(final[(final.set == s) & (final.arm == ref)].seed))
                if not seeds:
                    continue
                for seed in seeds:
                    if equal_time:
                        ax = anyt[(anyt.set == s) & (anyt.arm == arm) & (anyt.seed == seed)]
                        ay = anyt[(anyt.set == s) & (anyt.arm == ref) & (anyt.seed == seed)]
                        tx = ax.groupby("instance_id").wallclock_s.max()
                        ty = ay.groupby("instance_id").wallclock_s.max()
                        T = np.minimum(tx, ty.reindex(tx.index))
                        cx, m1 = cost_at_time(ax, T)
                        cy, m2 = cost_at_time(ay, T)
                        n_missing += m1 + m2
                    else:
                        cx = final[(final.set == s) & (final.arm == arm) & (final.seed == seed)].set_index("instance_id")
                        cy = final[(final.set == s) & (final.arm == ref) & (final.seed == seed)].set_index("instance_id")
                    xs.append(cx[["cost", "gap"]])
                    ys.append(cy[["cost", "gap"]].reindex(cx.index))
                # per-instance costs averaged over the shared seeds
                x = pd.concat(xs).groupby(level=0).mean()
                y = pd.concat(ys).groupby(level=0).mean()
                d = (x.cost - y.cost).values
                tol = 1e-6 * y.cost.values
                win, loss = int((d < -tol).sum()), int((d > tol).sum())
                try:
                    p = float(wilcoxon(x.cost.values, y.cost.values).pvalue) if (win + loss) > 0 else 1.0
                except ValueError:
                    p = 1.0
                gx, gy = 100 * x.gap.mean(), 100 * y.gap.mean()
                rows.append(dict(set=s, arm=arm, ref=ref, seeds=len(seeds), gap_arm_pct=gx, gap_ref_pct=gy,
                                 rel_gap_reduction=(gy - gx) / gy if gy else np.nan, win=win,
                                 tie=len(d) - win - loss, loss=loss, wilcoxon_p=p,
                                 truncated_before_first_ckpt=n_missing))
    return pd.DataFrame(rows)


def mean_curve(anyt, arms, s, xcol, grid):
    """Mean gap over instances and seeds at each grid value (step function per instance)."""
    out = {}
    for arm in arms:
        a = anyt[(anyt.set == s) & (anyt.arm == arm)]
        if a.empty:
            continue
        vals = []
        for (seed, iid), g in a.groupby(["seed", "instance_id"]):
            g = g.sort_values(xcol)
            idx = np.searchsorted(g[xcol].values, grid, side="right") - 1
            v = np.where(idx >= 0, g.gap.values[np.clip(idx, 0, None)], np.nan)
            vals.append(v)
        out[arm] = 100 * np.nanmean(np.array(vals, float), axis=0)
    return out


def plot_curves(anyt, s, xcol, path, title_suffix, arms=CORE):
    a = anyt[(anyt.set == s) & (anyt.arm.isin(arms))]
    if a.empty:
        return
    xmax = a[xcol].max()
    xmin = a.groupby("arm")[xcol].min().max()
    grid = np.linspace(xmin, xmax, 120)
    curves = mean_curve(anyt, arms, s, xcol, grid)
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    ends = []
    for arm in arms:
        if arm not in curves:
            continue
        y = curves[arm]
        ax.plot(grid, y, color=COLORS.get(arm, TEXT2), lw=2, label=arm)
        last = np.where(~np.isnan(y))[0]
        if len(last):
            ends.append([y[last[-1]], arm, grid[last[-1]]])
    ax.set_xlabel("sampled solutions per instance" if xcol == "budget_samples" else "wall-clock per batch (s)",
                  color=TEXT2)
    ax.set_ylabel("mean gap to HGS (%)", color=TEXT2)
    ax.set_title(f"{SET_NAMES.get(s, s)}: {title_suffix}", color=TEXT, fontsize=10, loc="left")
    ax.grid(True, color=GRID, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)
    lo = np.nanmin([np.nanmin(c) for c in curves.values()])
    hi = np.nanmax([np.nanpercentile(c, 90) for c in curves.values()])
    pad = 0.06 * (hi - lo) if hi > lo else 0.1
    ax.set_ylim(lo - pad, hi + pad)
    # end labels, pushed apart so they never overlap (min spacing ~ 4.5% of the axis height)
    ends.sort(key=lambda e: e[0])
    gap = 0.045 * (hi - lo + 2 * pad)
    for k in range(1, len(ends)):
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + gap)
    for ylab, arm, xend in ends:
        ax.annotate(arm, (xend, ylab), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=7.5, color=TEXT)
    ax.set_xlim(grid[0], grid[-1] * 1.12)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def md(df, floatfmt=".4f"):
    return df.to_markdown(index=False, floatfmt=floatfmt) if len(df) else "_(no data)_"


def verdict(pt_time, pe_samples, scale_pt, main_t):
    """Plan 4.6, on Pilot B. Primary NACS arm = the validation-tuned nacs-lora."""
    lines = []

    def get(df, arm, ref, s="B"):
        r = df[(df.set == s) & (df.arm == arm) & (df.ref == ref)]
        return r.iloc[0] if len(r) else None

    def beats(r, need_rel=True):
        return r is not None and r.wilcoxon_p < 0.01 and r.win > r.loss and (
            not need_rel or r.rel_gap_reduction >= 0.10)

    cands = [a for a in main_t[main_t.set == "B"].arm if a.startswith("nacs-lora")
             and not a.endswith(("-shared", "-fresh"))]
    best = None
    if cands:
        best = main_t[(main_t.set == "B") & (main_t.arm.isin(cands))].sort_values("gap_pct").arm.iloc[0]
    for arm, label in (("nacs-lora", "validation-tuned NACS-LoRA (primary)"),
                       (best, f"best NACS-LoRA variant on Pilot B ({best}; selected on the test set)")):
        if arm is None:
            continue
        rs = {ref: get(pt_time, arm, ref) for ref in ("eas-lora", "eas-lay", "eas-lay-orig", "eas-restarts")}
        go = all(beats(rs[r]) for r in ("eas-lora", "eas-lay", "eas-lay-orig")) and beats(rs["eas-restarts"], False)
        lines.append(f"- **{label}**: at equal wall-clock on Pilot B -> " + ", ".join(
            f"vs {ref}: {'n/a' if r is None else f'{100 * r.rel_gap_reduction:+.1f}% rel. gap, W/T/L {r.win}/{r.tie}/{r.loss}, p={r.wilcoxon_p:.2g}'}"
            for ref, r in rs.items()) + f". **Go criterion met: {go}**")
    if scale_pt is not None and len(scale_pt):
        sc = scale_pt[(scale_pt.arm.str.startswith("nacs")) & (scale_pt.ref.isin(["eas-lora", "eas-lay"]))]
        if len(sc):
            ok = all(beats(r) for _, r in sc.iterrows())
            lines.append(f"- Scaling budget (1,000 it., Pilot B, equal wall-clock): NACS beats EAS-LoRA and EAS-Lay "
                         f"(p<0.01, >=10%): **{ok}**")
    sh = get(pe_samples, "nacs-lora", "eas-restarts")
    sh2 = pe_samples[(pe_samples.set == "B") & (pe_samples.arm == "nacs-lora-shared") & (pe_samples.ref == "eas-restarts")]
    nn = pe_samples[(pe_samples.set == "B") & (pe_samples.arm == "nacs-lora")]
    if sh is not None:
        lines.append(f"- No-go check (equal samples, Pilot B): nacs-lora vs eas-restarts p={sh.wilcoxon_p:.2g}"
                     + (f"; nacs-lora-shared vs eas-restarts p={sh2.iloc[0].wilcoxon_p:.2g}" if len(sh2) else ""))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    os.makedirs(a.results, exist_ok=True)
    out = ["# NACS pilot: results\n",
           "Gaps are relative to HGS (PyHygese, 20 s per CVRP100 / 40 s per CVRP200 instance). "
           "Equal samples = same number of level-1 iterations (200, or 1,000 for scaling); "
           "equal wall-clock = both methods cut at the faster one's per-batch time (same batch size). "
           "Per-instance costs are averaged over seeds before the paired tests (Wilcoxon signed-rank, two-sided).\n"]

    final, anyt, meta = load(a.runs, "main")
    tuned = os.path.join(a.results, "tuned_configs.json")
    if os.path.exists(tuned):
        out.append("## Tuned configurations (validation sets)\n\n```json\n" + open(tuned).read() + "\n```\n")
    if final is None:
        out.append("_No main runs yet._")
        open(os.path.join(a.results, "summary.md"), "w").write("\n".join(out))
        return
    mt = main_table(final, meta, anyt)
    mt.to_csv(os.path.join(a.results, "main_table.csv"), index=False)
    out.append("## Main runs (200 level-1 iterations)\n\n" + md(mt) + "\n")
    pe = paired(final, anyt, equal_time=False)
    pt = paired(final, anyt, equal_time=True)
    pe.to_csv(os.path.join(a.results, "paired_equal_samples.csv"), index=False)
    pt.to_csv(os.path.join(a.results, "paired_equal_time.csv"), index=False)
    for name, df in (("equal samples", pe), ("equal wall-clock", pt)):
        for ref in ("eas-lora", "eas-lay"):
            sub = df[df.ref == ref].drop(columns=["ref"]).sort_values(["set", "gap_arm_pct"])
            out.append(f"### Paired vs {ref}, {name}\n\n" + md(sub) + "\n")
    for s in sorted(final.set.unique()):
        for xcol, suf in (("budget_samples", "samples"), ("wallclock_s", "seconds")):
            plot_curves(anyt, s, xcol, os.path.join(a.results, f"anytime_{s}_{suf}.png"), f"anytime, vs {suf}")
            out.append(f"![anytime {s} {suf}](anytime_{s}_{suf}.png)\n")

    sfinal, sany, smeta = load(a.runs, "scale")
    spt = None
    if sfinal is not None:
        st = main_table(sfinal, smeta, sany)
        st.to_csv(os.path.join(a.results, "scale_table.csv"), index=False)
        spt = paired(sfinal, sany, equal_time=True)
        spt.to_csv(os.path.join(a.results, "scale_paired_equal_time.csv"), index=False)
        out.append("## Scaling budget (1,000 level-1 iterations, Pilot B)\n\n" + md(st) + "\n\n### Paired, equal wall-clock\n\n"
                   + md(spt.sort_values(["ref", "gap_arm_pct"])) + "\n")
        for xcol, suf in (("budget_samples", "samples"), ("wallclock_s", "seconds")):
            arms = sorted(sfinal.arm.unique(), key=lambda x: (x not in CORE, CORE.index(x) if x in CORE else 0))
            plot_curves(sany, "B", xcol, os.path.join(a.results, f"scale_B_{suf}.png"), f"1,000 iterations, vs {suf}",
                        arms=arms)
            out.append(f"![scale {suf}](scale_B_{suf}.png)\n")

    allmeta = pd.concat([meta.assign(phase="main")] + ([smeta.assign(phase="scale")] if smeta is not None and len(smeta) else []))
    cont = allmeta[allmeta.contention > 0]
    out.append("## GPU contention\n\n" + (md(cont[["phase", "set", "arm", "seed", "contention", "contention_samples", "gpu"]])
                                          if len(cont) else "No run saw another user's process on its GPU.") + "\n")
    out.append("## Go / no-go (plan 4.6)\n\n" + verdict(pt, pe, spt, mt) + "\n")
    open(os.path.join(a.results, "summary.md"), "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
