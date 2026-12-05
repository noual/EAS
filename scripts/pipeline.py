"""Autonomous NACS pilot pipeline (plan section 4.7, steps 1 and 5-7).

    nohup setsid python scripts/pipeline.py > $VOL/pipeline.log 2>&1 &

Phases (each idempotent: a job whose run_dir has final.csv + meta.json is skipped; Optuna
studies live in an sqlite DB and resume):
  P0  reproduction: original EAS-Lay / EAS-Emb (published hyperparameters) + sampling, Pilot A, seed 0
  P1  tuning of the flat arms on the validation sets: EAS-LoRA, EAS-Lay (ours, L=1)
  P2  tuning of NACS-LoRA, NACS-Lay (from the best flat lr/lambda/r) + EAS-with-restarts k grid
  P3  main runs: all arms x {Pilot A, Pilot B} x 3 seeds at 200 level-1 iterations
  P4  scaling budget: 1,000 iterations on Pilot B for EAS-LoRA, EAS-Lay, restarts, best NACS
  P5  analysis (scripts/analyze.py)

GPU policy: GPUs are shared with other users. A job starts on a GPU when none of our jobs is
on it and it has at least the job's memory requirement free (mem_mb, per instance set);
other users' processes seen during a job are recorded in run_dir/contention.json.
"""
import argparse
import json
import os
import pwd
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOL = "/mnt/volatile/users/nlallouet/nacs"
PY = os.path.join(VOL, "venv/bin/python")
RUNS = os.path.join(VOL, "runs")
OPTUNA_DIR = os.path.join(VOL, "optuna")  # one sqlite file per study (studies run in parallel threads)
STATUS = os.path.join(VOL, "pipeline_status.json")
MODEL = "trained_models/CVRP_100/ACTOR_state_dic.pt"
ME = os.getuid()

SETS = {
    # mem_mb: GPU memory to have free before starting a job (measured peak of the original
    # EAS-Lay, the most memory-hungry arm: ~19 GB for 64 x CVRP100, ~35 GB for 32 x CVRP200)
    "A": dict(path="instances/cvrp/vrp100_test_seed1234.pkl", n=256, batch=64, mem_mb=22000,
              refs="refs/hgs_vrp100_test_seed1234_first256.csv"),
    "B": dict(path="instances/cvrp/vrp200_test_small_seed1235.pkl", n=256, batch=32, mem_mb=39000,
              refs="refs/hgs_vrp200_test_small_seed1235_first256.csv"),
    # scaling budget (1,000 iterations): first 128 instances of Pilot B, to bound compute
    "Bscale": dict(path="instances/cvrp/vrp200_test_small_seed1235.pkl", n=128, batch=32, mem_mb=39000,
                   refs="refs/hgs_vrp200_test_small_seed1235_first256.csv"),
    "V100": dict(path="instances/cvrp/val/vrp100_val_seed4321.pkl", n=64, batch=64, mem_mb=22000,
                 refs="refs/hgs_vrp100_val_seed4321.csv"),
    "V200": dict(path="instances/cvrp/val/vrp200_val_seed4322.pkl", n=64, batch=32, mem_mb=39000,
                 refs="refs/hgs_vrp200_val_seed4322.csv"),
}
SEEDS = [0, 1, 2]
N_TRIALS = 15
BUDGET = 200
SCALE_BUDGET = 1000
L3_SCHEDULES = [[5, 5, 8], [2, 10, 10]]
RESTART_KS = [2, 4, 10, 20]
RESULTS = os.path.join(REPO, "results")
SMOKE = False
PUBLISHED = {"eas-lay": dict(lr=0.0041, lam=0.013), "eas-emb": dict(lr=0.0049, lam=0.0063)}

_print_lock = threading.Lock()
_status_lock = threading.Lock()


def log(*a):
    with _print_lock:
        print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def set_status(**kw):
    with _status_lock:
        s = {}
        if os.path.exists(STATUS):
            try:
                s = json.load(open(STATUS))
            except Exception:
                pass
        s.update(kw, updated=time.strftime("%Y-%m-%d %H:%M:%S"))
        json.dump(s, open(STATUS, "w"), indent=1)


# ---------------------------------------------------------------------------------------------
# GPUs
# ---------------------------------------------------------------------------------------------

def _smi(query, kind="gpu"):
    flag = "--query-gpu" if kind == "gpu" else "--query-compute-apps"
    r = subprocess.run(["nvidia-smi", f"{flag}={query}", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0:  # e.g. "Failed to initialize NVML: Driver/library version mismatch"
        raise RuntimeError(f"nvidia-smi rc={r.returncode}: {(r.stdout + r.stderr).strip()[:200]}")
    return [[x.strip() for x in line.split(",")] for line in r.stdout.strip().splitlines() if line.strip()]


_nvml_warned = False


def gpu_free_mb():
    """{gpu_index: free MB}. Falls back to the CUDA runtime (cudaMemGetInfo) when NVML is unusable,
    which happens after a driver upgrade until the kernel module is reloaded."""
    global _nvml_warned
    try:
        return {int(i): float(f) for i, f in _smi("index,memory.free")}
    except Exception as e:
        if not _nvml_warned:
            log("nvidia-smi unusable, reading free memory through CUDA instead:", e)
            _nvml_warned = True
    code = ("import json, torch; print(json.dumps([torch.cuda.mem_get_info(i)[0] / 2 ** 20 "
            "for i in range(torch.cuda.device_count())]))")
    r = subprocess.run([PY, "-c", code], capture_output=True, text=True, timeout=300,
                       env=dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID"))
    return {i: v for i, v in enumerate(json.loads(r.stdout.strip().splitlines()[-1]))}


def _owner(pid):
    try:
        return os.stat(f"/proc/{pid}").st_uid
    except Exception:
        return -1


def foreign_procs():
    """{gpu_index: [(pid, user, used_mb), ...]} for processes not owned by me."""
    uuid2idx = {u: int(i) for i, u in _smi("index,uuid")}
    res = {i: [] for i in uuid2idx.values()}
    for uuid, pid, mem in _smi("gpu_uuid,pid,used_memory", kind="apps"):
        uid = _owner(pid)
        if uid != ME:
            try:
                user = pwd.getpwuid(uid).pw_name
            except Exception:
                user = "?"
            res[uuid2idx[uuid]].append((int(pid), user, float(mem) if mem.replace(".", "").isdigit() else -1))
    return res


class GPUPool:
    def __init__(self, gpus, poll=120):
        self.gpus, self.poll = list(gpus), poll
        self.busy = set()
        self.lock = threading.Lock()
        self.waiting_logged = False

    def acquire(self, need_mb):
        """A GPU with none of our jobs on it and at least need_mb of free memory."""
        while True:
            with self.lock:
                try:
                    free = gpu_free_mb()
                except Exception as e:
                    log("cannot read GPU memory:", repr(e)[:300])
                    free = None
                if free is not None:
                    for g in self.gpus:
                        if g not in self.busy and free.get(g, 0) >= need_mb:
                            self.busy.add(g)
                            self.waiting_logged = False
                            return g
                    if not self.waiting_logged:
                        log(f"waiting for a GPU with {need_mb / 1000:.0f} GB free; free MB now:",
                            {g: free.get(g) for g in self.gpus}, "ours busy:", sorted(self.busy))
                        set_status(waiting_for_gpu=True)
                        self.waiting_logged = True
            time.sleep(self.poll)

    def release(self, g):
        with self.lock:
            self.busy.discard(g)
        set_status(waiting_for_gpu=False)


POOL = None


# ---------------------------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------------------------

def make_job(run_dir, set_name, seed, method_args, arm):
    s = SETS[set_name]
    args = ["-problem", "CVRP", "-model_path", MODEL, "-instances_path", s["path"],
            "-nb_instances", str(s["n"]), "-batch_size", str(s["batch"]), "-refs", s["refs"],
            "-seed", str(seed), "-arm", arm, "-run_dir", os.path.join(RUNS, run_dir)] + list(map(str, method_args))
    return dict(run_dir=os.path.join(RUNS, run_dir), args=args, name=run_dir, mem_mb=s["mem_mb"])


def job_done(job):
    return all(os.path.exists(os.path.join(job["run_dir"], f)) for f in ("final.csv", "meta.json"))


def read_meta(job):
    return json.load(open(os.path.join(job["run_dir"], "meta.json")))


def run_job(job, retries=5):
    if job_done(job):
        return read_meta(job)
    for attempt in range(retries):
        g = POOL.acquire(job["mem_mb"])
        os.makedirs(job["run_dir"], exist_ok=True)
        t0 = time.time()
        log(f"[gpu{g}] start {job['name']} (attempt {attempt + 1})")
        # Cap CPU threads: with PyTorch's default (one thread per core) two concurrent jobs oversubscribe
        # the CPU, and the EAS environment's CPU-indexed index_put (env.py:90) goes from ~0.3 ms to ~28 ms
        # per decoding step. Results are unaffected (all random draws and float math are on the GPU).
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
        contention = dict(samples=0, samples_with_foreign=0, max_foreign_mb=0.0, users=[], unmonitored_samples=0)
        try:
            with open(os.path.join(job["run_dir"], "stdout.log"), "w") as out:
                p = subprocess.Popen([PY, "-W", "ignore", "run_search.py"] + job["args"], cwd=REPO, env=env,
                                     stdout=out, stderr=subprocess.STDOUT)
                while p.poll() is None:
                    time.sleep(30)
                    try:
                        fp = foreign_procs().get(g, [])
                        contention["samples"] += 1
                        if fp:
                            contention["samples_with_foreign"] += 1
                            contention["max_foreign_mb"] = max(contention["max_foreign_mb"], sum(x[2] for x in fp))
                            contention["users"] = sorted(set(contention["users"]) | {x[1] for x in fp})
                    except Exception:
                        contention["unmonitored_samples"] += 1  # NVML unavailable
                rc = p.returncode
        finally:
            POOL.release(g)
        dt = time.time() - t0
        if rc == 0 and job_done(job):
            json.dump(dict(contention, gpu=g, job_seconds=dt),
                      open(os.path.join(job["run_dir"], "contention.json"), "w"), indent=1)
            m = read_meta(job)
            log(f"[gpu{g}] done  {job['name']} in {dt / 60:.1f} min, gap={100 * (m.get('mean_gap') or 0):.4f}%"
                + (f" (contention {contention['samples_with_foreign']}/{contention['samples']})"
                   if contention["samples_with_foreign"] else ""))
            return m
        tail = open(os.path.join(job["run_dir"], "stdout.log")).read()[-1500:]
        log(f"[gpu{g}] FAILED {job['name']} rc={rc}:\n{tail}")
        time.sleep(120)
    raise RuntimeError(f"job failed {retries} times: {job['name']}")


def run_jobs(jobs, workers=2):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        out = []
        for f in futs:
            try:
                out.append(f.result())
            except Exception as e:
                log("job error:", e)
                out.append(None)
        return out


# ---------------------------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------------------------

def nacs_args(adapter, lr, lam, schedule, r=8, alpha=16.0, back_mode="il", K_back=1, lr_back=None, tau=0.5,
              inherit_incumbent=0, child_init="fork", inherit_optimizer_state=1):
    return ["-method", "nacs", "-adapter", adapter, "-param_lr", lr, "-param_lambda", lam,
            "-schedule", ",".join(map(str, schedule)), "-lora_r", r, "-lora_alpha", alpha,
            "-back_mode", back_mode, "-K_back", K_back, "-lr_back", lr if lr_back is None else lr_back,
            "-tau", tau, "-inherit_incumbent", int(inherit_incumbent), "-child_init", child_init,
            "-inherit_optimizer_state", int(inherit_optimizer_state)]


def orig_args(method, budget=None):
    budget = budget or BUDGET
    if method == "sampling":
        return ["-method", "sampling", "-max_iter", budget]
    p = PUBLISHED[method]
    return ["-method", method, "-max_iter", budget, "-param_lr", p["lr"], "-param_lambda", p["lam"]]


def split(budget, outer):
    assert budget % outer == 0
    return [outer, budget // outer]


SCHEDULES_L2 = ["2,100", "4,50", "10,20", "20,10"]
DEFAULT_NACS = dict(schedule="10,20", back_mode="il", K_back=1, lr_back_mult=1.0)


# ---------------------------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------------------------

def tune(name, space, n_trials=None, enqueue=None, grid=None):
    n_trials = n_trials or N_TRIALS
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if grid is not None:
        sampler = optuna.samplers.GridSampler(grid, seed=0)
    else:
        sampler = optuna.samplers.TPESampler(seed=0, n_startup_trials=7)
    os.makedirs(OPTUNA_DIR, exist_ok=True)
    study = optuna.create_study(study_name=name, storage=f"sqlite:///{OPTUNA_DIR}/{name}.db", load_if_exists=True,
                                direction="minimize", sampler=sampler)
    # Trials left RUNNING by a killed pipeline are stale (only one pipeline runs at a time): mark them
    # FAIL so that samplers (notably GridSampler) do not treat their parameters as already evaluated.
    for t in study.trials:
        if t.state == optuna.trial.TrialState.RUNNING:
            study._storage.set_trial_state_values(t._trial_id, state=optuna.trial.TrialState.FAIL)
            log(f"tune {name}: marked stale running trial {t.number} as failed")
    if enqueue and len(study.trials) == 0:
        for e in enqueue:
            study.enqueue_trial(e)

    def objective(trial):
        method_args = space(trial)
        jobs = [make_job(f"tune/{name}/t{trial.number:03d}_{s}", s, 0, method_args, name) for s in ("V100", "V200")]
        metas = run_jobs(jobs)
        if any(m is None for m in metas):
            raise RuntimeError("tuning job failed")
        gaps = [m["mean_gap"] for m in metas]
        trial.set_user_attr("gap_V100", gaps[0])
        trial.set_user_attr("gap_V200", gaps[1])
        trial.set_user_attr("runtime_V100", metas[0]["runtime_s"])
        trial.set_user_attr("runtime_V200", metas[1]["runtime_s"])
        trial.set_user_attr("args", list(map(str, method_args)))
        return float(np.mean(gaps))

    def n_complete():
        return sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)

    attempts = 0
    while n_complete() < n_trials and attempts < n_trials + 10:
        attempts += 1
        study.optimize(objective, n_trials=1, catch=(RuntimeError,))
        if n_complete():
            log(f"tune {name}: {n_complete()}/{n_trials} complete, best {100 * study.best_value:.4f}% "
                f"{study.best_trial.params}")
    if not n_complete():
        raise RuntimeError(f"no completed trial for {name}")
    return study


def best_of(study):
    t = study.best_trial
    return dict(params=t.params, value=t.value, args=t.user_attrs["args"], number=t.number,
                gap_V100=t.user_attrs["gap_V100"], gap_V200=t.user_attrs["gap_V200"])


def phase_tuning():
    set_status(phase="P1 tuning flat arms")

    def space_lora(trial):
        lr = trial.suggest_float("lr", 1e-3, 3e-2, log=True)
        lam = trial.suggest_float("lam", 1e-3, 1e-1, log=True)
        r = trial.suggest_categorical("r", [4, 8, 16])
        scale = trial.suggest_categorical("scale", [1.0, 2.0, 4.0])
        return nacs_args("lora", lr, lam, [BUDGET], r=r, alpha=scale * r)

    def space_lay(trial):
        lr = trial.suggest_float("lr", 1e-3, 3e-2, log=True)
        lam = trial.suggest_float("lam", 1e-3, 1e-1, log=True)
        return nacs_args("lay", lr, lam, [BUDGET])

    with ThreadPoolExecutor(2) as ex:
        f1 = ex.submit(tune, "eas-lora", space_lora, enqueue=[dict(lr=0.0041, lam=0.013, r=8, scale=2.0)])
        f2 = ex.submit(tune, "eas-lay", space_lay, enqueue=[dict(lr=0.0041, lam=0.013)])
        s_lora, s_lay = f1.result(), f2.result()
    flat = dict(lora=best_of(s_lora), lay=best_of(s_lay))

    set_status(phase="P2 tuning NACS + restarts")

    def space_nacs(adapter, base):
        p = base["params"]

        def space(trial):
            sched = trial.suggest_categorical("schedule", SCHEDULES_L2)
            mode = trial.suggest_categorical("back_mode", ["il", "merge", "il+merge"])
            K = trial.suggest_categorical("K_back", [1, 5])
            mult = trial.suggest_float("lr_back_mult", 0.1, 10.0, log=True)
            tau = trial.suggest_float("tau", 0.1, 1.0) if "merge" in mode else 0.5
            kw = dict(r=p["r"], alpha=p["scale"] * p["r"]) if adapter == "lora" else {}
            return nacs_args(adapter, p["lr"], p["lam"], [int(x) for x in sched.split(",")], back_mode=mode, K_back=K,
                             lr_back=mult * p["lr"], tau=tau, **kw)
        return space

    p = flat["lora"]["params"]

    def space_restarts(trial):
        k = trial.suggest_categorical("k", RESTART_KS)
        return nacs_args("lora", p["lr"], p["lam"], split(BUDGET, k), r=p["r"], alpha=p["scale"] * p["r"],
                         back_mode="none", child_init="fresh", inherit_incumbent=0)

    with ThreadPoolExecutor(3) as ex:
        f1 = ex.submit(tune, "nacs-lora", space_nacs("lora", flat["lora"]), enqueue=[DEFAULT_NACS])
        f2 = ex.submit(tune, "nacs-lay", space_nacs("lay", flat["lay"]), enqueue=[DEFAULT_NACS])
        f3 = ex.submit(tune, "eas-restarts", space_restarts, n_trials=len(RESTART_KS), grid={"k": RESTART_KS})
        s_nl, s_ny, s_r = f1.result(), f2.result(), f3.result()
    tuned = dict(flat=flat, nacs_lora=best_of(s_nl), nacs_lay=best_of(s_ny), restarts=best_of(s_r))
    os.makedirs(RESULTS, exist_ok=True)
    json.dump(tuned, open(os.path.join(RESULTS, "tuned_configs.json"), "w"), indent=1)
    log("tuned configs:", json.dumps(tuned, indent=1))
    return tuned


def load_tuned():
    return json.load(open(os.path.join(RESULTS, "tuned_configs.json")))


# ---------------------------------------------------------------------------------------------
# Main + scaling arms
# ---------------------------------------------------------------------------------------------

def main_arms(tuned, budget=None):
    budget = budget or BUDGET
    fl, fy = tuned["flat"]["lora"]["params"], tuned["flat"]["lay"]["params"]
    lora_kw = dict(r=fl["r"], alpha=fl["scale"] * fl["r"])
    nl, ny = tuned["nacs_lora"]["params"], tuned["nacs_lay"]["params"]

    def nacs_kw(p, lr):
        return dict(back_mode=p["back_mode"], K_back=p["K_back"], lr_back=p["lr_back_mult"] * lr,
                    tau=p.get("tau", 0.5))

    sched_l = [int(x) for x in nl["schedule"].split(",")]
    sched_y = [int(x) for x in ny["schedule"].split(",")]
    k = tuned["restarts"]["params"]["k"]
    NL = lambda **over: nacs_args("lora", fl["lr"], fl["lam"], over.pop("schedule", sched_l),  # noqa: E731
                                  **dict(lora_kw, **dict(nacs_kw(nl, fl["lr"]), **over)))
    arms = {
        "sampling": orig_args("sampling"),
        "eas-emb-orig": orig_args("eas-emb"),
        "eas-lay-orig": orig_args("eas-lay"),
        "eas-lay": nacs_args("lay", fy["lr"], fy["lam"], [budget]),
        "eas-lora": nacs_args("lora", fl["lr"], fl["lam"], [budget], **lora_kw),
        "nacs-lay": nacs_args("lay", fy["lr"], fy["lam"], sched_y, **nacs_kw(ny, fy["lr"])),
        "nacs-lora": NL(),
        "eas-restarts": nacs_args("lora", fl["lr"], fl["lam"], split(budget, k), back_mode="none",
                                  child_init="fresh", **lora_kw),
        "nacs-lora-shared": NL(child_init="shared"),
        "nacs-lora-fresh": NL(child_init="fresh", inherit_incumbent=1),
        **{"nacs-lora-L3-" + "-".join(map(str, sc)): NL(schedule=list(sc)) for sc in L3_SCHEDULES},
        "nacs-lora-inherit": NL(inherit_incumbent=1),
    }
    for mode in ("il", "merge", "il+merge"):
        if mode != nl["back_mode"]:
            arms[f"nacs-lora-back-{mode}"] = NL(back_mode=mode, tau=nl.get("tau", 0.5))
    return arms


def phase_main(tuned):
    set_status(phase="P3 main runs")
    arms = main_arms(tuned)
    # Priority order: the 2x2 core + restarts + original EAS-Lay first (seed by seed, Pilot B first),
    # then the remaining controls / ablations. Partial results are analysed after each tier.
    core = ["eas-lora", "nacs-lora", "eas-lay", "nacs-lay", "eas-restarts", "eas-lay-orig"]
    tiers = [[a for a in arms if a in core], [a for a in arms if a not in core]]
    for k, tier in enumerate(tiers):
        jobs = [make_job(f"main/{arm}/{s}_s{seed}", s, seed, arms[arm], arm)
                for seed in SEEDS for s in ("B", "A") for arm in tier]
        log(f"P3 tier {k + 1}: {len(jobs)} jobs, {sum(job_done(j) for j in jobs)} already done")
        set_status(phase=f"P3 main runs, tier {k + 1}/2")
        run_jobs(jobs)
        run_analysis()


def phase_scaling(tuned):
    set_status(phase="P4 scaling budget")
    arms = main_arms(tuned)
    # best NACS variant on Pilot B (controls excluded)
    cands = [a for a in arms if a.startswith("nacs-") and not a.endswith(("-shared", "-fresh"))]
    gaps = {}
    for a in cands:
        g = []
        for seed in SEEDS:
            f = os.path.join(RUNS, f"main/{a}/B_s{seed}/meta.json")
            if os.path.exists(f):
                g.append(json.load(open(f))["mean_gap"])
        if g:
            gaps[a] = float(np.mean(g))
    best = min(gaps, key=gaps.get)
    log("P4: best NACS arm on Pilot B:", best, {k: round(100 * v, 4) for k, v in gaps.items()})

    def scale_schedule(args):
        args = list(args)
        i = args.index("-schedule")
        sched = [int(x) for x in str(args[i + 1]).split(",")]
        sched[0] *= SCALE_BUDGET // BUDGET  # more outer iterations, same inner loops
        args[i + 1] = ",".join(map(str, sched))
        return args

    scale_arms = {"eas-lora": arms["eas-lora"], "eas-lay": arms["eas-lay"],
                  "eas-restarts": arms["eas-restarts"], best: arms[best]}
    jobs = []
    for seed in SEEDS:
        for arm, a in scale_arms.items():
            jobs.append(make_job(f"scale/{arm}/B_s{seed}", "Bscale", seed, scale_schedule(a), arm))
    json.dump(dict(best_nacs=best, pilotB_gaps=gaps), open(os.path.join(RESULTS, "scaling_choice.json"), "w"),
              indent=1)
    run_jobs(jobs)


def run_analysis():
    try:
        subprocess.run([PY, "scripts/analyze.py", "--runs", RUNS, "--results", RESULTS], cwd=REPO, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        log("analysis updated:", os.path.join(RESULTS, "summary.md"))
    except subprocess.CalledProcessError as e:
        log("analysis failed:", e.stderr[-2000:])


def phase_repro():
    set_status(phase="P0 reproduction")
    jobs = [make_job(f"main/{arm}/A_s0", "A", 0, orig_args(m), arm)
            for arm, m in (("eas-lay-orig", "eas-lay"), ("eas-emb-orig", "eas-emb"), ("sampling", "sampling"))]
    metas = run_jobs(jobs)
    if any(m is None for m in metas):
        raise SystemExit("Reproduction runs failed")
    for j, m in zip(jobs, metas):
        log(f"P0 {j['name']}: mean cost {m['mean_cost']:.4f}, gap {100 * m['mean_gap']:.4f}%, "
            f"runtime {m['runtime_s'] / 60:.1f} min")
    gap_lay = metas[0]["mean_gap"]
    if not SMOKE and not (0 < gap_lay < 0.015):
        raise SystemExit(f"Reproduction check failed: EAS-Lay gap on Pilot A = {100 * gap_lay:.3f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--phases", default="P0,P1,P3,P4,P5")  # P1 includes P2
    ap.add_argument("--smoke", action="store_true", help="tiny end-to-end test, separate output dirs")
    a = ap.parse_args()
    if a.smoke:
        SMOKE = True
        for k in SETS:
            SETS[k] = dict(SETS[k], n=4, batch=2, mem_mb=3000)
        SEEDS, N_TRIALS, BUDGET, SCALE_BUDGET = [0], 2, 20, 40
        SCHEDULES_L2, L3_SCHEDULES, RESTART_KS = ["2,10", "4,5"], [[2, 2, 5]], [2, 4]
        DEFAULT_NACS = dict(DEFAULT_NACS, schedule="2,10")
        RUNS, OPTUNA_DIR, RESULTS = (os.path.join(VOL, "smoke", x) for x in ("runs", "optuna", "results"))
        STATUS = os.path.join(VOL, "smoke", "status.json")
        os.makedirs(os.path.join(VOL, "smoke"), exist_ok=True)
    POOL = GPUPool([int(g) for g in a.gpus.split(",")], poll=10 if a.smoke else 120)
    phases = a.phases.split(",")
    log("pipeline start", phases)
    set_status(phase="start", pid=os.getpid())
    try:
        if "P0" in phases:
            phase_repro()
        tuned = phase_tuning() if "P1" in phases else load_tuned()
        if "P3" in phases:
            phase_main(tuned)
        if "P4" in phases:
            phase_scaling(tuned)
        if "P5" in phases:
            set_status(phase="P5 analysis")
            subprocess.run([PY, "scripts/analyze.py", "--runs", RUNS, "--results", RESULTS], cwd=REPO, check=True)
        set_status(phase="finished")
        log("pipeline finished")
    except BaseException as e:
        log("pipeline stopped:", repr(e), traceback.format_exc())
        set_status(phase="stopped", error=repr(e))
        raise
