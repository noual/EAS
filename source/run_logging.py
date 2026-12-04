"""Anytime logging + result files shared by all search methods (original EAS code and NACS).

Per run directory:
  anytime.csv  method,arm,adapter,schedule,seed,instance_id,iteration,budget_samples,wallclock_s,cost,gap
  final.csv    method,arm,adapter,schedule,seed,instance_id,cost,gap[,diversity_jaccard,...]
  meta.json    full config, runtime, memory, budget counters and timings
budget_samples = sampled POMO solutions per instance (AUG_S x problem_size per iteration);
teacher-forced / free extra rows and back_adapt decodes are counted separately in meta.json.
wallclock_s = seconds since the start of the search loop of the instance's batch.
"""
import csv
import json
import os
import time

import numpy as np
import torch


def init_anytime(config):
    config.anytime_rows = []


def record_anytime(config, start, iteration, t_start, costs, samples_per_instance):
    """Called by the original EAS loops after each iteration (iteration counted from 1)."""
    rows = getattr(config, "anytime_rows", None)
    if rows is None:
        return
    every = getattr(config, "ckpt_every", 10)
    if iteration % every != 0 and iteration != config.max_iter:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wall = time.time() - t_start
    costs = np.atleast_1d(costs.detach().double().cpu().numpy())
    for i, c in enumerate(costs):
        rows.append((start + i, iteration, samples_per_instance, wall, float(c)))


def load_refs(path):
    if not path:
        return None
    refs = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            refs[int(row["instance_id"])] = float(row["cost"])
    return refs


def _gap(refs, iid, cost):
    if refs is None or iid not in refs:
        return ""
    return f"{(cost - refs[iid]) / refs[iid]:.8f}"


def write_outputs(config, perf, runtime, extra_meta=None):
    out_dir = config.output_path
    refs = load_refs(getattr(config, "refs", ""))
    off = config.instances_offset
    ident = [config.method, getattr(config, "arm", "") or config.method, getattr(config, "adapter", ""),
             "-".join(map(str, getattr(config, "schedule", []) or [])), getattr(config, "seed", -1)]
    head = ["method", "arm", "adapter", "schedule", "seed"]

    nacs_out = getattr(config, "nacs_out", None)
    anytime = nacs_out["anytime"] if nacs_out else getattr(config, "anytime_rows", [])
    with open(os.path.join(out_dir, "anytime.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head + ["instance_id", "iteration", "budget_samples", "wallclock_s", "cost", "gap"])
        for (li, it, samples, wall, cost) in anytime:
            iid = off + li
            w.writerow(ident + [iid, it, samples, f"{wall:.4f}", f"{cost:.8f}", _gap(refs, iid, cost)])

    extra_cols = ["diversity_jaccard", "segment_cost_mean", "segment_cost_min", "cost_fp32"]
    with open(os.path.join(out_dir, "final.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head + ["instance_id", "cost", "gap"] + (extra_cols if nacs_out else []))
        for li, cost in enumerate(perf):
            iid = off + li
            row = ident + [iid, f"{cost:.8f}", _gap(refs, iid, cost)]
            if nacs_out:
                fr = nacs_out["final"][li]
                assert fr["local_idx"] == li
                row += [f"{fr[k]:.6f}" for k in extra_cols]
            w.writerow(row)

    meta = {k: v for k, v in vars(config).items() if k not in ("anytime_rows", "nacs_out")}
    meta.update(runtime_s=runtime, mean_cost=float(np.mean(perf)),
                max_mem_reserved_mb=torch.cuda.max_memory_reserved(0) / 2 ** 20 if torch.cuda.is_available() else 0,
                max_mem_allocated_mb=torch.cuda.max_memory_allocated(0) / 2 ** 20 if torch.cuda.is_available() else 0,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    if refs is not None:
        gaps = [(c - refs[off + i]) / refs[off + i] for i, c in enumerate(perf) if off + i in refs]
        meta["mean_gap"] = float(np.mean(gaps)) if gaps else None
    if nacs_out:
        meta["episodes"] = nacs_out["episodes"]
    if extra_meta:
        meta.update(extra_meta)
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)
    return meta
