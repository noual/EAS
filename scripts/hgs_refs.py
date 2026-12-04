"""Reference costs for CVRP .pkl instance sets with HGS-CVRP (PyHygese).

HGS gets the exact (unrounded, float) Euclidean distance matrix of the [0,1]^2 instance,
and we recompute the cost of the returned routes in float64 ourselves, so the reference
is on the same scale as the costs reported by EAS / NACS.

Output: CSV with columns instance_id, cost, hgs_cost, n_routes, time_limit_s, seed.
"""
import argparse
import csv
import os
import pickle
import time
from multiprocessing import Pool

import numpy as np


def solve_one(args):
    idx, inst, time_limit, seed = args
    import hygese as hgs
    depot, loc, demand, capacity = inst
    xy = np.array([depot] + loc, dtype=np.float64)
    dist = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    data = {
        "x_coordinates": xy[:, 0], "y_coordinates": xy[:, 1],
        "distance_matrix": dist,
        "demands": np.array([0] + list(demand), dtype=np.float64),
        "vehicle_capacity": float(capacity),
        "depot": 0,
    }
    ap = hgs.AlgorithmParameters(timeLimit=float(time_limit), seed=seed)
    solver = hgs.Solver(parameters=ap, verbose=False)
    t0 = time.time()
    res = solver.solve_cvrp(data)
    # recompute cost + check feasibility
    cost, served = 0.0, []
    for r in res.routes:
        path = [0] + list(r) + [0]
        cost += sum(dist[path[i], path[i + 1]] for i in range(len(path) - 1))
        assert sum(data["demands"][c] for c in r) <= capacity + 1e-9
        served += list(r)
    assert sorted(served) == list(range(1, len(xy))), "HGS solution does not visit every customer once"
    return idx, cost, res.cost, len(res.routes), time.time() - t0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--instances", required=True)
    p.add_argument("--n_instances", type=int, default=256)
    p.add_argument("--time_limit", type=float, required=True)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    with open(a.instances, "rb") as f:
        data = pickle.load(f)[:a.n_instances]
    done = {}
    if os.path.exists(a.out):  # resume
        with open(a.out) as f:
            for row in csv.DictReader(f):
                done[int(row["instance_id"])] = row
    todo = [(i, inst, a.time_limit, a.seed) for i, inst in enumerate(data) if i not in done]
    print(f"{a.instances}: {len(done)} done, {len(todo)} to solve with {a.time_limit}s each", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    new_file = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f, Pool(a.workers) as pool:
        w = csv.writer(f)
        if new_file:
            w.writerow(["instance_id", "cost", "hgs_cost", "n_routes", "time_limit_s", "seed"])
        for k, (idx, cost, hcost, nr, dt) in enumerate(pool.imap_unordered(solve_one, todo)):
            w.writerow([idx, f"{cost:.10f}", f"{hcost:.10f}", nr, a.time_limit, a.seed])
            f.flush()
            if k % 32 == 0:
                print(f"  {k + 1}/{len(todo)} idx={idx} cost={cost:.5f} ({dt:.1f}s)", flush=True)
    print("done", a.out)
