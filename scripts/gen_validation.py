"""Generate CVRP validation instances in the Kool et al. (attention-learn-to-route) format.

Replicates `generate_vrp_data` from
https://github.com/wouterkool/attention-learn-to-route/blob/master/generate_data.py
(depot and customers uniform in [0,1]^2, demands uniform integers in 1..9), with the
capacities used by the EAS code for the sizes it supports (100 -> 50, 200 -> 70).

The seeds are deliberately different from the test seeds 1234 / 1235.
"""
import argparse
import os
import pickle

import numpy as np

CAPACITIES = {20: 30., 50: 40., 100: 50., 125: 55., 150: 60., 200: 70.}


def generate_vrp_data(dataset_size, vrp_size):
    return list(zip(
        np.random.uniform(size=(dataset_size, 2)).tolist(),  # depot
        np.random.uniform(size=(dataset_size, vrp_size, 2)).tolist(),  # customers
        np.random.randint(1, 10, size=(dataset_size, vrp_size)).tolist(),  # demands 1..9
        np.full(dataset_size, CAPACITIES[vrp_size]).tolist(),  # capacity
    ))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="instances/cvrp/val")
    p.add_argument("--n", type=int, nargs="+", default=[100, 200])
    p.add_argument("--seeds", type=int, nargs="+", default=[4321, 4322])
    p.add_argument("--size", type=int, default=64)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    for n, seed in zip(a.n, a.seeds):
        np.random.seed(seed)
        data = generate_vrp_data(a.size, n)
        path = os.path.join(a.out_dir, f"vrp{n}_val_seed{seed}.pkl")
        with open(path, "wb") as f:
            pickle.dump(data, f, pickle.HIGHEST_PROTOCOL)
        print("wrote", path, len(data))
