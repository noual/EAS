"""Unit tests for NACS (plan section 3.3). Run from the repo root:  python -m pytest -q tests/

1. NACS with L=1 equals EAS-LoRA exactly (independent reference implementation, same seed).
2. Fork independence: a child's search leaves the parent's adapter AND Adam state bit-identical.
3. Monotonic incumbents within a level.
4. Budget counters: POMO samples = AUG_S * n * prod(N); forced / free rows and back_adapt
   decodes counted separately.
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from source import adapters as ad  # noqa: E402
from source import nacs  # noqa: E402
from source.cvrp.grouped_actors import ACTOR  # noqa: E402
from source.cvrp.read_data import read_instance_pkl  # noqa: E402
from source.cvrp.utilities import augment_and_repeat_episode_data, get_episode_data  # noqa: E402
from source.TORCH_OBJECTS import device  # noqa: E402
from tests.eas_lora_reference import run_eas_lora_reference  # noqa: E402

N = 100
N_INST = 2


@pytest.fixture(scope="module")
def actor():
    a = ACTOR().to(device)
    a.load_state_dict(torch.load("trained_models/CVRP_100/ACTOR_state_dic.pt", map_location=device))
    a.eval()
    return a


@pytest.fixture(scope="module")
def episode():
    coords, demands = read_instance_pkl("instances/cvrp/vrp100_test_seed1234.pkl")
    data = (coords[:N_INST], demands[:N_INST] / 50.0)
    return get_episode_data(data, 0, N_INST, N)


def make_cfg(**kw):
    cfg = dict(problem="CVRP", round_distances=False, param_lr=0.0041, param_lambda=0.013, adapter="lora",
               lora_r=8, lora_alpha=16.0, schedule=[6], inherit_incumbent=False, inherit_optimizer_state=True,
               child_init="fork", back_mode="il", K_back=1, lr_back=0.0041, tau=0.5, ckpt_every=2,
               flat_segments=3)
    cfg.update(kw)
    return SimpleNamespace(**cfg)


def test_l1_equals_eas_lora_reference(actor, episode):
    iters = 6
    torch.manual_seed(123)
    ref_rew, ref_A, ref_Bm, ref_trace = run_eas_lora_reference(
        actor, episode, N, iters, lr=0.0041, lam=0.013, r=8, alpha=16.0, augment_fn=augment_and_repeat_episode_data)

    torch.manual_seed(123)
    trace = []
    cfg = make_cfg(schedule=[iters])
    ctx, best = nacs.solve_batch(actor, episode, N, cfg, augment_and_repeat_episode_data,
                                 hooks=[lambda e, l, b: trace.append(b.rew.clone()) if e == "level1" else None])
    assert len(trace) == len(ref_trace) == iters
    for a, b in zip(trace, ref_trace):
        assert torch.equal(a, b), (a, b)
    assert torch.equal(best.rew, ref_rew)
    assert torch.equal(ctx.final_phi["params"]["A"].detach(), ref_A)
    assert torch.equal(ctx.final_phi["params"]["Bm"].detach(), ref_Bm)


@pytest.mark.parametrize("adapter", ["lora", "lay", "emb"])
def test_fork_independence(actor, episode, adapter):
    torch.manual_seed(0)
    cfg = make_cfg(adapter=adapter, schedule=[2, 2, 3])
    ctx = nacs.build_ctx(actor, episode, N, cfg, augment_and_repeat_episode_data)
    ctx.t0 = 0.0
    phi = nacs.new_adapter(ctx)
    inc = None
    for _ in range(2):  # non-trivial parameters and Adam moments
        phi, inc = nacs.level1_step(ctx, phi, inc)
    before = ad.snapshot(phi)
    assert before["step"] == 2.0 and any(v.abs().sum() > 0 for v in before["m"].values())

    child_best, child_phi = nacs.nacs(ctx, 1, ad.fork(phi), inc_in=inc)  # level-1 child
    assert ad.snapshots_equal(before, ad.snapshot(phi))
    assert not ad.snapshots_equal(before, ad.snapshot(child_phi))
    nacs.nacs(ctx, 2, ad.fork(phi), inc_in=inc)  # level-2 child with its own back_adapt
    assert ad.snapshots_equal(before, ad.snapshot(phi))


def test_fork_resets_optimizer_state_when_asked(actor, episode):
    torch.manual_seed(0)
    cfg = make_cfg(schedule=[2, 3])
    ctx = nacs.build_ctx(actor, episode, N, cfg, augment_and_repeat_episode_data)
    ctx.t0 = 0.0
    phi, _ = nacs.level1_step(ctx, nacs.new_adapter(ctx), None)
    child = ad.fork(phi, keep_optimizer_state=False)
    assert child["step"] == 0.0 and all(v.abs().sum() == 0 for v in child["m"].values())
    assert phi["step"] == 1.0


@pytest.mark.parametrize("inherit", [False, True])
def test_monotonic_incumbents(actor, episode, inherit):
    torch.manual_seed(1)
    n1, n2 = 4, 3
    cfg = make_cfg(schedule=[n2, n1], inherit_incumbent=inherit)
    events = []
    nacs.solve_batch(actor, episode, N, cfg, augment_and_repeat_episode_data,
                     hooks=[lambda e, l, b: events.append((e, b.rew.clone()))])
    l1 = [r for e, r in events if e == "level1"]
    top = [r for e, r in events if e == "level_best"]
    assert len(l1) == n1 * n2 and len(top) == n2
    for c in range(n2):  # within each child
        child = l1[c * n1:(c + 1) * n1]
        for a, b in zip(child[:-1], child[1:]):
            assert torch.all(b >= a)
    for a, b in zip(top[:-1], top[1:]):  # within the top level
        assert torch.all(b >= a)
    if inherit:  # warm-started children never fall below the parent's best
        for c in range(1, n2):
            assert torch.all(l1[c * n1] >= top[c - 1])


@pytest.mark.parametrize("schedule,inherit,K_back,back_mode", [
    ([3, 4], False, 2, "il"),
    ([3, 4], True, 1, "il+merge"),
    ([2, 2, 3], False, 1, "il"),
    ([2, 6], False, 1, "none"),
    ([12], False, 1, "il"),
])
def test_budget_counters(actor, episode, schedule, inherit, K_back, back_mode):
    torch.manual_seed(2)
    cfg = make_cfg(schedule=schedule, inherit_incumbent=inherit, K_back=K_back, back_mode=back_mode)
    ctx, best = nacs.solve_batch(actor, episode, N, cfg, augment_and_repeat_episode_data)
    c = ctx.counters
    total = int(np.prod(schedule))
    n_children = int(np.prod(schedule[:-1]))  # number of level-1 runs
    n_back = sum(int(np.prod(schedule[:k + 1])) for k in range(len(schedule) - 1))  # one per non-leaf iteration
    assert c["level1_iters"] == total
    assert c["pomo_samples"] == nacs.AUG_S * N * total
    free_runs = 1 if (inherit and len(schedule) == 2) else n_children
    assert c["free_rows"] == nacs.AUG_S * free_runs
    assert c["forced_rows"] == nacs.AUG_S * (total - free_runs)
    assert c["back_adapt_calls"] == (0 if back_mode == "none" else n_back)
    assert c["back_decodes"] == (nacs.AUG_S * K_back * n_back if "il" in back_mode else 0)
    assert len(ctx.anytime) == total // cfg.ckpt_every
    assert ctx.anytime[-1][1] == c["pomo_samples"]


def test_solutions_feasible_and_costs_match(actor, episode):
    torch.manual_seed(3)
    cfg = make_cfg(schedule=[2, 3])
    ctx, best = nacs.solve_batch(actor, episode, N, cfg, augment_and_repeat_episode_data)
    xy = episode[0].double().cpu().numpy()
    dem = episode[1].double().cpu().numpy()
    for i in range(N_INST):
        cost, feasible = nacs.verify_cvrp(best.seq[i].cpu().numpy(), xy[i], dem[i])
        assert feasible
        assert abs(cost + float(best.rew[i])) < 1e-4 * cost
