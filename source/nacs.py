"""NACS: Nested Active Search (CVRP, POMO prior).

Flat EAS with a forkable adapter is the level-1 special case (schedule = [N_1]).
Schedules are given OUTERMOST FIRST: [N_L, ..., N_1], e.g. [10, 20] = 10 children of
20 EAS iterations each. Budget = prod(schedule) level-1 iterations.

All instances (and their AUG_S symmetry augmentations) move through the recursion in
lock-step: every tensor has a leading batch dim B = AUG_S * n_instances (aug-major).
"""
import itertools
import math
import time
from dataclasses import dataclass

import numpy as np
import torch
from tqdm import tqdm

from source.MODEL_HYPER_PARAMS import EMBEDDING_DIM, HEAD_NUM, LOGIT_CLIPPING
from source.TORCH_OBJECTS import device
from source import adapters as ad
from source.cvrp.grouped_actors import multi_head_attention, pick_nodes_for_each_group, reshape_by_heads

AUG_S = 8


# ---------------------------------------------------------------------------------------------
# Decoder: the frozen POMO decoder with an adapter on out_concat (or on the single-head key)
# ---------------------------------------------------------------------------------------------

class AdaptedDecoderCVRP:
    """Same computation as Next_Node_Probability_Calculator_for_group / EAS-Lay's decoder,
    with all prior weights frozen and the adapter state Phi passed in explicitly."""

    def __init__(self, base_calc):
        self.base = base_calc
        self.base.requires_grad_(False)

    @torch.no_grad()
    def reset(self, encoded_graph, encoded_nodes):
        self.encoded_nodes = encoded_nodes
        self.encoded_graph = encoded_graph
        self.k = reshape_by_heads(self.base.Wk(encoded_nodes), head_num=HEAD_NUM)
        self.v = reshape_by_heads(self.base.Wv(encoded_nodes), head_num=HEAD_NUM)
        self.single_head_key = encoded_nodes.transpose(1, 2)  # same (non-contiguous) layout as EAS
        # shape = (B, EMBEDDING_DIM, problem+1)

    def __call__(self, group_state, phi):
        encoded_last = pick_nodes_for_each_group(self.encoded_nodes, group_state.current_node)
        remaining_loaded = group_state.loaded[:, :, None]
        ninf_mask = group_state.ninf_mask
        with torch.no_grad():
            group_s = encoded_last.size(1)
            input_cat = torch.cat((self.encoded_graph.expand(-1, group_s, -1), encoded_last, remaining_loaded), dim=2)
            q = reshape_by_heads(self.base.Wq(input_cat), head_num=HEAD_NUM)
            out_concat = multi_head_attention(q, self.k, self.v, ninf_mask=ninf_mask)
        out_concat = ad.apply_adapter(phi, out_concat)
        mh_atten_out = self.base.multi_head_combine(out_concat)
        key = phi["params"]["key"] if phi["kind"] == "emb" else self.single_head_key
        score = torch.matmul(mh_atten_out, key)
        score_scaled = score / np.sqrt(EMBEDDING_DIM)
        score_clipped = LOGIT_CLIPPING * torch.tanh(score_scaled)
        score_masked = score_clipped + ninf_mask
        return torch.softmax(score_masked, dim=2)


# ---------------------------------------------------------------------------------------------
# Incumbents
# ---------------------------------------------------------------------------------------------

@dataclass
class Best:
    seq: torch.Tensor  # (batch_r, Lmax) long, zero (depot) padded
    rew: torch.Tensor  # (batch_r,) float, reward = -cost

    def clone(self):
        return Best(self.seq.clone(), self.rew.clone())


def per_instance_max(a, b):
    if a is None:
        return b.clone()
    if b is None:
        return a.clone()
    better = b.rew > a.rew
    return Best(torch.where(better[:, None], b.seq, a.seq), torch.where(better, b.rew, a.rew))


class Ctx:
    """Everything shared by the recursion for one batch of instances."""

    def __init__(self, cfg, env, dec, batch_r, problem_size, schedule, ckpt_every, n_segments):
        self.cfg, self.env, self.dec = cfg, env, dec
        self.batch_r, self.batch_s = batch_r, AUG_S * batch_r
        self.n = problem_size
        self.G = problem_size + 1  # POMO starts + 1 teacher-forced (or free) row
        self.Lmax = 2 * problem_size + 4  # >= max CVRP sequence length (2 + 2n + 1)
        self.schedule = list(schedule)  # outermost first
        self.L = len(self.schedule)
        self.N = {self.L - i: n for i, n in enumerate(self.schedule)}  # level -> iterations
        self.total_iters = int(np.prod(self.schedule))
        self.ckpt_every = ckpt_every
        self.second_action = (torch.arange(self.G, device=device) % problem_size)[None, :]
        # counters are PER INSTANCE (they are identical for all instances, lock-step)
        self.counters = dict(level1_iters=0, pomo_samples=0, free_rows=0, forced_rows=0,
                             back_decodes=0, back_adapt_calls=0)
        self.time_level1 = 0.0
        self.time_back = 0.0
        self.global_best = None
        self.anytime = []  # (iteration, pomo_samples, wallclock_s, costs np.array(batch_r))
        self.n_segments = n_segments
        self.seg_len = max(1, self.total_iters // n_segments) if self.L == 1 else None
        self.segment_id = 0
        self.seg_best = [None] * n_segments
        self.hooks = []  # test hooks: f(event, level, best)
        self.t0 = None

    def emit(self, event, level, best):
        for h in self.hooks:
            h(event, level, best)

    def pad(self, seq):
        T = seq.size(-1)
        assert T <= self.Lmax, f"sequence of length {T} > Lmax {self.Lmax}"
        if T == self.Lmax:
            return seq
        return torch.nn.functional.pad(seq, (0, self.Lmax - T))

    def best_of_rollout(self, reward, sols, exclude_last=False):
        """Per-instance best over all AUG_S x G rows (optionally excluding the last row)."""
        G = reward.size(1)
        if exclude_last:
            reward, sols, G = reward[:, :G - 1], sols[:, :G - 1], G - 1
        T = sols.size(2)
        r = reward.reshape(AUG_S, self.batch_r, G).permute(1, 0, 2).reshape(self.batch_r, AUG_S * G)
        s = sols.reshape(AUG_S, self.batch_r, G, T).permute(1, 0, 2, 3).reshape(self.batch_r, AUG_S * G, T)
        val, idx = torch.topk(r, k=1, dim=1)
        seq = s.gather(1, idx[:, :, None].expand(-1, -1, T)).squeeze(1)
        return Best(self.pad(seq), val.squeeze(1))


# ---------------------------------------------------------------------------------------------
# Rollouts
# ---------------------------------------------------------------------------------------------

def rollout(ctx, phi, inc_seq=None, forced_only=False):
    """Sample G rollouts per batch element; the last row replays `inc_seq` if given.
    forced_only: a single, fully teacher-forced row per batch element (for back_adapt).
    Mirrors the rollout loop of source/eas_lay.py (same RNG consumption)."""
    env, dec, batch_s = ctx.env, ctx.dec, ctx.batch_s
    group_s = 1 if forced_only else ctx.G
    inc_exp = inc_seq.repeat(AUG_S, 1) if inc_seq is not None else None  # aug-major, like EAS
    assert not forced_only or inc_exp is not None

    group_state, reward, done = env.reset(group_size=group_s)
    sols = []
    first_action = torch.zeros((batch_s, group_s), dtype=torch.long, device=device)  # depot
    group_state, reward, done = env.step(first_action)
    sols.append(first_action)
    step = 1
    second_action = ctx.second_action[:, :group_s].expand(batch_s, group_s).clone()
    if inc_exp is not None:
        second_action[:, -1] = inc_exp[:, step]
    group_state, reward, done = env.step(second_action)
    sols.append(second_action)
    step += 1

    probs = []
    while not done:
        action_probs = dec(group_state, phi)  # (batch_s, group_s, problem+1)
        if forced_only:
            action = inc_exp[:, step:step + 1].clone()
        else:
            action = action_probs.reshape(batch_s * group_s, -1).multinomial(1).squeeze(dim=1).reshape(batch_s, group_s)
            if inc_exp is not None:
                action[:, -1] = inc_exp[:, step]
        action[group_state.finished] = 0  # stay at the depot when finished
        group_state, reward, done = env.step(action)
        sols.append(action)
        chosen = action_probs.gather(2, action[:, :, None]).squeeze(2)
        chosen = torch.where(group_state.finished, torch.ones_like(chosen), chosen)
        probs.append(chosen)
        step += 1

    log_prob = torch.stack(probs, dim=2).log().sum(dim=2)  # (batch_s, group_s)
    return reward, torch.stack(sols, dim=2), log_prob


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# ---------------------------------------------------------------------------------------------
# Level 1 = one EAS iteration
# ---------------------------------------------------------------------------------------------

def level1_step(ctx, phi, inc):
    cfg = ctx.cfg
    _sync()
    t = time.time()
    forced = inc is not None
    reward, sols, log_prob = rollout(ctx, phi, inc.seq if forced else None)

    # Elitist incumbent: best over all rows, the teacher-forced replay included.
    it_best = ctx.best_of_rollout(reward, sols)
    new_inc = per_instance_max(inc, it_best)
    # Best NEWLY sampled solution (forced replay excluded), for diagnostics.
    new_sample_best = ctx.best_of_rollout(reward, sols, exclude_last=True) if forced else it_best

    G = ctx.G
    group_reward = reward[:, :G - 1]
    advantage = group_reward - group_reward.mean(dim=1, keepdim=True)
    loss = (-advantage * log_prob[:, :G - 1]).mean()  # POMO REINFORCE, shared baseline
    if forced:
        loss = loss + cfg.param_lambda * (-log_prob[:, G - 1].mean())  # imitate the incumbent
    grads = torch.autograd.grad(loss, ad.param_list(phi))
    ad.adam_step(phi, grads, lr=cfg.param_lr)

    c = ctx.counters
    c["level1_iters"] += 1
    c["pomo_samples"] += AUG_S * ctx.n
    c["forced_rows" if forced else "free_rows"] += AUG_S

    _sync()
    ctx.time_level1 += time.time() - t
    _after_level1(ctx, new_inc, new_sample_best)
    ctx.emit("level1", 1, new_inc)
    return phi, new_inc


def _after_level1(ctx, inc, new_sample_best):
    ctx.global_best = per_instance_max(ctx.global_best, inc)
    seg = ctx.segment_id if ctx.L > 1 else min((ctx.counters["level1_iters"] - 1) // ctx.seg_len, ctx.n_segments - 1)
    ctx.seg_best[seg] = per_instance_max(ctx.seg_best[seg], new_sample_best)
    it = ctx.counters["level1_iters"]
    if it % ctx.ckpt_every == 0 or it == ctx.total_iters:
        _sync()
        ctx.anytime.append((it, ctx.counters["pomo_samples"], time.time() - ctx.t0,
                            (-ctx.global_best.rew).double().cpu().numpy()))


# ---------------------------------------------------------------------------------------------
# Nesting
# ---------------------------------------------------------------------------------------------

def make_child(ctx, phi):
    mode = ctx.cfg.child_init
    if mode == "fork":
        return ad.fork(phi, keep_optimizer_state=ctx.cfg.inherit_optimizer_state)
    if mode == "shared":  # no fork: the child adapts the parent's adapter in place
        return phi
    if mode == "fresh":  # child starts from a brand-new identity adapter
        return new_adapter(ctx)
    raise ValueError(mode)


def new_adapter(ctx):
    cfg = ctx.cfg
    return ad.init_adapter(cfg.adapter, ctx.batch_s, device, lora_r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
                           emb_key=ctx.dec.single_head_key)


def nacs(ctx, level, phi, inc_in=None):
    """Returns (best per instance, final adapter of this level). Phi is owned by this call."""
    if level == 1:
        inc = inc_in if ctx.cfg.inherit_incumbent else None
        for _ in range(ctx.N[1]):
            phi, inc = level1_step(ctx, phi, inc)
        return inc, phi

    best = None
    for t in range(ctx.N[level]):
        if level == ctx.L:
            ctx.segment_id = t
        child_best, phi_child = nacs(ctx, level - 1, make_child(ctx, phi), inc_in=best)
        best = per_instance_max(best, child_best)
        ctx.emit("level_best", level, best)
        phi = back_adapt(ctx, phi, best, phi_child)
        # phi_child is discarded here (NRPA forgetting)
    return best, phi


def back_adapt(ctx, phi, best, phi_child):
    cfg = ctx.cfg
    mode = cfg.back_mode
    if mode == "none":
        return phi
    _sync()
    t = time.time()
    if mode in ("il", "il+merge"):
        for _ in range(cfg.K_back):
            _, _, log_prob = rollout(ctx, phi, best.seq, forced_only=True)
            loss = -log_prob.mean()
            grads = torch.autograd.grad(loss, ad.param_list(phi))
            ad.adam_step(phi, grads, lr=cfg.lr_back)
            ctx.counters["back_decodes"] += AUG_S
    if mode in ("merge", "il+merge"):
        ad.merge_into(phi, phi_child, cfg.tau)
    ctx.counters["back_adapt_calls"] += 1
    _sync()
    ctx.time_back += time.time() - t
    return phi


# ---------------------------------------------------------------------------------------------
# Diagnostics and verification
# ---------------------------------------------------------------------------------------------

def edge_set(seq):
    s = [int(x) for x in seq]
    return {(min(a, b), max(a, b)) for a, b in zip(s[:-1], s[1:]) if a != b}


def mean_pairwise_jaccard(seqs):
    sets = [edge_set(s) for s in seqs]
    d = [1.0 - len(a & b) / max(1, len(a | b)) for a, b in itertools.combinations(sets, 2)]
    return float(np.mean(d)) if d else float("nan")


def verify_cvrp(seq, xy, demand_scaled, tol=1e-6):
    """Recompute the cost in float64 on the original (non-augmented) instance and check
    feasibility. xy: (n+1, 2) with the depot first; demand_scaled: (n,) demand / capacity."""
    seq = [int(x) for x in seq]
    n = len(demand_scaled)
    assert seq[0] == 0
    load, seen, cost = 1.0, [], 0.0
    for a, b in zip(seq[:-1], seq[1:]):
        cost += float(np.hypot(*(xy[a] - xy[b])))
        if b == 0:
            load = 1.0
        else:
            load -= demand_scaled[b - 1]
            seen.append(b)
            if load < -tol:
                return cost, False
    cost += float(np.hypot(*(xy[seq[-1]] - xy[seq[0]])))
    feasible = sorted(seen) == list(range(1, n + 1))
    return cost, feasible


# ---------------------------------------------------------------------------------------------
# Driver (called from run_search.py)
# ---------------------------------------------------------------------------------------------

def build_ctx(grouped_actor, episode_data, problem_size, cfg, augment_fn):
    """Environment + encoder (run once) + adapted decoder for one batch of instances."""
    from source.cvrp.env import GROUP_ENVIRONMENT

    batch_r = episode_data[0].shape[0]
    with torch.no_grad():
        aug_data = augment_fn(episode_data, problem_size, 1, AUG_S)
        env = GROUP_ENVIRONMENT(aug_data, problem_size, cfg.round_distances)
        group_state, _, _ = env.reset(group_size=problem_size + 1)
        grouped_actor.eval()
        grouped_actor.reset(group_state)  # encoder runs once per instance
        dec = AdaptedDecoderCVRP(grouped_actor.node_prob_calculator)
        dec.reset(grouped_actor.encoded_graph, grouped_actor.encoded_nodes)

    n_segments = cfg.schedule[0] if len(cfg.schedule) > 1 else cfg.flat_segments
    return Ctx(cfg, env, dec, batch_r, problem_size, cfg.schedule, cfg.ckpt_every, n_segments)


def solve_batch(grouped_actor, episode_data, problem_size, cfg, augment_fn, hooks=()):
    """Run NACS on one batch of instances. Returns (ctx, best)."""
    ctx = build_ctx(grouped_actor, episode_data, problem_size, cfg, augment_fn)
    ctx.hooks.extend(hooks)
    phi0 = new_adapter(ctx)  # identity adapter: the policy equals the prior
    _sync()
    ctx.t0 = time.time()
    best, ctx.final_phi = nacs(ctx, ctx.L, phi0)
    _sync()
    ctx.wallclock = time.time() - ctx.t0
    best = per_instance_max(best, ctx.global_best)
    return ctx, best


def run_nacs(grouped_actor, instance_data, problem_size, config, get_episode_data_fn, augment_and_repeat_episode_data_fn):
    assert config.problem == "CVRP", "NACS is implemented for the CVRP only"
    assert config.p_runs == 1
    dataset_size = len(instance_data[0])
    instance_costs = np.zeros(dataset_size)
    instance_solutions = torch.zeros(dataset_size, 2 * problem_size + 4, dtype=torch.int)
    out = config.nacs_out = dict(anytime=[], final=[], episodes=[])

    for episode in tqdm(range(math.ceil(dataset_size / config.batch_size))):
        start = episode * config.batch_size
        episode_data = get_episode_data_fn(instance_data, start, config.batch_size, problem_size)
        ctx, best = solve_batch(grouped_actor, episode_data, problem_size, config, augment_and_repeat_episode_data_fn)
        batch_r = ctx.batch_r

        xy = episode_data[0].double().cpu().numpy()
        dem = episode_data[1].double().cpu().numpy()
        seqs = best.seq.cpu().numpy()
        for i in range(batch_r):
            cost, feasible = verify_cvrp(seqs[i], xy[i], dem[i])
            assert feasible, f"infeasible solution for instance {start + i}"
            instance_costs[start + i] = cost
            segs = [ctx.seg_best[s].seq[i].cpu().numpy() for s in range(ctx.n_segments) if ctx.seg_best[s] is not None]
            seg_costs = [float(-ctx.seg_best[s].rew[i]) for s in range(ctx.n_segments) if ctx.seg_best[s] is not None]
            out["final"].append(dict(local_idx=start + i, cost=cost, cost_fp32=float(-best.rew[i]),
                                     diversity_jaccard=mean_pairwise_jaccard(segs),
                                     segment_cost_mean=float(np.mean(seg_costs)),
                                     segment_cost_min=float(np.min(seg_costs))))
        instance_solutions[start:start + batch_r] = best.seq.int().cpu()
        for it, samples, wall, costs in ctx.anytime:
            for i in range(batch_r):
                out["anytime"].append((start + i, it, samples, wall, float(costs[i])))
        out["episodes"].append(dict(episode=episode, n_instances=batch_r, wallclock_s=ctx.wallclock,
                                    time_level1_s=ctx.time_level1, time_back_s=ctx.time_back, **ctx.counters))
    return instance_costs, instance_solutions
