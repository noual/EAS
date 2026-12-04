"""Reference EAS-LoRA, written in the style of source/eas_lay.py (nn.Module + torch.optim.Adam)
and independent of source/nacs.py / source/adapters.py. Used by unit test 1:
NACS with a single level must reproduce it bit-for-bit.

Differences from source/eas_lay.py, all shared with NACS's level 1 by design:
  * the added layers are a rank-r LoRA (x + alpha/r * x A Bm) instead of the 2-layer block;
  * the imitation loss is only used once an incumbent exists (iter > 0);
  * the incumbent is only replaced by a strictly better solution (elitist).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from source.MODEL_HYPER_PARAMS import *
from source.TORCH_OBJECTS import *
from source.cvrp.grouped_actors import multi_head_attention, reshape_by_heads

AUG_S = 8


class ProbCalcLoRA(nn.Module):
    def __init__(self, A0, r, alpha):
        super().__init__()
        self.Wq = nn.Linear(2 * EMBEDDING_DIM + 1, HEAD_NUM * KEY_DIM, bias=False)
        self.Wk = nn.Linear(EMBEDDING_DIM, HEAD_NUM * KEY_DIM, bias=False)
        self.Wv = nn.Linear(EMBEDDING_DIM, HEAD_NUM * KEY_DIM, bias=False)
        self.A = nn.Parameter(A0)
        self.Bm = nn.Parameter(torch.zeros(A0.shape[0], r, HEAD_NUM * KEY_DIM))
        self.scale = alpha / r
        self.multi_head_combine = nn.Linear(HEAD_NUM * KEY_DIM, EMBEDDING_DIM)

    def reset(self, encoded_graph, encoded_nodes):
        self.k = reshape_by_heads(self.Wk(encoded_nodes), head_num=HEAD_NUM)
        self.v = reshape_by_heads(self.Wv(encoded_nodes), head_num=HEAD_NUM)
        self.single_head_key = encoded_nodes.transpose(1, 2).detach()
        self.encoded_graph = encoded_graph

    def forward(self, input2, remaining_loaded, ninf_mask=None):
        with torch.no_grad():
            group_s = input2.size(1)
            input_cat = torch.cat((self.encoded_graph.expand(-1, group_s, -1), input2, remaining_loaded), dim=2)
            q = reshape_by_heads(self.Wq(input_cat), head_num=HEAD_NUM)
            out_concat = multi_head_attention(q, self.k, self.v, ninf_mask=ninf_mask)
        out_concat = out_concat + self.scale * torch.matmul(torch.matmul(out_concat, self.A), self.Bm)
        mh_atten_out = self.multi_head_combine(out_concat)
        score = torch.matmul(mh_atten_out, self.single_head_key.detach())
        score_scaled = score / np.sqrt(EMBEDDING_DIM)
        score_clipped = LOGIT_CLIPPING * torch.tanh(score_scaled)
        score_masked = score_clipped + ninf_mask
        return F.softmax(score_masked, dim=2)


def run_eas_lora_reference(grouped_actor, episode_data, problem_size, max_iter, lr, lam, r, alpha,
                           augment_fn):
    """One batch of instances. Returns (best rewards (batch_r,), final A, final Bm, max-reward trace)."""
    from source.cvrp.env import GROUP_ENVIRONMENT
    batch_r = episode_data[0].shape[0]
    batch_s = AUG_S * batch_r
    group_s = problem_size + 1
    with torch.no_grad():
        aug_data = augment_fn(episode_data, problem_size, 1, AUG_S)
        env = GROUP_ENVIRONMENT(aug_data, problem_size, False)
        group_state, reward, done = env.reset(group_size=group_s)
        grouped_actor.reset(group_state)
    state = {k: v for k, v in grouped_actor.node_prob_calculator.state_dict().items()}
    A0 = torch.randn(batch_s, HEAD_NUM * KEY_DIM, r) / math.sqrt(r)  # drawn before nn.Linear inits use the RNG
    calc = ProbCalcLoRA(A0, r, alpha)
    calc.load_state_dict(state, strict=False)
    calc = calc.cuda() if torch.cuda.is_available() else calc
    calc.reset(grouped_actor.encoded_graph, grouped_actor.encoded_nodes)
    optimizer = optim.Adam([calc.A, calc.Bm], lr=lr, weight_decay=ACTOR_WEIGHT_DECAY, foreach=False)

    inc_seq = torch.zeros(batch_r, 2 * problem_size + 4, dtype=torch.long, device=device)
    inc_rew = torch.full((batch_r,), -float("inf"), device=device)
    trace = []
    for it in range(max_iter):
        group_state, reward, done = env.reset(group_size=group_s)
        inc_exp = inc_seq.repeat(AUG_S, 1)
        solutions = []
        step = 0
        first_action = LongTensor(np.zeros((batch_s, group_s)))
        group_state, reward, done = env.step(first_action)
        solutions.append(first_action.unsqueeze(2))
        step += 1
        second_action = LongTensor(np.arange(group_s) % problem_size)[None, :].expand(batch_s, group_s).clone()
        if it > 0:
            second_action[:, -1] = inc_exp[:, step]
        group_state, reward, done = env.step(second_action)
        solutions.append(second_action.unsqueeze(2))
        step += 1
        prob_list = []
        while not done:
            encoded_last = grouped_actor.encoded_nodes.gather(
                1, group_state.current_node[:, :, None].expand(-1, -1, EMBEDDING_DIM))
            action_probs = calc(encoded_last, group_state.loaded[:, :, None], ninf_mask=group_state.ninf_mask)
            action = action_probs.reshape(batch_s * group_s, -1).multinomial(1).squeeze(dim=1).reshape(batch_s, group_s)
            if it > 0:
                action[:, -1] = inc_exp[:, step]
            action[group_state.finished] = 0
            group_state, reward, done = env.step(action)
            solutions.append(action.unsqueeze(2))
            batch_idx_mat = torch.arange(int(batch_s))[:, None].expand(batch_s, group_s)
            group_idx_mat = torch.arange(group_s)[None, :].expand(batch_s, group_s)
            chosen_action_prob = action_probs[batch_idx_mat, group_idx_mat, action].reshape(batch_s, group_s)
            chosen_action_prob[group_state.finished] = 1
            prob_list.append(chosen_action_prob[:, :, None])
            step += 1

        group_reward = reward.reshape(AUG_S, batch_r, group_s)
        solutions = torch.cat(solutions, dim=2)
        reward_g = group_reward.permute(1, 0, 2).reshape(batch_r, -1)
        iter_max, iter_best = torch.topk(reward_g, k=1, dim=1)
        sols = solutions.reshape(AUG_S, batch_r, group_s, -1).permute(1, 0, 2, 3).reshape(batch_r, AUG_S * group_s, -1)
        best_iter = torch.gather(sols, 1, iter_best.unsqueeze(2).expand(-1, -1, sols.shape[2])).squeeze(1)
        better = iter_max.squeeze(1) > inc_rew
        inc_rew = torch.where(better, iter_max.squeeze(1), inc_rew)
        padded = torch.zeros_like(inc_seq)
        padded[:, :best_iter.shape[1]] = best_iter
        inc_seq = torch.where(better[:, None], padded, inc_seq)
        trace.append(inc_rew.clone())

        group_prob_list = torch.cat(prob_list, dim=2)
        group_reward = reward[:, :group_s - 1]
        group_log_prob = group_prob_list.log().sum(dim=2)
        group_advantage = group_reward - group_reward.mean(dim=1, keepdim=True)
        loss = (-group_advantage * group_log_prob[:, :group_s - 1]).mean()
        if it > 0:
            loss = loss + lam * (-group_log_prob[:, group_s - 1].mean())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return inc_rew, calc.A.detach(), calc.Bm.detach(), trace
