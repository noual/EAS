# NACS pilot report: does nested active search beat flat EAS?

*7 December 2026 · branch `nacs` of noual/EAS · plan: `NACS_plan.md`*

## Summary

The pilot result is negative: nested active search (NACS) does not beat flat EAS, and the plan's go criterion is not met.
On CVRP200 at equal wall-clock, tuned NACS-LoRA has a 5.3% larger relative gap than flat EAS-LoRA
(W/T/L 92/0/164, Wilcoxon p = 7e-9).

- **Tuning collapsed NACS onto flat EAS.** Both NACS arms picked the least nested schedule on offer
  (2 children × 100 iterations), and a merge that copies most of the child back into the parent.
- **More nesting is always worse.** Three levels, imitation-based back-adaptation and warm-started children
  all lose to flat EAS on CVRP200 (p < 1e-8).
- **More budget does not help.** At 1,000 iterations, NACS-Lay ends at 1.04% against 0.98% for flat EAS-Lay
  (W/T/L 44/0/84, p = 6e-5), so the deficit widens rather than closes.

## Method

NACS wraps EAS (Hottung et al., ICLR 2022) in an NRPA-style recursion on a frozen POMO prior, with one adapter
per instance. At level 1, NACS runs plain EAS: POMO REINFORCE with a shared baseline, plus imitation of the
incumbent, over 8 augmentations.

At higher levels, the parent forks its adapter and Adam state into each child. The child searches and is then
discarded; only its best solution comes back up. The parent then adapts toward the child in one of three ways:

- **Imitation (`il`):** K Adam steps on −log π(child's best solution).
- **Merge:** the parent's adapter moves toward the child's, Φ ← Φ + τ (Φ_child − Φ).
- **Both:** `il+merge`.

Schedules list the outermost level first: 10×20 means 10 children of 20 EAS iterations each.

| Arm | Adapter | Search structure | Role |
|---|---|---|---|
| eas-lora / nacs-lora | LoRA on the decoder's attention output (r = 16) | flat 200 / tuned nested schedule | core 2×2 |
| eas-lay / nacs-lay | EAS-Lay residual layer (our implementation) | flat 200 / tuned nested schedule | core 2×2 |
| eas-restarts | LoRA | k independent restarts, nothing passed between them | control |
| eas-lay-orig, eas-emb-orig | original EAS code, published hyperparameters | flat | reproduction control |
| sampling | none | POMO sampling | lower bound |
| nacs-lora-shared / -fresh / -inherit | LoRA | children share the parent's adapter / start from a fresh adapter (but inherit the incumbent) / start with the parent's incumbent | ablations |
| nacs-lora-L3-5-5-8, -L3-2-10-10 | LoRA | three levels | ablations |
| nacs-lora-back-il, -back-il+merge | LoRA | tuned schedule with the other back-adaptation modes | ablations |

## Protocol

Every arm gets the same budget: 200 level-1 iterations, i.e. 8 × n × 200 sampled solutions per instance.
The POMO prior is the EAS checkpoint trained on CVRP100.

- **Pilot A:** the first 256 instances of the EAS CVRP100 test set, batch 64.
- **Pilot B:** the first 256 instances of the EAS CVRP200 test set, batch 32. It tests generalisation to larger
  instances, and the go/no-go decision is made on it.
- **Reference solutions:** HGS-CVRP (PyHygese), 20 s per CVRP100 instance and 40 s per CVRP200 instance. All gaps
  are relative to these costs.
- **Tuning:** separate validation sets (64 CVRP100 + 64 CVRP200 instances, seed 0); the objective is the mean of
  the two gaps.
  - Optuna TPE with 15 trials per tuned arm; the first trial is the published EAS setting or the plan's default
    NACS setting.
  - For restarts, k ∈ {2, 4, 10, 20} was tried exhaustively.
- **Test runs:** seeds 0–2. Per-instance costs are averaged over the seeds, then compared with paired Wilcoxon
  signed-rank tests:
  - at equal samples (same number of iterations);
  - at equal wall-clock (both arms cut at the faster arm's time).
- **Hardware:** two NVIDIA A40s, one job per GPU.
  - No other user's process ran on our GPUs during the 200-iteration runs.
  - Two 1,000-iteration runs shared their GPU with another user's job (see *Scaling*).
- **Reproduction check:** the original EAS-Lay code improves on sampling by 0.39% on Pilot A (15.64 vs 15.70).
  The EAS paper reports 0.38% on the full 10k-instance test set.

## Tuned configurations (validation)

| Arm | Selected configuration | Validation gap (mean of CVRP100 and CVRP200) |
|---|---|---|
| nacs-lay | 2×100, merge, τ = 0.999 | 0.870% |
| eas-lay | published: lr 0.0041, λ 0.013 | 0.877% |
| eas-lora | lr 0.0027, λ 0.011, r 16, α/r = 1 | 0.995% |
| nacs-lora | 2×100, merge, τ = 0.57 | 1.011% |
| eas-restarts | k = 2 (2 × 100) | 1.207% |

For each NACS adapter, the tuner chose the least nested schedule and a strong merge. With τ ≈ 1, NACS-Lay is
flat EAS-Lay with a single reset at iteration 100: the second child starts with fresh Adam moments and no
incumbent.

Schedules with more children performed worse. With the plan's default setting (10×20, `il`), NACS-LoRA reached a
2.52% validation gap.

## Main results (200 iterations, 3 seeds)

Mean gap to HGS ± standard error over seeds, sorted by Pilot B. Sampling: 0.696% on Pilot A, 6.47% on Pilot B.

| Arm | Pilot A (CVRP100) | Pilot B (CVRP200) | Pilot B time per batch |
|---|---|---|---|
| eas-lay | 0.299 ± 0.003% | **1.52 ± 0.01%** | 578 s |
| eas-lay-orig | **0.296 ± 0.010%** | 1.54 ± 0.02% | 623 s |
| nacs-lay | 0.298 ± 0.008% | 1.55 ± 0.01% | 580 s |
| nacs-lora-shared | 0.320 ± 0.006% | 1.73 ± 0.01% | 544 s |
| eas-lora | 0.307 ± 0.003% | 1.74 ± 0.01% | 543 s |
| nacs-lora-inherit | 0.312 ± 0.007% | 1.82 ± 0.01% | 544 s |
| nacs-lora | 0.318 ± 0.007% | 1.82 ± 0.01% | 543 s |
| eas-emb-orig | 0.315 ± 0.003% | 1.95 ± 0.01% | 536 s |
| nacs-lora-fresh | 0.315 ± 0.006% | 2.00 ± 0.01% | 543 s |
| nacs-lora-back-il+merge | 0.340 ± 0.003% | 2.07 ± 0.00% | 548 s |
| nacs-lora-L3-2-10-10 | 0.330 ± 0.001% | 2.18 ± 0.01% | 544 s |
| eas-restarts | 0.317 ± 0.005% | 2.22 ± 0.00% | 545 s |
| nacs-lora-back-il | 0.334 ± 0.002% | 2.24 ± 0.01% | 551 s |
| nacs-lora-L3-5-5-8 | 0.342 ± 0.003% | 2.26 ± 0.01% | 545 s |

Paired comparisons on Pilot B. The relative change is the reduction in gap: positive means NACS is better.
W/T/L counts instances where NACS wins, ties and loses.

| Comparison | Equal samples | Equal wall-clock |
|---|---|---|
| nacs-lora vs eas-lora | −5.1%, 92/0/164, p = 2e-8 | −5.3%, 92/0/164, p = 7e-9 |
| nacs-lay vs eas-lay | −2.1%, 109/0/147, p = 0.007 | −4.1%, 91/1/164, p = 1e-7 |
| nacs-lora-inherit vs eas-lora | −5.0%, 82/0/174, p = 1e-9 | −6.7%, 70/0/186, p = 9e-15 |
| nacs-lora-shared vs eas-lora | +0.3%, 126/0/130, p = 0.85 | −0.8%, 118/0/138, p = 0.32 |
| nacs-lora vs eas-restarts | +17.9%, 247/0/9, p = 1e-41 | +19.8%, 249/0/7, p = 2e-42 |
| nacs-lay vs eas-restarts | +30.2%, 256/0/0, p = 1e-43 | +27.0%, 254/0/2, p = 1e-43 |

- **Pilot A is nearly saturated.** The core arms lie within 0.02 points of each other there. NACS-Lay and
  EAS-Lay are statistically tied (p = 0.42 at equal samples).
- **NACS costs almost no extra time.** Per batch, NACS runs as fast as its flat counterpart: back-adaptation
  decodes use under 1% of rollouts. The wall-clock comparisons therefore mirror the equal-samples ones.
- **NACS is not more diverse.** Its segment-best solutions are no more diverse than flat EAS's (mean pairwise
  edge-Jaccard distance on Pilot B: nacs-lora 0.40, eas-lora 0.42, restarts 0.53).
- **Side finding:** a LoRA adapter is worse than the EAS-Lay layer on CVRP200 (1.74% vs 1.52%), even at equal
  wall-clock (−9.5%).

Full tables for every arm, both sets and both reference arms are in [`summary.md`](summary.md).

## Why nesting loses

![Pilot B anytime curves vs samples](anytime_B_samples.png)

The anytime curves show the mechanism.

1. **Nesting interrupts the search.** At the switch to the second child (iteration 100, 160k samples per
   instance), NACS-LoRA stalls for about 20 iterations, then improves at roughly EAS-LoRA's rate. It never makes
   up the lost ground.
2. **The cost is the cut itself.** A child starts without the incumbent, and its Adam moments are restarted or
   stale, so it spends iterations re-converging. Restarts, which pass nothing between children, show the same
   stall at full size.
3. **Nothing pays the cut back.** If nesting helped, it would be through diversity or a better starting adapter.
   The diversity numbers above rule out the first. Warm-starting children with the incumbent (`-inherit`) did
   not help either.

The only nested variant that ties flat EAS is `-shared`, where children keep updating one adapter. That is flat
EAS with periodic incumbent resets.

Each level-1 iteration is a full POMO rollout (8n samples), so 200 iterations leave room for only a handful of
top-level iterations. NRPA, by contrast, relies on many cheap iterations at every level.

## Scaling to 1,000 iterations

At five times the budget, NACS-Lay still trails flat EAS-Lay on every seed. Relative to EAS-Lay, its gap is 5.8%
larger at equal samples (W/T/L 44/0/84, p = 6e-5) and 6.0% larger at equal wall-clock (43/0/85, p = 4e-5). At
200 iterations on the full Pilot B, the deficit was 2.1%, so more budget widens it.

Setup: the first 128 Pilot B instances, seeds 0–2, 1.6M sampled solutions per instance. The outer loop is
multiplied by 5, so the nested arms run 10 children × 100 iterations. NACS-Lay is the best NACS arm on Pilot B
at 200 iterations, excluding the shared and fresh ablations.

| Arm | Schedule | Gap ± s.e. | Seeds 0 / 1 / 2 | Time per batch |
|---|---|---|---|---|
| eas-lay | flat, 1,000 | **0.98 ± 0.01%** | 0.98 / 0.99 / 0.96% | 2,891 s |
| nacs-lay | 10×100, merge τ ≈ 1 | 1.04 ± 0.01% | 1.02 / 1.03 / 1.06% | 2,913 s |
| eas-lora | flat, 1,000 | 1.09 ± 0.01% | 1.08 / 1.10 / 1.09% | 2,752 s |
| eas-restarts | 10 restarts × 100 | 1.91 ± 0.01% | 1.89 / 1.93 / 1.91% | 2,785 s |

![Pilot B, 1,000 iterations, anytime curves vs samples](scale_B_samples.png)

- **Where NACS-Lay falls behind.** It drops below EAS-Lay at the first switch between children (160k samples).
  It then runs parallel to EAS-Lay without catching up, with a small bend at each later switch.
- **NACS-Lay vs EAS-LoRA.** NACS-Lay beats flat EAS-LoRA by 3.6% at equal wall-clock, but not significantly
  (70/0/58, p = 0.06). That comparison measures the adapter, not the nesting: EAS-Lay beats EAS-LoRA by 9.2%.
- **Contention.** Seed 2 of EAS-LoRA and of restarts shared GPU 0 with another user's job (up to 6.2 GB) for
  15% and 28% of their run time. They took 5 and 11 minutes longer than seeds 0–1. This slightly handicaps those
  two arms at equal wall-clock; it does not affect NACS-Lay vs EAS-Lay.

## Decision

The decision is no-go: NACS in its current form is dropped, and the final evaluation sets were not run. All
experiments finished on 7 December 2026. The go/no-go rule in plan §4.6 was fixed before any results came in:

| Outcome | Criterion | Result |
|---|---|---|
| Go | The best NACS-LoRA beats both EAS-LoRA and EAS-Lay at equal wall-clock on Pilot B (p < 0.01, ≥ 10% relative gap reduction), and also beats restarts | Not met: −5.3% vs EAS-LoRA and −15.1% vs EAS-Lay, both significant in the wrong direction |
| Inconclusive | NACS wins only at the 1,000-iteration budget | Not met: NACS-Lay is 6.0% worse than EAS-Lay at equal wall-clock (p = 4e-5) |
| No-go | NACS-shared ≈ NACS-LoRA ≈ EAS with restarts | Not literally met: NACS beats restarts, but only because the tuned NACS is barely nested |

In substance, nesting adds a cost and no benefit. The plan's fallback is the multi-objective
hindsight-relabelling paper.

One variant remains untested, and it would be a different method needing its own pilot. It would copy NRPA more
closely:

- each level-1 iteration would sample only a subset of POMO start nodes, so the same budget allows hundreds of
  top-level iterations;
- children would start from the parent's incumbent.

## Reproducibility

- **Code:** branch `nacs` of [noual/EAS](https://github.com/noual/EAS/tree/nacs). [`NACS.md`](../NACS.md)
  documents every implementation choice and every deviation from the original EAS code.
- **Tests:** 13 unit tests pass. In particular, one-level NACS reproduces an independent EAS-LoRA implementation
  bit for bit, and forking leaves the parent's adapter and Adam state unchanged.
- **Pipeline:** `scripts/pipeline.py` runs every phase, from reproduction to analysis. `scripts/analyze.py`
  builds the tables and plots in `results/`.
- **Raw runs:** per-instance anytime logs are in `/mnt/volatile/users/nlallouet/nacs/runs` on the lab machines.
