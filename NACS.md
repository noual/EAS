# NACS: Nested Active Search (implementation notes)

This branch (`nacs`) of the EAS code adds NACS, a nested version of efficient active search:
inner levels fork a per-instance adapter on the frozen POMO prior, search, and are thrown away;
only the best sequence flows back up, and the parent adapts toward it (NRPA's Adapt).
The plan this implements is `~/NACS_plan.md`.

## Layout

| File | Content |
|---|---|
| `source/adapters.py` | Batched per-instance adapters (`lora`, `lay` = EAS-Lay block, `emb` = EAS-Emb key), functional Adam whose state lives in the adapter dict, `fork`, `merge_into` |
| `source/nacs.py` | Rollout with teacher forcing, level-1 EAS step, recursion, `back_adapt`, budget counters, anytime log, diversity diagnostic, float64 feasibility check |
| `source/run_logging.py` | `anytime.csv`, `final.csv`, `meta.json` for every method |
| `run_search.py` | `-method nacs` and the NACS flags; `-seed`, `-run_dir`, `-refs`, `-arm`, `-ckpt_every` for all methods |
| `tests/` | Unit tests (plan 3.3) and an independent EAS-LoRA reference |
| `scripts/gen_validation.py` | Kool-format validation instances (seeds 4321 for n=100, 4322 for n=200) |
| `scripts/hgs_refs.py` | HGS-CVRP (PyHygese) reference costs |
| `scripts/pipeline.py` | The whole pilot: reproduction, tuning, main grid, scaling, analysis; waits for free GPUs |
| `scripts/analyze.py` | Tables, paired statistics, anytime plots, go/no-go → `results/` |
| `refs/` | HGS reference costs (CSV) |
| `results/` | Aggregated results (small files only) |
| `runs/` | Symlink to `/mnt/volatile/users/nlallouet/nacs/runs` (per-run CSV + logs) |

Environment: `/mnt/volatile/users/nlallouet/nacs/venv` (Python 3.11, PyTorch 2.6 + CUDA 12.4).

```bash
PY=/mnt/volatile/users/nlallouet/nacs/venv/bin/python
$PY -m pytest -q tests/                                # unit tests (needs a GPU or runs on CPU)
$PY run_search.py -problem CVRP -method nacs -adapter lora -schedule 10,20 \
    -model_path trained_models/CVRP_100/ACTOR_state_dic.pt \
    -instances_path instances/cvrp/vrp200_test_small_seed1235.pkl -nb_instances 256 -batch_size 32 \
    -refs refs/hgs_vrp200_test_small_seed1235_first256.csv -seed 0 -run_dir runs/example
nohup setsid $PY scripts/pipeline.py > /mnt/volatile/users/nlallouet/nacs/pipeline.log 2>&1 &
```

## Conventions and decisions

- **Schedules are written outermost first**: `-schedule 10,20` = 10 children of 20 EAS iterations each
  (the reading under which all of the plan's section 4.3 lists make sense). `-schedule 200` = flat EAS.
- **Budget**: `budget_samples` counts the POMO rollouts only (`AUG_S × n` per level-1 iteration).
  Free last rows (first iteration of a child without an incumbent), teacher-forced rows and `back_adapt`
  decodes are counted separately in `meta.json`.
- **Level 1 = EAS**, with two deliberate differences from the original EAS loop, shared by EAS-LoRA and NACS:
  the imitation term is only added once an incumbent exists (the plan's pseudocode; EAS adds it from
  iteration 0 on a free sample), and the incumbent is only replaced by a strictly better solution
  (EAS replaces it by the iteration best, which already contains the replayed incumbent; the two differ
  only by float noise across augmentations).
- **Frozen prior**: our decoder does not compute gradients for the prior's `multi_head_combine` weights
  (the original EAS-Lay does, uselessly), so our Lay adapter is slightly faster per iteration than the
  original code. For a fair wall-clock comparison the 2×2 core therefore uses our implementation in all
  four cells; the original EAS-Lay / EAS-Emb (published hyperparameters) are reported as controls.
- **Adapters** sit on `out_concat` before `multi_head_combine` (EAS-Lay's location). LoRA:
  `A ~ N(0, 1/r)`, `Bm = 0`, scale `alpha / r`. Lay: same init as `source/eas_lay.py`.
- **Children**: `-child_init fork` (default; adapter and Adam state are cloned), `shared` (no fork, children
  update the parent's adapter in place), `fresh` (new identity adapter).
  EAS with restarts = `fresh` + `-back_mode none` + no inherited incumbent.
  NACS-fresh (ablation) = `fresh` + `-inherit_incumbent 1`, i.e. restarts that imitate the best so far
  (with `-inherit_incumbent 0` it would be exactly restarts).
- **back_adapt**: `il` = `K_back` Adam steps (lr `lr_back`) on `-log π(best)` with one teacher-forced decode
  per (instance, augmentation); `merge` = `Φ += τ (Φ_child − Φ)` on the adapter parameters
  (A and Bm separately); `il+merge` = both.
- **Diversity diagnostic**: the search is split into segments (the top-level iterations for nested runs,
  10 equal segments for flat runs); per segment we keep the best *newly sampled* solution (teacher-forced
  replays excluded) and report the mean pairwise Jaccard distance between their undirected edge sets.
- **Final costs** are recomputed in float64 on the original (non-augmented) coordinates, after a
  feasibility check (each customer exactly once, capacity respected).

## Validation of the implementation

- `tests/test_nacs.py`: NACS with one level reproduces an independent EAS-LoRA implementation
  (nn.Module + `torch.optim.Adam`) bit for bit; forking leaves the parent's adapter and Adam moments
  bit-identical (all three adapter kinds); incumbents are monotone within a level; budget counters
  match `AUG_S × n × ∏N` and the separate counts; returned solutions are feasible and their cost matches.
- The pipeline's first phase re-runs the original EAS-Lay / EAS-Emb on Pilot A and stops if EAS-Lay's gap is
  not below 1.5%. Paper reference (Table 2, gap to LKH3, 10k instances): EAS-Lay 15.61, EAS-Emb 15.63,
  sampling 15.67 (LKH3 15.65). On CVRP200 (1k instances): EAS-Lay 22.10, EAS-Emb 22.19, sampling 23.18.

## Pilot protocol (as run by `scripts/pipeline.py`)

- Pilot A: first 256 instances of `vrp100_test_seed1234.pkl`, batch 64. Pilot B: first 256 of
  `vrp200_test_small_seed1235.pkl`, batch 32. Same batch size for every arm on a set.
- References: HGS-CVRP (PyHygese), 20 s (n=100) / 40 s (n=200) per instance, seed 1, float distances.
- Tuning on the validation sets (64 + 64 instances, seed 0), objective = mean of the two mean gaps at 200
  iterations; Optuna TPE (seed 0, 7 random start-up trials), 15 trials per tuned arm, first trial = the
  published EAS hyperparameters / the plan's default NACS settings. EAS-LoRA: lr, λ, r ∈ {4, 8, 16},
  α/r ∈ {1, 2, 4}. EAS-Lay (ours): lr, λ. NACS-LoRA / NACS-Lay (flat lr, λ, r fixed to the tuned ones):
  schedule ∈ {2×100, 4×50, 10×20, 20×10}, back_mode, K_back ∈ {1, 5}, lr_back / lr ∈ [0.1, 10], τ.
  Restarts: k ∈ {2, 4, 10, 20} (exhaustive).
- Main grid: 200 iterations, seeds 0-2, Pilot A and B. Scaling: 1,000 iterations (outer loop × 5), first
  128 instances of Pilot B (reduced from 256 to bound compute), seeds 0-2, for EAS-LoRA, EAS-Lay,
  restarts and the best NACS variant on Pilot B.
- Hardware: all experiment runs on `coktailjet` (2× NVIDIA A40, 48 GB), one job per GPU, so that wall-clock
  numbers come from a single GPU type. The pipeline runs on that machine (it reads `nvidia-smi` locally).
- GPUs are shared with other users: a job starts on a GPU that runs none of our jobs and has the job's
  memory requirement free (22 GB for n=100 sets, 39 GB for n=200 sets). Other users' processes seen during
  a job are logged in `contention.json` and listed in the summary, since they can slow the wall-clock numbers.
