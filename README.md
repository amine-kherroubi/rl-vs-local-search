# RL operator selection vs. local search on TSP

Complete implementation of the TSP operator-selection study and extensions in
[SPECIFICATION.md](SPECIFICATION.md) and [Sujets de projet_Siq.pdf](Sujets%20de%20projet_Siq.pdf).

- **Operator selection (`TSPEnv`):** All operator-selection methods (`2opt`,
  `random`, `vnd`, `dqn`, `ppo`) share one Gymnasium environment. One iteration
  selects one operator (`2opt`, `relocate`, or `swap`), evaluates its complete
  neighborhood, and applies the best move only if it reduces tour length by more
  than `1e-9`. A non-improving best move is a no-op that still spends the
  iteration. Episodes last exactly 200 iterations (`terminated=True` at step
  200, because remaining time is part of the state).
- **Advanced position selection (`PositionTSPEnv`):** Kept separate from the
  operator-selection hypotheses because one iteration selects both an operator
  and tour positions `(first, second)`, evaluating **1 candidate move** instead
  of scanning a full $O(n^2)$ neighborhood. It shares the exact same move gain
  and `1e-9` improvement threshold (`no-op` on non-improving moves), masks only
  structurally invalid moves and already-failed moves on the unchanged tour, and
  compares `MaskablePPO` (`PairwisePositionPolicy`) against a matching 5-seed
  single-move random control (`position_random`).

The full 7-part French report (LaTeX + compiled PDF) covering baselines, 5-seed
Random, DQN, PPO, and Position-PPO is in [report/rapport.pdf](report/rapport.pdf)
([report/rapport.tex](report/rapport.tex)), alongside the earlier English draft in
[report/report.md](report/report.md). Section 3 of the French report records
the 7-day team plan and equal role split across Mostefai Mounir Sofiane,
Kherroubi Amine, and Chabane Ouail.

## Setup

Use Python 3.11 or newer on a CPU laptop. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
pytest -q
ruff check .
ruff format --check .
```

Dependencies are pinned in `requirements.txt` (including `sb3-contrib==2.3.0`
for `MaskablePPO`). On Linux x86-64, this installs the CPU-only PyTorch wheel;
no GPU is needed.

## Reproduce the experiment

All seeds, the 200-step budget, validation frequency, agent hyperparameters, and
OR-Tools solution limit are in `configs/experiment.toml`. Instance seeds are
disjoint across training, validation, and test splits; the test split is used
only for final evaluation. Scripts run from the repository root:

```bash
# Short validation pilot for baseline behavior and runtime
python -m scripts.evaluate --split validation --instances 3 \
  --output results/validation_pilot.csv \
  --pilot-summary results/validation_pilot_summary.csv

# Deterministic baselines (2opt, vnd, and single-seed legacy random)
python -m scripts.evaluate --split test --output results/test_baselines.csv

# 5-seed Random control for symmetric variance with 5-seed RL agents
python -m scripts.evaluate --split test --methods random \
  --eval-seeds 101 202 303 404 505 \
  --output results/test_random_5seeds.csv

# Train one configured seed for DQN, PPO, or Position-PPO (repeat for 101 202 303 404 505)
python -m scripts.train --seed 101
python -m scripts.train --agent ppo --seed 101
python -m scripts.train --agent position_ppo --seed 101

# Evaluate selected checkpoints on the held-out test instances (repeat for 101 202 303 404 505)
python -m scripts.evaluate --split test --methods dqn \
  --model results/models/dqn_seed_101.zip --training-seed 101 \
  --output results/test_dqn_seed_101.csv
python -m scripts.evaluate --split test --methods ppo \
  --model results/models/ppo_seed_101.zip --training-seed 101 \
  --output results/test_ppo_seed_101.csv
python -m scripts.evaluate --split test --methods position_ppo \
  --model results/models/position_ppo_seed_101.zip --training-seed 101 \
  --output results/test_position_ppo_seed_101.csv

# 5-seed single-move random control for the position-selection extension
python -m scripts.evaluate --split test --methods position_random \
  --eval-seeds 101 202 303 404 505 \
  --output results/test_position_random_5seeds.csv

# Regenerate every table and figure in results/report_assets/ from saved test CSVs
python -m scripts.make_report_assets results/test_*.csv
```

The configured training seeds are `101`, `202`, `303`, `404`, and `505`.
Selected checkpoints, per-seed training summaries, held-out test CSVs, and
generated report assets are saved in `results/`. Per-step validation logs
(`results/models/*_validation.csv`), the OR-Tools reference cache
(`results/references.csv`), and pilot diagnostic CSVs are ignored by git.

Measured CPU timings on this laptop:
- Full baseline OR-Tools reference solving + evaluation: ~14.5 minutes (most of
  which builds the cached `results/references.csv`); later 5-seed `random`
  evaluation took ~75 seconds.
- DQN (pre-existing runs): ~63–76 seconds combined training + validation per seed;
  ~13–19 seconds per seed on test evaluation.
- PPO: ~57–92 seconds pure training (+ ~17–24 seconds validation) per seed;
  ~19 seconds per seed on test evaluation.
- Position-PPO (`max_size=50`): ~384–501 seconds pure training (+ ~21–22 seconds
  validation) per seed; ~44 seconds per seed on test evaluation.
- `make_report_assets`: ~12 seconds to regenerate all 12 CSV summaries and 9 PNG figures.

`evaluate.py` writes one row per instance and iteration with the coordinate
hash, starting and current (or best-seen) tour length, gap to OR-Tools,
candidate moves evaluated, cumulative candidate moves, elapsed episode time,
operator, and whether a move was applied. `make_report_assets.py` validates
instance identity and episode completeness, prefers multi-seed `random` runs
over legacy single-seed `random` rows when both are present, and keeps the
position-selection suite separate from operator-selection hypothesis tests.

## Decisions

### Core protocol (from PLAN.md)

- **Main comparison:** RL operator selection (`dqn`, `ppo`) versus
  best-improvement `2opt`, using identical instances, nearest-neighbor starts
  from city 0 (index-order ties), and 200 iterations. `random` is the control
  and `vnd` is an extra classical baseline.
- **Operators:** `2opt`, `relocate`, and `swap`. Ties use first index order
  (`TIE_TOLERANCE = 1e-12`). Each operator-selection action scans one complete
  neighborhood and applies its best move only if gain exceeds `1e-9`.
- **State (`TSPEnv`):** 8 normalized features — `length / initial_length`,
  each operator's last gain `/ initial_length`, each operator's gain over the
  last 10 steps `/ initial_length`, and `(budget - steps) / budget`.
- **Reward & horizon:** unscaled reduction in tour length, discount `gamma = 1.0`,
  and `terminated=True, truncated=False` at step 200 (no `TimeLimit` wrapper).
- **Instances:** uniform points in `[0, 1]²`. Training draws city counts
  uniformly from 20 through 50; validation uses 10 fixed instances each at
  20, 35, and 50 (`validation_seed = 41001`); test uses 100 fixed instances each
  at 20, 35, and 50 (`test_seed = 82001`).
- **OR-Tools reference:** routing solver with `PATH_CHEAPEST_ARC` followed by
  `GUIDED_LOCAL_SEARCH`, integer distances `rint(d * 1e6)`, and
  `solution_limit = 1000` (no time limit). Gaps use exact float tour length;
  negative gaps are retained.
- **Hypothesis decision rule:** per-instance gaps are averaged over the 5
  training seeds, then compared via 10,000-sample paired bootstrap 95% CIs on
  `(agent - baseline)` per city size. Supported only if the entire CI < 0.
- **Timing & work:** training time is reported separately from median
  single-thread CPU wall time per 200-step episode and mean evaluated moves.

### Extensions & zero-shortcut updates

- **Preserved core & coordinate validation:** kept `TSPEnv`, `test_baselines.csv`,
  and the 5 completed DQN runs intact, adding a non-finite coordinate guard in
  `TSPEnv.reset()`.
- **5-seed Random control:** kept `test_baselines.csv` intact for deterministic
  `2opt`/`vnd` and added 5-seed `random` (`101..505`) in
  `results/test_random_5seeds.csv` so H2 matches 5-seed RL variance.
- **Pure training vs. validation timing:** PPO and Position-PPO separate pure
  training seconds from validation-callback seconds in `*_summary.csv`;
  existing DQN summaries record combined training + validation seconds.
- **PPO configuration & validation tuning:** uses identical `TSPEnv`, 5 seeds,
  and `100,000` steps with SB3 `PPO` defaults except `gamma = 1.0`,
  episode-aligned `n_steps = 2000`, `batch_size = 100`, and validation-tuned
  `ent_coef = 0.01` (with `ent_coef = 0.0`, the seed-101 pilot collapsed to
  `always 2opt` at `2.872%`; `0.01` preserved switching at `2.326%`). Validation
  runs strictly post-`train()` on rollout start and training end.
- **Advanced position-selection extension (`PositionTSPEnv` + `PairwisePositionPolicy`):**
  supports sizes `20..50` padded to `max_size = 50` using `sb3-contrib`
  `MaskablePPO`, masking only structurally invalid moves and already-failed
  moves on the unchanged tour (never non-improving moves, which would scan the
  neighborhood). Non-improving moves are rejected (`accept_non_improving = false`,
  no-op) because accepting random worsening moves degraded `PositionRandom` on
  validation from `13.477%` (`13.878%` without repeat-masking) to `17.837%`.
  Observation encodes tour-ordered `(x, y, prev_edge, next_edge, valid)` per slot
  plus `[L/L_0, best_L/L_0, (200-t)/200]`; `PairwisePositionPolicy` scores
  candidate `(op, i, j)` pairs via node-pair projections plus `cdist` edge
  distances (achieving `4.342%` on seed-101 validation vs. `17.803%` for flat
  `MlpPolicy`).
- **Report & organization:** French academic LaTeX/PDF report in
  [report/rapport.pdf](report/rapport.pdf) ([report/rapport.tex](report/rapport.tex))
  with the 7-day plan and equal 3-member role division in Section 3 (earlier
  English Markdown draft in [report/report.md](report/report.md)).

## Pilot observations (validation only)

- **Baseline pilot (3 validation instances/size):** all 27 episodes reached
  local optima by step 24 (`2opt`: 4–16, `random`: 5–24, `vnd`: 6–18), warning
  that the 200-step budget does not bind on operator selection and early
  iterations capture speed differences.
- **DQN seed-101 pilot (`100k` steps):** checkpoint at step `90,000` achieved
  `2.272%` mean validation gap (`62.8s` combined training + validation).
- **PPO seed-101 pilots (`100k` steps):** `ent_coef = 0.0` collapsed to constant
  `2opt` (`2.872%`, `92.1s` train / `28.0s` val); validation-tuned
  `ent_coef = 0.01` selected step `30,000` at `2.326%` (`91.5s` train / `24.4s` val).
- **Position-selection validation pilots:** with `accept_non_improving = false`
  and failed-move masking, `PositionRandom` reached `13.477%` across the 30
  validation instances; 50k-step `MlpPolicy` scored `17.803%` (`137.0s`), whereas
  50k-step `PairwisePositionPolicy` scored `5.407%` (`218.9s`), and the full
  100k-step `seed=101` `Position-PPO` pilot selected step `80,000` at `4.342%`
  (`500.6s` train / `22.0s` val).
