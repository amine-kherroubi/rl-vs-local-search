# Plan: RL operator selection vs. local search on the TSP

> **Status:** complete. All decisions are recorded in `README.md` (no team week
> plan or roles supplied), all milestones (M0–M6) are implemented, verified,
> and run on CPU, and the full 7-part report is in `report/report.md`.

## 1. Hypothesis

On held-out random Euclidean TSP instances with 20, 35 and 50 cities, every
method starts from the same nearest-neighbor tour and gets the same 200
iterations:

- **H1 (main):** the DQN agent ends with a lower mean gap to OR-Tools than
  classical 2-opt local search.
- **H2 (control):** the DQN agent ends with a lower mean gap than random
  operator selection. H1 could be won just by having three operators instead of
  one; H2 checks that the _learned_ choice matters.

**Gap** = (L_method − L_OR-Tools) / L_OR-Tools × 100, after 200 iterations.
OR-Tools is a strong reference, not a proven optimum, so negative gaps are
possible and are kept.

**Decision rule:** for each city count, take the per-instance gap difference
(agent − baseline), with the agent's gap averaged over training seeds, and
compute a paired bootstrap 95% confidence interval. The hypothesis is supported
at that size only if the whole interval is below zero. Per-seed results are
shown too. A negative or inconclusive result is reported as it is.

## 2. What one iteration means

The fairness of the whole study rests on this definition. The shared Gymnasium
environment enforces it, so no method can search more than another.

**One iteration:** choose one operator, evaluate its whole neighborhood, and
apply its best move if it shortens the tour by more than a tolerance. Otherwise
the tour stays unchanged (a no-op), and the iteration still counts. Every method
gets exactly 200 iterations per episode, with no early stop.

| Method                                            | How it picks the operator at each iteration                                         |
| ------------------------------------------------- | ----------------------------------------------------------------------------------- |
| DQN, PPO                                          | Learned policy, from the state                                                      |
| Random selection                                  | 2-opt, relocate or swap, each with probability 1/3                                  |
| 2-opt local search (the specification's baseline) | Always 2-opt, so this is best-improvement 2-opt                                     |
| VND, optional (beyond the specification)          | 2-opt until it fails, then relocate, then swap; back to 2-opt after any improvement |

All of them are policies run in the same environment, so they share instances,
starting tours, budget and move code. OR-Tools is not an iterative method here:
it only provides the reference length for the gap.

The operators have neighborhoods of different sizes (for 50 cities: 1,175 2-opt
moves, 1,225 swaps, about twice as many relocations). Each method's count of
evaluated candidate moves is logged and reported next to its results.

**Rejected alternative:** evaluating all three neighborhoods at every iteration
for every method. The agent would pay for evaluations it never sees, because the
specified state holds _past_ gains, not the current ones. It would also replace
the 2-opt local search that the specification names with a greedy rule across
all three operators.

## 3. Decisions for the team

### Search

| Decision                   | Recommendation                                                                | Reason                                                                                                          |
| -------------------------- | ----------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Best move does not improve | No-op: tour unchanged, reward 0, iteration spent                              | Never makes a tour worse; applying worsening moves can cycle, since the reverse move then improves.             |
| Main baseline              | Best-improvement 2-opt local search                                           | The specification names classical 2-opt local search.                                                           |
| Extra baseline             | VND over the three operators (section 2), labeled as beyond the specification | Random tests "no strategy"; VND tests whether learning beats a classical hand-made schedule at the same budget. |
| Ties and tolerance         | First best move in index order; an improvement must exceed 1e-9               | Reruns are deterministic, and float noise never counts as a move.                                               |

### Instances and evaluation

| Decision           | Recommendation                                                                                                                                                                                                      | Reason                                                                                     |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| Instances          | Uniform points in [0, 1]²; separate seeds for training, validation and test                                                                                                                                         | Standard random Euclidean TSP, with no leakage between splits.                             |
| Sizes              | Train on sizes drawn uniformly from 20 to 50, one policy per training seed; test at 20, 35 and 50                                                                                                                   | Covers the specified range; the state is size-normalized, so one policy serves every size. |
| Test set           | 100 fixed instances per size                                                                                                                                                                                        | Evaluation and OR-Tools are cheap, and the intervals are tighter than with 30.             |
| Starting tour      | Nearest neighbor from city 0, ties to the lowest index                                                                                                                                                              | Every method starts from the identical tour.                                               |
| OR-Tools reference | Routing solver, `PATH_CHEAPEST_ARC` then guided local search; distances × 10⁶ rounded to integers; stopped by a fixed solution limit, no time limit; gap uses the float length of its tour; results cached in a CSV | Unlike a time limit, a solution limit gives the same tour on every laptop.                 |
| Timing             | Training time per run reported separately; inference is wall-clock time per 200-iteration episode on one CPU thread, median over test instances                                                                     | The specification asks for both, separately; one thread keeps timings comparable.          |

### Learning

| Decision                   | Recommendation                                                                                                                                                                                | Reason                                                                                                                       |
| -------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| State                      | Tour length / initial length; for each operator, the gain at its last application and the gain summed over the last 10 iterations, both / initial length; iterations left / 200               | Matches the specified state. The last-application gain shows at once that an operator just failed, which a window sum hides. |
| Reward                     | Unscaled reduction in tour length                                                                                                                                                             | As specified; the rewards of an episode sum to initial − final length.                                                       |
| Discount                   | γ = 1                                                                                                                                                                                         | The return then equals the total reduction that the metric measures; the horizon is finite and is part of the state.         |
| Episode end                | The 200th step returns `terminated=True`, `truncated=False`; no `TimeLimit` wrapper                                                                                                           | `AGENTS.md` rule: iterations left is part of the state.                                                                      |
| Training                   | A fresh random instance per episode; a fixed step budget per run, set in config (start at 100k steps, i.e. 500 episodes); start from Stable-Baselines3 defaults with γ = 1; 5 seeds per agent | Runs should take minutes, so 5 seeds show training variance cheaply.                                                         |
| Model selection and tuning | Keep the checkpoint with the best mean validation gap; change hyperparameters only on validation results, and record them in config                                                           | Never tune on test instances.                                                                                                |
| Report                     | English, Markdown in `report/`                                                                                                                                                                | The specification does not choose a language.                                                                                |

## 4. Other points that need approval

- **Dependencies** (section 5).
- **`AGENTS.md` commands:** `AGENTS.md` asks for each new script to be added to
  its Commands list, but also allows edits to it only with approval. Approve
  adding the three scripts of section 6.
- **Committed outputs:** commit the small final model files and the result CSVs,
  so teammates can regenerate figures without retraining. Training logs stay out
  of git.
- **Training runs:** each training batch is announced with its expected runtime
  and starts only after a yes.
- **Advanced extension:** it needs a state beyond the specification (see M5).

## 5. Dependencies

Python 3.11 or newer, so configs are TOML read by the standard library's
`tomllib`, with no YAML package. Everything is pinned in `requirements.txt`.

| Package                | Use                                                               |
| ---------------------- | ----------------------------------------------------------------- |
| `numpy`                | Instances and operators                                           |
| `gymnasium`            | The shared environment                                            |
| `stable-baselines3`    | DQN and PPO; it pulls in PyTorch, installed as the CPU-only wheel |
| `sb3-contrib`          | `MaskablePPO`, for the advanced extension only                    |
| `ortools`              | Reference tours                                                   |
| `scipy`                | Bootstrap confidence intervals                                    |
| `pandas`, `matplotlib` | Result tables and figures                                         |
| `pytest`, `ruff`       | Tests, lint and formatting                                        |

## 6. Layout

```text
configs/   seeds and hyperparameters (TOML)
tsp_rl/    instances, operators, environment, baselines, OR-Tools reference, agents
scripts/   train.py, evaluate.py, make_report_assets.py
tests/
results/   generated CSVs, figures and tables
report/    report.md
```

## 7. Milestones

Every milestone ends with `pytest -q` and `ruff check . && ruff format .`
passing, then a short note: what changed, what was verified and how, and what
was not verified.

### M0. Approval

- The team answers sections 2 to 4.
- Record the decisions in the README.
- **Done when** the README lists every decision.

### M1. Operators and environment

- Instance generator, nearest-neighbor tour, vectorized best-move search for
  2-opt, relocate and swap, and a Gymnasium environment that enforces section 2.
  Pin `requirements.txt`.
- Tests:
  - each operator's best move equals a brute-force search on small random
    instances, including moves between adjacent positions;
  - the computed gain equals the recomputed length difference, and tours stay
    valid permutations;
  - an episode lasts exactly 200 steps and ends with `terminated=True`;
  - the rewards sum to initial − final length, and a no-op leaves the tour
    unchanged;
  - the same seed gives the same episode.
- **Runtime:** seconds.

### M2. Baselines, OR-Tools and evaluation

- 2-opt local search and random selection (and VND, if approved) as policies on
  the environment; the OR-Tools reference with its cache; `evaluate.py` writes
  per-instance, per-iteration results to CSV: lengths, gaps, evaluated moves and
  times.
- Checks: two OR-Tools runs give identical tours; every method uses exactly 200
  iterations and the same starting tours.
- **Pilot on validation instances:** count how many iterations each baseline
  needs to reach a local optimum. With 50 cities or fewer, 200 iterations may be
  more than enough, so the final gap would only compare local optima. If so, the
  team hears it before any training, and the per-iteration curves (a secondary
  metric) carry the speed comparison.
- **Runtime:** OR-Tools on all instances takes a few minutes (estimate) and is
  run once.

### M3. DQN (training: ask first)

- Stable-Baselines3 DQN trained from config, with checkpoints chosen on
  validation, then evaluated on test.
- Time one pilot run, then ask before the 5-seed batch.
- **Done when** the test CSV and the H1 and H2 tables for DQN exist.
- **Runtime:** unmeasured guess of 10 to 60 minutes for 5 seeds on a laptop CPU.
  The pilot replaces this guess.

### M4. PPO (training: ask first)

- Same environment, state, budget, seeds and checkpoint rule as DQN.
- **Runtime:** similar to M3.

### M5. Advanced: the agent also chooses the position (training: ask first)

- Starts only once M4 works end to end.
- **Needs approval:** the specified state has no positions, so the observation
  adds the city coordinates and the current tour, padded to 50 cities.
- Action: (operator, position pair), flattened, with `MaskablePPO`. Only
  structurally invalid moves are masked: masking non-improving moves would
  itself require the full scan.
- Here an iteration is one chosen move, so the agent evaluates 1 candidate where
  a baseline evaluates a whole neighborhood. This is reported with the results,
  which are kept apart from H1 and H2.
- Start at 20 cities.
- **Runtime:** guess of 1 to 4 hours, since the action space is much larger.

### M6. Report

- `make_report_assets.py` regenerates every table and figure from the saved
  models and results, with fixed seeds:
  - table of mean gap with 95% CI per method and size, plus the paired
    differences for H1 and H2;
  - table of training time, inference time and evaluated candidate moves;
  - figure of mean gap against iteration, per method and size;
  - figure of the per-instance gap distribution per method;
  - figure of the agents' operator choices over an episode.
- README: setup, how to rerun every step, and the approved decisions.
- Report in the seven parts listed in `AGENTS.md`, written from the actual
  outputs. The week plan and roles stay as marked placeholders for the team.
- **Done when** a fresh clone, following the README, reproduces the report's
  numbers.

## 8. Risks

- **The budget may not bind** (M2 pilot). Then most of the comparison happens in
  the first iterations, and the progression curves matter as much as the final
  gap.
- **The agent may learn a VND-like rule.** The operator-choice figure will show
  it; that is still a valid answer to the research question.
- **The position-choosing agent may do worse than random**, given a plain
  network on raw coordinates. The result is reported as it is.
