# Reinforcement learning for operator selection in TSP local search

This project asks whether a reinforcement learning agent that picks the next
local search operator (2-opt, relocate or swap) ends with shorter tours than
classical local search when both get the same 200 iterations. Instances are
random Euclidean TSPs with 20 to 50 cities. All methods run in the same
Gymnasium environment, start from the same nearest-neighbor tour, and are
compared by their final gap to a tour found by Google OR-Tools.

The [report](report/report.pdf) describes the method and analysis in full; the
[slides](presentation/slide_deck.pdf) summarize it.

## Results

Mean gap to the OR-Tools tour after 200 iterations (%), on 100 held-out test
instances per size. DQN, PPO and Random are averaged over 5 seeds per instance.

| Method                                 | 20 cities | 35 cities | 50 cities |
| -------------------------------------- | --------: | --------: | --------: |
| 2-opt (best improvement)               |      1.22 |      2.60 |      3.34 |
| Random operator                        |      0.95 |      2.50 |      2.94 |
| VND (2-opt, then relocate, then swap)  |  **0.63** |  **1.82** |  **2.67** |
| DQN                                    |      0.68 |      1.90 |      2.70 |
| PPO                                    |      1.07 |      2.83 |      3.11 |

- DQN ends below 2-opt at every size, by 0.53, 0.70 and 0.64 percentage points
  on average, and the 95% paired bootstrap interval of the difference is below
  zero each time. It also beats the random control at 20 and 35 cities; at 50
  cities the interval includes zero.
- DQN ends up close to VND: 81% of the moves it applies are 2-opt moves and
  18% are relocate moves, mostly 2-opt first, then relocate. VND itself, which
  needs no training, is slightly better than DQN at every size; the difference
  is significant at 20 and 35 cities.
- PPO, trained for the same 100,000 steps, is unstable: its results depend
  strongly on the seed, and it is not significantly better than 2-opt or the
  random control at any size.
- For 2-opt, VND and Random the 200-iteration budget does not bind: they stop
  improving by iteration 19, 25 and 52 at the latest. For them, the comparison
  measures which local optimum is reached, not how fast.
- In an extension where the agent also chooses the positions of the move, each
  iteration evaluates one candidate move instead of a whole neighborhood. There,
  a MaskablePPO policy beats a random valid-move control by 6.3 to 13.7 points.
  It remains behind 2-opt at every size (1.69, 4.61 and 7.00%), but evaluates
  200 moves per episode instead of 34,000 to 235,000.

OR-Tools runs guided local search with a limit of 1,000 solutions, so its tour
is a strong reference, not a proven optimum; some per-instance gaps are
negative.

## Method

- **Environment** (`tsp_rl/environment.py`): one Gymnasium environment,
  `TSPEnv`, is shared by training, evaluation and the baselines. At each step
  the agent picks an operator; the environment scans that operator's whole
  neighborhood and applies the best move only if it shortens the tour by more
  than 1e-9. Otherwise the step changes nothing but still uses an iteration.
  Episodes start from the nearest-neighbor tour built from city 0 and end after
  exactly 200 steps.
- **State**: 8 features: the tour length relative to the starting length, each
  operator's last gain and its total gain over the last 10 steps (both relative
  to the starting length), and the fraction of the budget left.
- **Reward**: the decrease in tour length, with a discount of 1, so the return
  equals the total improvement over the episode. Because the remaining budget
  is part of the state, the last step is marked `terminated`, not `truncated`.
- **Agents**: DQN and PPO from Stable-Baselines3, 100,000 training steps per
  seed, 5 seeds. For each seed we keep the checkpoint with the lowest gap on 30
  validation instances. PPO's entropy coefficient (0.01) was also chosen on
  validation; with 0, a pilot run on one seed always picked 2-opt.
- **Baselines**: 2-opt (always 2-opt), Random (uniform choice among the three
  operators, 5 seeds) and VND (2-opt until it fails, then relocate, then swap,
  returning to 2-opt after any improvement).
- **Evaluation**: 300 test instances, 100 each with 20, 35 and 50 cities, drawn
  from seeds disjoint from training and validation and used only for the final
  evaluation. Per-instance gaps are averaged over seeds and compared with a
  paired bootstrap (10,000 resamples). A hypothesis counts as supported only if
  the whole 95% interval is below zero.
- **Position-selection extension** (`tsp_rl/position_env.py`,
  `tsp_rl/position_policy.py`): an action is a triple (operator, i, j), with
  4,850 actions for up to 50 cities. A mask removes moves that are invalid for
  the current size and moves already rejected on the unchanged tour. The policy
  scores each pair of positions with an operator-specific bilinear form plus the
  distance between the two cities, and is trained with MaskablePPO from
  sb3-contrib.

All seeds and hyperparameters are in `configs/experiment.toml`.

## Repository layout

```
configs/experiment.toml   seeds, budget and hyperparameters
tsp_rl/                   instances, operators, environments, baselines, OR-Tools reference, position policy
scripts/                  training, evaluation, and generation of tables and figures
tests/                    pytest suite; operators are checked against brute-force enumeration
results/models/           selected checkpoints and per-seed training summaries
results/test_*.csv        test logs, one row per instance and iteration
results/report_assets/    summary tables and figures used by the report and slides
report/                   report, PDF and LaTeX source (XeLaTeX)
presentation/             slides, PDF and LaTeX source (pdfLaTeX)
```

## Setup

Python 3.11 or newer is required. Everything runs on a CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
pytest -q
```

Dependencies are pinned in `requirements.txt`; on Linux x86-64 this installs
the CPU-only build of PyTorch.

## Reproducing the results

Run from the repository root:

```bash
# Baselines on the test set (2-opt, VND and a single-seed Random run)
python -m scripts.evaluate --split test --output results/test_baselines.csv

# Random control over 5 seeds
python -m scripts.evaluate --split test --methods random \
  --eval-seeds 101 202 303 404 505 --output results/test_random_5seeds.csv

# Train each agent and evaluate the selected checkpoint
for seed in 101 202 303 404 505; do
  for agent in dqn ppo position_ppo; do
    python -m scripts.train --agent "$agent" --seed "$seed"
    python -m scripts.evaluate --split test --methods "$agent" \
      --model "results/models/${agent}_seed_${seed}.zip" --training-seed "$seed" \
      --output "results/test_${agent}_seed_${seed}.csv"
  done
done

# Random control for the position-selection extension
python -m scripts.evaluate --split test --methods position_random \
  --eval-seeds 101 202 303 404 505 --output results/test_position_random_5seeds.csv

# Tables and figures in results/report_assets/
python -m scripts.make_report_assets results/test_*.csv
```

When both the single-seed and the 5-seed Random runs are present,
`make_report_assets` uses the 5-seed run.

On our laptop, with one CPU thread, training took on average about 73 seconds
per seed for DQN, 86 seconds for PPO and 7 minutes for the position-selection
agent, validation included. The first test evaluation took about 15 minutes,
most of it spent solving the OR-Tools reference tours, which are then cached in
`results/references.csv` (not tracked).

## Limitations

- Instances are uniform random points with at most 50 cities, always started
  from the same nearest-neighbor tour. We did not test clustered instances,
  TSPLIB or larger sizes.
- Only improving moves are applied and there is no perturbation step, so every
  method that scans whole neighborhoods reaches its first local optimum long
  before the budget runs out, and stays there.
- The training budget is small (100,000 steps per seed) so that everything runs
  on a laptop. PPO's instability is only established at this budget.

## Authors

Mohamed El Amine Kherroubi, Mounir Sofiane Mostefai and Ouail Chabane.

## License

MIT. See [LICENSE](LICENSE).
