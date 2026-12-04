# RL operator selection vs. local search on TSP

First working implementation of the experiment in [PLAN.md](PLAN.md). All methods
use one Gymnasium environment. An iteration selects one operator, evaluates its
whole neighborhood, and applies only a move that improves tour length by more
than `1e-9`. A failed move is a no-op that still spends the iteration. Episodes
last exactly 200 iterations. The final step is terminal because remaining time
is part of the observation.

No results are committed: run every command below from scratch, then write
the results, analysis and conclusion of the [report](report/report.md) from the
regenerated tables and figures. No team week plan or roles were supplied for
this version.

## Setup

Use Python 3.11 or 3.12 on a CPU laptop: the pinned NumPy, PyTorch and
OR-Tools releases have no wheels for newer versions. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
pytest -q
ruff check .
ruff format --check .
```

Dependencies are pinned in `requirements.txt`. On Linux x86-64, this installs
the CPU-only PyTorch wheel; no GPU is needed.

## Reproduce the experiment

All seeds, the 200-step budget, validation frequency, agent definitions, DQN
and PPO hyperparameters and the OR-Tools solution limit are in
`configs/experiment.toml`. Instance seeds are separate for validation and test.
The test split is only for final evaluation. Scripts run from the repository
root:

```bash
# Short validation pilot for baseline behavior and runtime
python -m scripts.evaluate --split validation --instances 3 \
  --output results/validation_pilot.csv \
  --pilot-summary results/validation_pilot_summary.csv

# Full baseline evaluation (100 instances at each of 20, 35, and 50 cities)
python -m scripts.evaluate --split test --output results/test_baselines.csv

# Train one seed of an agent from the [agents] table (the default is dqn)
python -m scripts.train --agent dqn --seed 101

# Evaluate the selected checkpoint on the same test instances
python -m scripts.evaluate --split test --methods dqn \
  --model results/models/dqn_seed_101.zip --training-seed 101 \
  --output results/test_dqn_seed_101.csv

# After every agent's five test CSVs exist, regenerate the tables and figures
python -m scripts.make_report_assets \
  results/test_baselines.csv results/test_*_seed_*.csv
```

Each agent is trained and evaluated with the five configured training seeds,
`101`, `202`, `303`, `404`, and `505`. For all agents of the setting without
kicks:

```bash
for agent in dqn ppo dqn_extended ppo_extended; do
  for seed in 101 202 303 404 505; do
    python -m scripts.train --agent "$agent" --seed "$seed"
    python -m scripts.evaluate --split test --methods "$agent" \
      --model "results/models/${agent}_seed_${seed}.zip" \
      --training-seed "$seed" --output "results/test_${agent}_seed_${seed}.csv"
  done
done
```

The iterated-local-search setting has its own baselines, agent and assets:

```bash
python -m scripts.evaluate --split test --kicks \
  --output results/kicks/test_baselines.csv
for seed in 101 202 303 404 505; do
  python -m scripts.train --agent dqn_kicks --seed "$seed"
  python -m scripts.evaluate --split test --kicks --methods dqn_kicks \
    --model "results/models/dqn_kicks_seed_${seed}.zip" \
    --training-seed "$seed" --output "results/kicks/test_dqn_kicks_seed_${seed}.csv"
done
python -m scripts.make_report_assets results/kicks/test_*.csv \
  --output-dir results/report_assets/kicks
```

The selected checkpoints, per-seed summaries, final test CSVs, and generated
report assets are saved in `results/`.
The local validation-score logs in `results/models/*_validation.csv` are
ignored by git, as are the OR-Tools reference cache and detailed validation
pilot CSVs. The first baseline evaluation solves and caches every OR-Tools
reference tour, which took about a quarter of an hour on a laptop CPU; later
runs reuse the cache. Gap and candidate-count tables regenerate
deterministically from the saved test CSVs; wall-clock timings vary by laptop
and system load.

`evaluate.py` writes one row per instance and iteration with the coordinate
hash, whether the run kicks, the starting, current and best tour length, the
gap of the best tour to OR-Tools, candidate moves evaluated, cumulative
candidate moves, elapsed episode time, the operator, whether it improved and
whether a kick followed. Without kicks the best tour is the current tour. The
report script checks instance identity, complete episodes and a single kick
setting before combining result CSVs. OR-Tools tours are cached in
`results/references.csv` by exact city coordinates and solution limit. The gap
uses the floating-point length of the OR-Tools tour; negative gaps are valid.
The validation pilot summary records the first iteration at which 2-opt fails
to improve, or all three neighborhoods have failed without an intervening
improvement for random selection and VND. An empty iteration means the pilot
did not establish a local optimum within the budget.
The report script also writes `wasted_action_summary.csv`. For each method
and size, it gives the share of steps that rerun an operator that already
failed on the same unchanged tour. Every operator is a deterministic full scan,
so such a step is a certain no-op: a "wasted action" in Kallestad's thesis.
The table also gives the share taken while another of the method's operators
was still untried on that tour, and the number of episodes, each agent seed
counted separately, that proved a local optimum for all of the method's
operators. `paired_comparisons.csv` holds, for each agent and size, H1 (agent
minus 2-opt), H2 (agent minus random) and, when VND ran, a descriptive
comparison with VND. Each bootstrap interval is seeded from its own table cell,
so adding an agent or VND to a report changes no other interval.
`agent_training_summary.csv` and `agent_seed_summary.csv` give each agent's
training times, selected checkpoints and per-seed gaps.
Training prepares validation references before its timer, then saves the best
validation checkpoint, a small per-seed summary for the report, and a local
validation-score log. In the summary, `training_seconds` is the time spent
learning; the checkpoint validations run inside the same timer are reported
apart as `validation_seconds`, so validation never inflates the training time.
These commands may take substantial time on a laptop.

## Working decisions from PLAN.md

- Main comparison: DQN versus best-improvement 2-opt, using the same instances,
  nearest-neighbor starts from city 0, and 200 iterations. Random operator
  selection is the control; VND is an extra baseline.
- Operators: 2-opt, relocate, and swap. Ties use first index order. Each action
  scans one complete neighborhood and applies its best improving move.
- State: current length / initial length; each operator's last gain and its
  gain over the last ten iterations, both / initial length; iterations left /
  200. Reward is the unscaled reduction in tour length, with discount `γ = 1`.
- Instances: uniform points in `[0, 1]²`. Training draws sizes uniformly from
  20 through 50. Test sizes are 20, 35, and 50, with 100 fixed instances each.
- Reference: OR-Tools `PATH_CHEAPEST_ARC` followed by guided local search, using
  distances rounded after multiplying by one million and a fixed solution
  limit. It is a reference, not a proven optimum.
- Evaluation: test instances and starting tours are shared across methods.
  Report the mean final gap and a paired bootstrap 95% interval for DQN minus
  each main baseline at each city count. The hypothesis is supported only when
  the whole interval is below zero; retain negative gaps and report every seed.
- Timing: report training time per run separately from the median wall-clock
  inference time per 200-step test episode, with DQN on one CPU thread. Report
  evaluated candidate moves alongside gaps.
- Checkpoints are selected by mean validation gap. Training seeds are separate;
  DQN starts from the pinned Stable-Baselines3 defaults except for `γ = 1`;
  no hyperparameter is tuned on test instances.
- Outputs: commit the selected small models and final result CSVs after approved
  runs. Keep training logs out of git. The eventual report is English Markdown
  in `report/`; its week plan and roles need the team's input.

These settings were approved for the first working version. No team week plan
or roles were provided for this version. Training batches require a separate
go-ahead.

## Extensions decided after the first results

These were decided after the paper review, when asked to fix its limitations.
H1 and H2 still rest only on the specified `dqn` agent and state without kicks;
everything below is beyond that and is reported apart from the H1 and H2
decisions.

- Wasted actions: the first DQN test runs often reran an operator that had
  already failed on the same tour. The specified state cannot
  show such a failure once the ten-step gain window empties. Kallestad's thesis
  calls these wasted actions and adds the last action and its outcome to the
  state; Lu et al. add each recent action's effect.
- Extended state, beyond the specification: the specified features, then, per
  operator, whether it already failed on the current tour, then the best length
  / initial length. Without kicks the best length repeats the current one.
- PPO, the specification's extension: Stable-Baselines3 defaults except
  `γ = 1`, with the same environment, budget, seeds, validation and checkpoint
  rule as DQN. Agents: `dqn` and `ppo` with the specified state;
  `dqn_extended` and `ppo_extended` with the extended state.
- Kick setting, beyond the specification: iterated local search, so the
  200-iteration budget binds. Once all of a method's operators have failed on
  the current tour (2-opt alone for 2-opt local search, all three otherwise),
  the environment kicks the best tour found. The trigger is each method's own
  proven local optimum, so 2-opt is not charged for neighborhoods it never
  uses; Lu et al. instead perturb after a fixed number of failures. The kick
  exchanges two adjacent random segments of at least two cities each,
  A B C D → A C B D, which no single 2-opt, relocate or swap move undoes. Kicks
  are seeded per instance, VND restarts at 2-opt after a kick, and the gap
  scores the best tour found. The agent is `dqn_kicks`: DQN with the extended
  state, since a kick resets every failure flag.
- Reward: the reduction of the best length found (as in da Costa et al.). It
  equals the reduction of the current length, the approved reward, whenever
  there are no kicks.
