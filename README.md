# RL operator selection vs. local search on TSP

Code for the experiment in [SPECIFICATION.md](SPECIFICATION.md), with every
decision and its reason [below](#working-decisions). All methods use one
Gymnasium environment. An iteration selects one operator, evaluates its
whole neighborhood, and applies only a move that improves tour length by more
than `1e-9`. A failed move is a no-op that still spends the iteration. Episodes
last exactly 200 iterations. The final step is terminal because remaining time
is part of the observation. In the advanced extension, the agent also chooses
the positions, and an iteration evaluates that single move (see
[below](#advanced-extension-the-agent-also-chooses-the-position)).

No results are committed yet: run every command below from scratch, then write
the results, analysis and conclusion of the [report](report/report.md) from the
regenerated tables and figures. [PROMPT.md](PROMPT.md) gives a coding agent
these steps.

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
the CPU-only PyTorch wheel; no GPU is needed. `sb3-contrib` provides
`MaskablePPO` for the position-choice agent only.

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
for agent in dqn ppo dqn_extended ppo_extended ppo_positions; do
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

By default `evaluate.py` runs every baseline of its setting: 2-opt, random
selection and VND, plus, without `--kicks`, the single-move control
`random_move` of the position-choice extension (see below).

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
operators. Single-move methods (`random_move`, `ppo_positions`) are left out of
this table and of the local-optimum table: one failed move proves no local
optimum, and their action mask already forbids rerunning it.
`paired_comparisons.csv` holds, for each agent and size, H1 (agent minus 2-opt),
H2 (agent minus random) and, when they ran, descriptive comparisons with VND
and with `random_move`. Each bootstrap interval is seeded from its own table
cell, so adding an agent or a baseline to a report changes no other interval.
`agent_training_summary.csv` and `agent_seed_summary.csv` give each agent's
training times, selected checkpoints and per-seed gaps.
Training prepares validation references before its timer, then saves the best
validation checkpoint, a small per-seed summary for the report, and a local
validation-score log. In the summary, `training_seconds` is the time spent
learning; the checkpoint validations run inside the same timer are reported
apart as `validation_seconds`, so validation never inflates the training time.
These commands may take substantial time on a laptop.

## Working decisions

These settings were approved for the first working version, each with its
reason.

- Hypotheses: H1, DQN ends with a lower mean final gap than best-improvement
  2-opt local search; H2, lower than random operator selection. H1 alone could
  be won just by having three operators instead of one; H2 checks that the
  learned choice matters.
- One iteration: choose one operator, scan its whole neighborhood, and apply
  its best move only if it improves; otherwise the tour stays unchanged and the
  iteration still counts. Applying a worsening move could cycle, since the
  reverse move then improves. Rejected alternative: every method scans all
  three neighborhoods at every iteration. The agent would pay for evaluations
  it never sees, since the specified state holds past gains, not current ones,
  and the specification's 2-opt local search would become a greedy rule across
  all three operators.
- Main comparison: DQN versus best-improvement 2-opt, using the same instances,
  nearest-neighbor starts from city 0, and 200 iterations. Random operator
  selection is the control: it tests "no strategy". VND is an extra baseline:
  it tests whether learning beats a classical hand-made schedule at the same
  budget.
- Operators: 2-opt, relocate, and swap. Ties use first index order and an
  improvement must exceed `1e-9`, so reruns are deterministic and float noise
  never counts as a move. Neighborhood sizes differ (at 50 cities, 1,175 2-opt
  moves, 1,225 swaps and 2,400 relocations), so evaluated candidate moves are
  reported next to every result.
- State: current length / initial length; each operator's last gain and its
  gain over the last ten iterations, both / initial length; iterations left /
  200. The last gain shows at once that an operator just failed, which the
  window sum hides. Reward is the unscaled reduction in tour length, with
  discount `γ = 1`: the return then equals the total reduction that the metric
  measures, and the horizon is finite and part of the state.
- Instances: uniform points in `[0, 1]²`, with separate seeds per split so
  nothing leaks between them. Training draws sizes uniformly from 20 through
  50; the state is size-normalized, so one policy serves every size. Test sizes
  are 20, 35, and 50, with 100 fixed instances each, for tighter intervals than
  30 would give.
- Reference: OR-Tools `PATH_CHEAPEST_ARC` followed by guided local search, using
  distances rounded after multiplying by one million and a fixed solution
  limit, which, unlike a time limit, gives the same tour on every laptop. It is
  a reference, not a proven optimum.
- Evaluation: test instances and starting tours are shared across methods.
  Report the mean final gap and a paired bootstrap 95% interval for DQN minus
  each main baseline at each city count. The hypothesis is supported only when
  the whole interval is below zero; retain negative gaps and report every seed.
- Timing: report training time per run separately from the median wall-clock
  inference time per 200-step test episode, with agents on one CPU thread so
  that timings stay comparable. Report evaluated candidate moves alongside gaps.
- Checkpoints are selected by mean validation gap. Training seeds are separate;
  DQN starts from the pinned Stable-Baselines3 defaults except for `γ = 1`;
  no hyperparameter is tuned on test instances.
- Outputs: commit the selected small models and final result CSVs, so that
  teammates can regenerate the tables and figures without retraining. Keep
  training logs out of git. The report is English Markdown in `report/`, since
  the specification does not choose a language.

On 2026-12-04 the team approved running every command in this README and
committing its outputs.

Risks named before the runs, for the analysis:

- The budget may not bind. If every method reaches a local optimum early, the
  final gap only compares local optima, and the gap curves carry the speed
  comparison. The validation pilot and `baseline_optimum_summary.csv` show it.
- The agent may learn a VND-like rule. The operator-choice figure shows it;
  that still answers the research question.
- The position-choice agent may do worse than random, given a plain network on
  raw coordinates. The result is reported as it is.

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

## Run sizes revised after the first results

In the first DQN runs (100,000 steps, 10 validation instances per size), the
five seeds' best validation gaps were nearly equal, two pairs of seeds tied
exactly, and the selected checkpoints ranged from step 20,000 to 90,000: 30
validation instances barely told checkpoints apart. Each seed took about 70
seconds. For every agent, therefore:

- 200,000 training steps per seed instead of 100,000: 1,000 episodes, 20 DQN
  target-network updates at the default interval instead of 10, and 98 PPO
  updates instead of 49.
- 30 validation instances per size instead of 10, checked every 20,000 steps
  instead of 10,000, so each run still compares 10 checkpoints. PPO runs
  compare an 11th: their 98 rollouts of 2,048 steps end at step 200,704,
  where the final model is validated too.
- Unchanged: the 200-iteration budget, the 20 to 50 cities, the five seeds, the
  library-default hyperparameters with `γ = 1`, and 100 test instances per
  size. Doubling the test set would roughly double the committed result CSVs.

## Advanced extension: the agent also chooses the position

The specification's advanced extension. Its state goes beyond the
specification, so the team confirmed the choices below on 2026-12-04.

- Agent `ppo_positions`: sb3-contrib `MaskablePPO`, with its defaults, which
  are PPO's, except `γ = 1`, and the same budget, seeds, validation and
  checkpoint rule as the other agents.
- Action: one move, `(operator, first position, second position)`, flattened
  over tours padded to 50 cities (7,500 actions), with each operator's
  positions as in its neighborhood. Da Costa et al. likewise point at the two
  tour positions of a 2-opt move.
- Iteration: the environment evaluates that one move and applies it only if it
  shortens the tour by more than `1e-9`, as for the operator agents. An
  iteration therefore evaluates 1 candidate where a baseline evaluates a whole
  neighborhood (1,175 2-opt moves at 50 cities). `cumulative_evaluated_moves`
  records this next to every result.
- Action mask: moves that do not exist on the instance are masked, and so is a
  move that already failed on the current tour, until the tour changes:
  rerunning it is a certain no-op (Kallestad's wasted action). The mask
  remembers the agent's own attempts and scans no neighborhood. If every move
  has failed, the tour is a local optimum of all three operators, and every
  move is allowed again.
- State, beyond the specification, because the specified state has no
  positions: the specified features, then, for each tour position in tour
  order and zero-padded to 50 cities, the city's coordinates, the length of the
  edge leaving it, and a flag that the position holds a city. Da Costa et al.
  also read coordinates in tour order with edge distances, but encode them
  with a graph network, LSTMs and a pointer decoder; here the policy is the
  default multilayer perceptron.
- Training sizes: 20 to 50 cities like the other agents, so one policy serves
  every test size.
- Control: `random_move` draws an operator uniformly among those with an
  allowed move, then one of its allowed moves uniformly. It is the
  single-move counterpart of random operator selection.
- No kicks: the position-choice environment has neither kicks nor the
  extended state. Its results are reported apart from H1 and H2, against the
  same baselines and with the paired intervals.
