# RL operator selection vs. local search on TSP

First working implementation of the experiment in [PLAN.md](PLAN.md). All methods
use one Gymnasium environment. An iteration selects one operator, evaluates its
whole neighborhood, and applies only a move that improves tour length by more
than `1e-9`. A failed move is a no-op that still spends the iteration. Episodes
last exactly 200 iterations. The final step is terminal because remaining time
is part of the observation.

The [report](report/report.md) records the protocol, validation pilots, and
held-out DQN comparison. No team week plan or roles were supplied for this
version.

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

All seeds, the 200-step budget, validation frequency, DQN hyperparameters and
OR-Tools solution limit are in `configs/experiment.toml`. Instance seeds are
separate for validation and test. The test split is only for final evaluation.
Scripts run from the repository root:

```bash
# Short validation pilot for baseline behavior and runtime
python -m scripts.evaluate --split validation --instances 3 \
  --output results/validation_pilot.csv \
  --pilot-summary results/validation_pilot_summary.csv

# Full baseline evaluation (100 instances at each of 20, 35, and 50 cities)
python -m scripts.evaluate --split test --output results/test_baselines.csv

# Train one configured DQN seed; repeat for the five seeds in the config
python -m scripts.train --seed 101

# Evaluate the selected checkpoint on the same test instances
python -m scripts.evaluate --split test --methods dqn \
  --model results/models/dqn_seed_101.zip --training-seed 101 \
  --output results/test_dqn_seed_101.csv

# After all five DQN test CSVs exist, regenerate the report tables and figures
python -m scripts.make_report_assets \
  results/test_baselines.csv results/test_dqn_seed_*.csv
```

The configured training seeds are `101`, `202`, `303`, `404`, and `505`.
Repeat the training and DQN evaluation commands with each seed to regenerate
all five checkpoints and test CSVs. The selected checkpoints, per-seed
summaries, final test CSVs, and generated report assets are saved in `results/`.
The local validation-score logs in `results/models/*_validation.csv` are
ignored by git, as are the OR-Tools reference cache and detailed validation
pilot CSVs. The full baseline reference-and-evaluation run took about
14.5 minutes on this CPU; each later DQN test replay took roughly 13–19
seconds. Gap and candidate-count tables regenerate deterministically from
the saved test CSVs; wall-clock timings vary by laptop and system load.

`evaluate.py` writes one row per instance and iteration with the coordinate
hash, starting and current tour length, gap to OR-Tools, candidate moves
evaluated, cumulative candidate moves, elapsed episode time, operator and
whether it improved. The report script checks instance identity and complete
episodes before combining result CSVs. OR-Tools tours are cached in
`results/references.csv` by exact city coordinates and solution limit. The gap
uses the floating-point length of the OR-Tools tour; negative gaps are valid.
The validation pilot summary records the first iteration at which 2-opt fails
to improve, or all three neighborhoods have failed without an intervening
improvement for random selection and VND. An empty iteration means the pilot
did not establish a local optimum within the budget.
Training prepares validation references before its timer, then saves the best
validation checkpoint, a small per-seed summary for the report, and a local
validation-score log. These commands may take
substantial time on a laptop. All five configured DQN seeds have completed;
the held-out test evaluation and report assets have also been generated.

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

## Pilot observations (validation only)

The approved baseline pilot used three fixed validation instances at each of
20, 35, and 50 cities. All 27 baseline episodes reached their relevant local
optimum by iteration 24: 2-opt by iterations 4–16, random selection by 5–24,
and VND by 6–18. The 200-iteration budget did not bind in this small pilot.
This is a warning for interpreting the final gap; it is not a test result.
The iteration curves will show speed differences that the final gap may hide.
The exact pilot counts are in `results/validation_pilot_summary.csv`.

The one approved DQN timing pilot used seed 101 and 100,000 training steps.
Validation-reference preparation took about 68 seconds; the timed training and
validation phase took 62.8 seconds. The selected checkpoint is from step
90,000, with a mean gap of 2.272% on 30 validation instances. This result does
not establish H1 or H2; those need the held-out test set and all five seeds.
