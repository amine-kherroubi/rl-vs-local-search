# RL operator selection versus local search on the TSP

## 1. Problem and testable hypothesis

We ask whether a reinforcement-learning agent that chooses a tour-improvement
operator can finish with a shorter Euclidean traveling-salesperson tour than
classical local search when both receive 200 operator-selection iterations.
Every method starts from the same nearest-neighbor tour on each instance.

- **H1:** DQN has a lower mean final gap to an OR-Tools reference tour than
  best-improvement 2-opt local search at each of 20, 35, and 50 cities.
- **H2:** DQN has a lower mean final gap than uniform random selection among
  2-opt, relocate, and swap at each size. This tests whether learned selection
  helps beyond access to the extra operators.

The main metric is `100 × (L_method − L_reference) / L_reference`, where lengths
are measured using floating-point Euclidean distances. The OR-Tools tour is a
reference, not a proven optimum; negative gaps remain in the data. For each
size, the DQN gap is averaged over five training seeds within each test
instance. We then bootstrap the paired per-instance gap differences (DQN minus
baseline) for a 95% confidence interval. A hypothesis is supported at that
size only if the entire interval is below zero. The protocol is specified in
[PLAN.md](../PLAN.md).

## 2. Modeling: state, action, and reward

The Gymnasium environment holds a tour and a 200-step finite horizon. One
action chooses one of three complete neighborhoods: 2-opt, relocate, or swap.
The environment evaluates every candidate in that neighborhood and applies
its best move only when its gain exceeds `1e-9`; otherwise the step is a no-op.
No method stops early. Candidate evaluations are logged because neighborhood
sizes differ.

The eight-element observation contains the current tour length divided by its
initial length; for each operator, its gain at last use and its gain summed over
the last ten steps, each divided by initial length; and the fraction of steps
remaining. The reward is the unscaled reduction in tour length, so rewards
sum to initial minus final length. The discount factor is `γ = 1`, matching
that finite-horizon objective. The 200th step is terminal. Remaining time is
included because it is part of the state in a finite-horizon task, as analyzed
by [Pardo et al.](<../papers/Time Limits in Reinforcement Learning.pdf>).

The operator-selection framing is related to a
[learning-based CVRP method](<../papers/A Learning-Based Iterative Method for Solving Vehicle Routing Problems.pdf>)
and [Kallestad's deep-RL hyperheuristic](<../papers/Developing an Intelligent Hyperheuristic for Combinatorial Optimization Problems using Deep Reinforcement Learning.pdf>).
Their problem domains and settings differ from this TSP experiment. A
[TSP study by da Costa et al.](<../papers/Learning 2-opt Heuristics for the Traveling Salesman Problem via Deep Reinforcement Learning.pdf>)
learns which 2-opt positions to use; position choice is a later extension here.

## 3. Organization: week plan and roles

No team week plan or role allocation was provided for this version. Work is
organized by the milestones in [PLAN.md](../PLAN.md): protocol approval,
shared environment, baselines and reference evaluation, DQN, and the report.
This section records that organization without assigning fictional roles.

## 4. Technical choices

Instances are uniform random points in `[0, 1]²`. Training draws city counts
uniformly from 20 through 50. Validation and test use separate fixed seeds;
test uses 100 instances each at 20, 35, and 50 cities. A nearest-neighbor tour
starts from city 0, with index-order ties. All methods use the same environment,
instances, starting tours, operator code, and step budget.

The main baseline always chooses 2-opt. Uniform random selection chooses each
operator with probability one third. Variable-neighborhood descent (VND), an
extra baseline, tries 2-opt until it fails, then relocate, then swap, and
returns to 2-opt after an improvement. OR-Tools supplies only the reference
tour: `PATH_CHEAPEST_ARC` followed by guided local search with a fixed solution
limit, no wall-clock cutoff, and distances rounded after multiplying by one
million. The gap uses the reference tour's floating-point length.

DQN uses Stable-Baselines3 defaults with `γ = 1`; the starting run has 100,000
steps per seed and five configured seeds. It selects the checkpoint with the
lowest mean validation gap. Seeds, budget, reference limit, and hyperparameters
are in [`configs/experiment.toml`](../configs/experiment.toml). Training and
inference run on a CPU. No hyperparameter is selected using test instances.

## 5. Experiments and results

### Validation pilots only

The baseline pilot used three validation instances per size. The table gives
mean final gap and the latest first-local-optimum iteration among the three
instances. Each method reached its relevant local optimum on all three
instances at every size. The 2-opt baseline checks its own neighborhood;
random selection and VND require failures in all three neighborhoods without
an intervening improvement. These observations come from
[`results/validation_pilot_summary.csv`](../results/validation_pilot_summary.csv).

| Cities | Method | Mean final gap (%) | Latest local-optimum step |
| ---: | :--- | ---: | ---: |
| 20 | 2-opt | 0.347 | 7 |
| 20 | Random | 0.250 | 12 |
| 20 | VND | 0.203 | 11 |
| 35 | 2-opt | 7.016 | 8 |
| 35 | Random | 4.477 | 14 |
| 35 | VND | 5.031 | 14 |
| 50 | 2-opt | 1.777 | 16 |
| 50 | Random | 1.065 | 24 |
| 50 | VND | 1.777 | 18 |

The approved DQN timing pilot trained seed 101 for 100,000 steps. Its selected
checkpoint was at step 90,000, with mean gap **2.272% on 30 validation
instances** and **62.8 seconds** for timed training and validation. Preparing
the fixed OR-Tools validation references took about 68 seconds beforehand.
These values come from
[`results/models/dqn_seed_101_summary.csv`](../results/models/dqn_seed_101_summary.csv)
and the measured pilot wall time. They are not held-out test results.

### Held-out comparison

Each method received 200 steps on the same 100 test instances at each size.
Each DQN instance gap below is averaged over the five training seeds before
computing its method mean and bootstrap interval. The intervals resample
instances 10,000 times with the configured bootstrap seed. The complete
per-iteration results are in `results/test_*.csv`; the generated tables and
figures are in [`results/report_assets/`](../results/report_assets/).

| Cities | Method | Mean final gap (%) | 95% CI (%) |
| ---: | :--- | ---: | :--- |
| 20 | 2-opt | 1.218 | [0.798, 1.692] |
| 20 | Random | 1.182 | [0.693, 1.738] |
| 20 | VND | 0.634 | [0.342, 0.979] |
| 20 | DQN | 0.683 | [0.378, 1.035] |
| 35 | 2-opt | 2.598 | [1.994, 3.252] |
| 35 | Random | 2.152 | [1.714, 2.611] |
| 35 | VND | 1.817 | [1.334, 2.370] |
| 35 | DQN | 1.898 | [1.418, 2.439] |
| 50 | 2-opt | 3.344 | [2.843, 3.860] |
| 50 | Random | 2.889 | [2.412, 3.371] |
| 50 | VND | 2.666 | [2.230, 3.116] |
| 50 | DQN | 2.702 | [2.261, 3.138] |

The predeclared decision uses **paired** differences, rather than overlap of
the method intervals above. A negative difference favors DQN.

| Cities | Comparison | Mean difference (percentage points) | Paired 95% CI | Supported |
| ---: | :--- | ---: | :--- | :--- |
| 20 | H1: DQN − 2-opt | −0.534 | [−0.900, −0.250] | Yes |
| 20 | H2: DQN − random | −0.499 | [−1.013, −0.088] | Yes |
| 35 | H1: DQN − 2-opt | −0.700 | [−0.990, −0.440] | Yes |
| 35 | H2: DQN − random | −0.254 | [−0.666, 0.240] | No |
| 50 | H1: DQN − 2-opt | −0.642 | [−0.865, −0.425] | Yes |
| 50 | H2: DQN − random | −0.187 | [−0.650, 0.292] | No |

Per-seed final DQN gaps show the training variation directly. The selected
checkpoint step and timed training plus validation duration are also shown.
OR-Tools validation-reference preparation is excluded from these durations.

| DQN seed | 20-city gap (%) | 35-city gap (%) | 50-city gap (%) | Selected step | Training seconds |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 101 | 0.698 | 1.897 | 2.757 | 90,000 | 62.8 |
| 202 | 0.686 | 1.873 | 2.666 | 20,000 | 76.4 |
| 303 | 0.678 | 1.843 | 2.693 | 50,000 | 72.3 |
| 404 | 0.634 | 1.916 | 2.698 | 30,000 | 76.2 |
| 505 | 0.721 | 1.960 | 2.699 | 50,000 | 75.8 |

Training averaged 72.7 seconds per DQN seed. The next table reports median
wall-clock time per 200-step test episode and mean candidate moves evaluated.
Times exclude OR-Tools reference solving and were measured with one CPU thread.
They are measurements on this laptop and will vary with hardware and load.

| Cities | Method | Median episode time (ms) | Mean candidate moves |
| ---: | :--- | ---: | ---: |
| 20 | 2-opt | 13.9 | 34,000 |
| 20 | Random | 20.1 | 48,117 |
| 20 | VND | 27.2 | 38,114 |
| 20 | DQN | 35.4 | 50,526 |
| 35 | 2-opt | 16.5 | 112,000 |
| 35 | Random | 28.2 | 154,586 |
| 35 | VND | 40.5 | 119,603 |
| 35 | DQN | 42.6 | 167,332 |
| 50 | 2-opt | 18.3 | 235,000 |
| 50 | Random | 35.8 | 319,026 |
| 50 | VND | 53.6 | 246,736 |
| 50 | DQN | 52.2 | 348,272 |

![Mean gap over all 200 iterations](../results/report_assets/gap_by_iteration.png)

![Mean gap during the first 50 iterations](../results/report_assets/gap_by_iteration_early.png)

![Per-instance final gap distributions](../results/report_assets/gap_distribution.png)

![DQN operator choices across episodes](../results/report_assets/operator_choices.png)

## 6. Analysis, failure cases, and limits

**H1 is supported at all three tested sizes under the declared decision
rule.** DQN's mean gap is lower than 2-opt's by 0.534, 0.700, and 0.642
percentage points at 20, 35, and 50 cities. **H2 is supported only at 20
cities.** At 35 and 50 cities DQN's mean is lower than random selection's,
but the paired intervals include zero, so those cases are inconclusive.
VND has a slightly lower descriptive mean gap than DQN at every size; no
VND-versus-DQN hypothesis test was predeclared.

The validation pilot's budget warning holds on the full test set. Every one
of the 100 episodes per size for each baseline reached its relevant local
optimum before step 200. Their latest first-local-optimum steps were 13, 15,
and 19 for 2-opt; 24, 34, and 44 for random selection; and 17, 22, and 25
for VND at 20, 35, and 50 cities respectively. These values are generated in
[`baseline_optimum_summary.csv`](../results/report_assets/baseline_optimum_summary.csv).
Thus the final baseline gaps mostly compare the local optima reached, while
the early-iteration curve shows speed differences. DQN can still change a
tour later; its operator-choice figure includes many no-op steps and should
not be read as a pure improvement-choice distribution.

There are instance-level failures behind the better DQN means. The DQN gap
averaged across seeds is worse than 2-opt on 2, 10, and 6 of the 100 instances
at 20, 35, and 50 cities, respectively. It is worse than random selection on
18, 26, and 42 instances. These counts use the same paired final-gap data as
the H1/H2 decisions. The gap distributions overlap substantially, especially
at 35 and 50 cities.

Equal iteration counts do not imply equal computational work: at 50 cities
DQN evaluates about 348,272 candidate moves per episode versus 235,000 for
2-opt and takes a median 52.2 ms versus 18.3 ms. Random selection was run
once per test instance, so its own action-selection variance is not averaged
over multiple random seeds. The study covers uniformly sampled Euclidean
instances of at most 50 cities, and the OR-Tools reference is heuristic rather
than a certified optimum. These facts limit broader claims.

## 7. Conclusion and next steps

Under the fixed 200-iteration protocol, the trained DQN operator selector
beats classical 2-opt on mean gap at all three tested sizes. Evidence that
learning the operator choice helps beyond random access to the same three
operators is limited to 20-city instances. VND remains a strong, simple
extra baseline. The result is therefore positive for H1 but mixed for H2,
with more candidate evaluations and CPU time for DQN than for 2-opt.

With more time, the next planned comparison is PPO under the same environment,
seeds, and budget. The later position-choice extension would change the state
and action space and must be reported separately. Neither has been run here,
so no outcome is claimed for them.
