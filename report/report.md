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

**Pending:** the 100-instance-per-size held-out test evaluation. The mean-gap and paired
H1/H2 tables, per-seed results, resource table, gap curves, gap distributions,
and operator-choice figure will be inserted from generated report assets.

## 6. Analysis, failure cases, and limits

The 200-step budget did not bind for any baseline episode in the nine-instance
validation pilot: all reached a local optimum by step 24. Thus the final gap
may mostly compare local optima, while per-iteration curves can still compare
how quickly methods improve. This is a small validation sample and cannot
establish how often the budget binds on the test set.

The main comparison remains untested. Candidate-neighborhood sizes differ,
which is why evaluated moves accompany iteration counts. The reference is an
OR-Tools heuristic tour, so its gap does not measure distance from a certified
optimum. Failure cases and hypothesis decisions await held-out results.

## 7. Conclusion and next steps

**Pending held-out results.** The present pilots verify that the code runs and
flag a nonbinding budget in a small validation sample. They do not establish
whether learned operator selection beats 2-opt or random selection. After the
main DQN comparison, the plan calls for PPO and then, if feasible, a separate
position-choice extension. Their outcomes must be reported from actual runs.
