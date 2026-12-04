# RL operator selection versus local search on the TSP

> **Status:** draft. Sections 5 to 7 are written only after every command in
> the [README](../README.md) has been rerun from scratch, from the tables and
> figures in `results/report_assets/` and `results/report_assets/kicks/`.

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

H1 and H2 concern only the specified DQN agent and state, without kicks. PPO,
the extended state, the kick setting and the position-choice agent (sections 2
and 4) are extensions, compared with the same paired intervals but reported
apart from H1 and H2.

## 2. Modeling: state, action, and reward

The Gymnasium environment holds a tour and a 200-step finite horizon. One
action chooses one of three complete neighborhoods: 2-opt, relocate, or swap.
The environment evaluates every candidate in that neighborhood and applies
its best move only when its gain exceeds `1e-9`; otherwise the step is a no-op.
No method stops early. Candidate evaluations are logged because neighborhood
sizes differ.

The specified eight-element observation contains the current tour length
divided by its initial length; for each operator, its gain at last use and its
gain summed over the last ten steps, each divided by initial length; and the
fraction of steps remaining. The reward is the unscaled reduction of the best
tour length found. Without kicks the tour never lengthens, so this is the
reduction in tour length and the rewards sum to initial minus final length.
The discount factor is `γ = 1`, matching that finite-horizon objective. The
200th step is terminal. Remaining time is included because it is part of the
state in a finite-horizon task, as analyzed by
[Pardo et al.](<../papers/Time Limits in Reinforcement Learning.pdf>).

Every operator is a deterministic scan of its whole neighborhood, so rerunning
one that already failed on the same tour is a certain no-op. Once the ten-step
gain window empties, the specified state cannot show such a failure.
[Kallestad's deep-RL hyperheuristic](<../papers/Developing an Intelligent Hyperheuristic for Combinatorial Optimization Problems using Deep Reinforcement Learning.pdf>)
calls these wasted actions and puts the last action and its outcome in the
state; the
[learning-based CVRP method](<../papers/A Learning-Based Iterative Method for Solving Vehicle Routing Problems.pdf>)
of Lu et al. records each recent action's effect. The **extended state**, an
extension beyond the specification, appends to the specified features, for
each operator, whether it already failed on the current tour, then the best
length found divided by the initial length.

With no-op failures, every method soon reaches a local optimum of its
operators and spends the remaining iterations without change. Lu et al.
perturb the solution after repeated failures. The **kick setting**, also
beyond the specification, is iterated local search: once all of a method's
operators have failed on the current tour (2-opt alone for 2-opt local search,
all three otherwise), the environment exchanges two adjacent random segments
of at least two cities each in the best tour found, a change no single 2-opt,
relocate or swap move can undo. The best tour found is scored, and the reward
on the best length follows
[da Costa et al.](<../papers/Learning 2-opt Heuristics for the Traveling Salesman Problem via Deep Reinforcement Learning.pdf>),
who reward improvements of the best solution.

The **position-choice agent** is the specification's advanced extension. Its
action is one move: an operator and the two tour positions it acts on, as da
Costa et al.'s policy points at the two positions of a 2-opt move. The
environment evaluates only that move and applies it only if it improves, so an
iteration evaluates 1 candidate where the operator agents and baselines
evaluate a whole neighborhood. The specified state has no positions, so the
agent's state appends, for each tour position in tour order, the city's
coordinates, the length of the edge leaving it and a padding flag; da Costa et
al. likewise read coordinates in tour order with edge distances. An action
mask hides moves that do not exist on the instance and moves that already
failed on the current tour, which would be certain no-ops, Kallestad's wasted
actions. Its control, random move selection, draws an operator uniformly and
then one of its allowed moves.

## 3. Organization: week plan and roles

No team week plan or role allocation was provided for this version. Work is
organized by the milestones in [PLAN.md](../PLAN.md): protocol approval,
shared environment, baselines and reference evaluation, DQN, PPO, and the
report. This section records that organization without assigning fictional
roles.

## 4. Technical choices

Instances are uniform random points in `[0, 1]²`. Training draws city counts
uniformly from 20 through 50. Validation and test use separate fixed seeds;
validation uses 30 instances and test 100 instances each at 20, 35, and 50
cities. A nearest-neighbor tour
starts from city 0, with index-order ties. All methods use the same environment,
instances, starting tours, operator code, and step budget.

The main baseline always chooses 2-opt. Uniform random selection chooses each
operator with probability one third. Variable-neighborhood descent (VND), an
extra baseline, tries 2-opt until it fails, then relocate, then swap, and
returns to 2-opt whenever the tour changes. OR-Tools supplies only the
reference tour: `PATH_CHEAPEST_ARC` followed by guided local search with a
fixed solution limit, no wall-clock cutoff, and distances rounded after
multiplying by one million. The gap uses the reference tour's floating-point
length.

Six agents are trained, each with five seeds and 200,000 steps per seed:

| Agent | Algorithm | Action | State | Kicks |
| :--- | :--- | :--- | :--- | :--- |
| `dqn` (H1, H2) | DQN | operator | specified | no |
| `ppo` | PPO | operator | specified | no |
| `dqn_extended` | DQN | operator | extended | no |
| `ppo_extended` | PPO | operator | extended | no |
| `dqn_kicks` | DQN | operator | extended | yes |
| `ppo_positions` | MaskablePPO | operator and positions | specified and tour | no |

DQN and PPO use Stable-Baselines3 defaults with `γ = 1`; the position-choice
agent uses sb3-contrib's `MaskablePPO`, whose defaults are PPO's, also with
`γ = 1`. Its 7,500 actions cover tours padded to 50 cities, and its policy is
the default multilayer perceptron rather than da Costa et al.'s graph and
pointer network. Each run keeps the checkpoint with the lowest mean
validation gap, measured in its own setting. Training time excludes these
checkpoint validations, which are timed separately. The kick setting has its
own baseline runs, with kicks seeded per instance. Random move selection runs
with the baselines of the setting without kicks. Every bootstrap interval is
seeded from its own table cell, so adding an agent or a baseline to a report
changes no other interval. Seeds, budget, reference limit, agents and
hyperparameters are in
[`configs/experiment.toml`](../configs/experiment.toml). Training and inference
run on a CPU. No hyperparameter is selected using test instances.

## 5. Experiments and results

Pending the runs. Planned content, for each setting:

- mean final gap with its 95% interval per method and size
  (`method_summary.csv`);
- the paired H1 and H2 decisions for `dqn`, then the same comparisons and the
  descriptive comparisons with VND and random move selection for the other
  agents (`paired_comparisons.csv`);
- per-seed gaps and training times (`agent_seed_summary.csv`,
  `agent_training_summary.csv`);
- inference time and candidate moves (`resource_summary.csv`);
- local optima and wasted actions (`baseline_optimum_summary.csv`,
  `wasted_action_summary.csv`);
- the gap curves, gap distributions and operator choices.

## 6. Analysis, failure cases, and limits

Pending the runs.

## 7. Conclusion and next steps

Pending the runs.
