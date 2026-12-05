# RL Operator Selection versus Local Search on the TSP

## 1. Problem and testable hypotheses

We ask whether a reinforcement-learning (RL) agent that selects a tour-improvement
operator at each step can finish with a shorter Euclidean Traveling Salesman
Problem (TSP) tour than classical local search when both receive the same budget
of $T = 200$ iterations. Every method starts from the identical nearest-neighbor
tour from city 0 on uniform random coordinates in $[0, 1]^2$, and uses the same
shared Gymnasium environment and move implementations.

The primary metric is the final percentage gap after 200 iterations relative to a
deterministic Google OR-Tools reference tour:

$$\text{Gap}(\%) = 100 \times \frac{L_{\text{method}} - L_{\text{OR-Tools}}}{L_{\text{OR-Tools}}},$$

where lengths use floating-point Euclidean distances. OR-Tools is a strong
heuristic reference, not a certified optimum, so negative gaps are valid and
retained.

### Operator-selection hypotheses (main experiment)

For each test size $n \in \{20, 35, 50\}$ (100 held-out instances per size),
each learned agent's final gap is averaged across 5 training seeds
(`101, 202, 303, 404, 505`) per instance. We compute a 10,000-sample paired
percentile bootstrap 95% confidence interval (CI) on the per-instance differences
$\text{Gap}_{\text{agent}} - \text{Gap}_{\text{baseline}}$ (negative favors
the agent). A hypothesis is supported at size $n$ only if the entire 95% CI
lies strictly below zero:

- **H1 (vs. classical local search):** Each learned operator selector (**H1-DQN**,
  **H1-PPO**) achieves a lower mean final gap than best-improvement 2-opt local
  search.
- **H2 (vs. random operator control):** Each learned operator selector
  (**H2-DQN**, **H2-PPO**) achieves a lower mean final gap than uniform random
  selection over `{2-opt, relocate, swap}` (averaged over 5 evaluation seeds
  `101..505`), verifying that *learned* operator choice outperforms mere access
  to three operators.
- **Exploratory comparisons:** Agent vs. **VND** (a deterministic hand-crafted
  operator schedule) and **PPO vs. DQN** under the identical environment and
  step budget.

### Advanced position-selection hypothesis (separate comparison)

When the agent selects both the operator and the tour positions `(first, second)`
for a **single** move per iteration (`1` candidate evaluation per step instead
of scanning an $O(n^2)$ neighborhood), search effort per iteration differs by
two to three orders of magnitude. Following the specification and plan, this
extension is kept separate from H1/H2:

- **H-pos:** On held-out instances at $n \in \{20, 35, 50\}$, the position-choosing
  `MaskablePPO` agent (`position_ppo`, 5 training seeds) achieves a lower mean
  final gap after 200 single-move iterations than uniform random valid
  `(operator, first, second)` selection (`position_random`, 5 evaluation seeds),
  verified by the same paired bootstrap 95% CI rule.

---

## 2. Modeling: state, action, and reward

### Operator-selection environment (`TSPEnv`)

To ensure "200 iterations" means the exact same decision budget across all
operator-selection methods, `tsp_rl/environment.py` enforces one shared
definition: one step chooses an operator, scans its entire neighborhood in NumPy,
and applies the first best move only if it shortens the tour by more than
`1e-9` (numerical tie tolerance `1e-12`). A non-improving best move is a no-op
that leaves the tour unchanged, yields `0.0` reward, and still spends the step.
Every episode executes all 200 iterations without early stopping.

- **State (8 floats):**
  1. Normalized tour length $L_t / L_0$,
  2–4. Each operator's gain at its most recent application, divided by $L_0$,
  5–7. Each operator's summed gain over the last 10 steps, divided by $L_0$,
  8. Remaining-iteration fraction $(200 - t) / 200$.
- **Action:** Discrete choice over `{0: 2opt, 1: relocate, 2: swap}`.
- **Reward and horizon:** Unscaled reduction $L_t - L_{t+1}$, with discount
  factor $\gamma = 1.0$ so episode return equals total tour reduction
  $L_0 - L_{200}$. Step 200 returns `terminated=True, truncated=False` because
  remaining time is part of the state (following Pardo et al., *Time Limits in
  Reinforcement Learning*).

Background papers on RL operator selection in CVRP (Lu et al.) and
hyperheuristics (Kallestad) motivated using past operator performance features,
while following `SPECIFICATION.md` strictly on TSP.

### Advanced position-selection environment (`PositionTSPEnv`)

Because the 8-dimensional `TSPEnv` state contains no city geometry or tour
indices, `tsp_rl/position_env.py` extends the observation and action space for
sizes $n \in [20, 50]$ (padded to `max_size = 50`):

- **State ($5 \times 50 + 3 = 253$ floats):** For each tour slot $k \in \{0,\dots,49\}$,
  the ordered city coordinates $(x_{\pi(k)}, y_{\pi(k)})$, incoming and outgoing
  tour edge lengths $d(\pi(k-1), \pi(k))$ and $d(\pi(k), \pi(k+1))$, and a
  valid-node flag (`1.0` for $k < n$, `0.0` for padding), followed by
  `[L_t / L_0, best_L_t / L_0, (200 - t) / 200]`.
- **Action (4,850 canonical pairs, masked per size):** Flattened discrete index
  over all canonical `(operator, first, second)` moves up to `max_size = 50`
  (`1,175` `2opt` + `2,450` `relocate` + `1,225` `swap`). The mask allows only
  structurally valid moves for the active size $n$ (`720` at $n=20$, `2,310` at
  $n=35$, `4,800` at $n=50$) and excludes already-failed moves on the exact same
  unchanged tour (cleared whenever a move applies, requiring zero extra move
  evaluations). Non-improving moves are never masked beforehand, because doing so
  would require scanning the full neighborhood.
- **Move acceptance and reward:** Only moves improving the tour by more than
  `1e-9` are applied (no-op otherwise), with reward $L_t - L_{t+1}$ and
  $\gamma = 1.0$. Validation testing showed that accepting non-improving moves
  degraded the single-move random baseline from `13.477%` (`13.878%` without
  repeat masking) to `17.837%`, because random moves immediately destroyed the
  nearest-neighbor tour.
- **Policy network (`PairwisePositionPolicy`):** Inspired by the position-choice
  TSP framing in da Costa et al. (*Learning 2-opt Heuristics*), `tsp_rl/position_policy.py`
  encodes tour-ordered node features into per-position embeddings and scores
  each `(op, i, j)` pair via operator-specific query/key bilinear projections
  plus pairwise Euclidean distance, rather than learning 4,850 independent MLP
  output weights.

---

## 3. Organization: week plan and roles

> **[TEAM TODO]** No team week plan or member role assignment was supplied for
> this repository. Fill in the actual week-by-week plan and member responsibilities
> below before submission.

| Week | Planned milestone | Owner(s) | Status |
| :--- | :--- | :--- | :--- |
| `[TEAM TODO]` | Protocol & shared environment (`TSPEnv`, operators) | `[TEAM TODO]` | Done |
| `[TEAM TODO]` | Baselines (`2opt`, `random`, `vnd`) & OR-Tools cache | `[TEAM TODO]` | Done |
| `[TEAM TODO]` | Baseline DQN training & evaluation (`5` seeds) | `[TEAM TODO]` | Done |
| `[TEAM TODO]` | PPO extension (`5` seeds) | `[TEAM TODO]` | Done |
| `[TEAM TODO]` | Advanced position-choice extension (`MaskablePPO`, `5` seeds) | `[TEAM TODO]` | Done |
| `[TEAM TODO]` | Unified asset regeneration & final report | `[TEAM TODO]` | Done |

---

## 4. Technical choices

- **Instances & starting tours:** Coordinates drawn uniformly in $[0, 1]^2$.
  Training draws $n \sim \mathcal{U}\{20,\dots,50\}$ per episode. Validation uses
  10 fixed instances at each of `{20, 35, 50}` (`validation_seed = 41001`);
  held-out testing uses 100 fixed instances per size (`test_seed = 82001`). Every
  episode starts from city `0` using nearest neighbor (ties to lowest city index).
- **Baselines:**
  - `2opt`: always selects best-improvement `2opt`.
  - `random`: uniform random over `{2opt, relocate, swap}`, evaluated across all
    5 seeds (`101..505`) in `results/test_random_5seeds.csv` so H2 averages
    rollout variance symmetrically with the 5-seed RL agents.
  - `vnd`: deterministic variable-neighborhood descent (`2opt` until failure,
    then `relocate`, then `swap`, resetting to `2opt` upon any improvement).
  - `position_random`: uniform random over `PositionTSPEnv.action_masks()`,
    evaluated across 5 seeds (`101..505`).
- **OR-Tools reference:** Routing solver with `PATH_CHEAPEST_ARC` and
  `GUIDED_LOCAL_SEARCH`, integer distances `rint(d * 1e6)`, and fixed
  `solution_limit = 1000` (no wall-clock limit, ensuring hardware determinism),
  cached by exact coordinate hash in `results/references.csv`.
- **Agents & hyperparameters (`configs/experiment.toml`):** All three RL agents
  train on CPU (`torch.set_num_threads(1)`) for `100,000` steps across the same
  5 seeds (`101..505`) with `gamma = 1.0`, selecting the checkpoint with lowest
  mean validation gap (test instances never influence training or tuning):
  - **DQN:** SB3 `MlpPolicy` defaults with `gamma = 1.0`, validating every
    `10,000` steps (`buffer_size=1e6`, `lr=1e-4`, `batch_size=32`,
    `target_update_interval=10000`, `exploration_fraction=0.1`,
    `exploration_final_eps=0.05`).
  - **PPO:** SB3 `MlpPolicy` defaults with `gamma = 1.0`, episode-aligned
    `n_steps = 2000`, `batch_size = 100`, and `ent_coef = 0.01`, validating
    strictly post-`train()` every `10,000` steps. On the `seed=101` validation
    pilot, default `ent_coef = 0.0` collapsed prematurely to constant `2opt`
    (`2.872%` gap); increasing `ent_coef` to `0.01` avoided collapse (`2.326%`).
  - **Position-PPO:** `sb3-contrib` `MaskablePPO` with `PairwisePositionPolicy`
    (`node_dim=32, pair_dim=16`), `gamma = 1.0`, `n_steps = 2000`,
    `batch_size = 100`, `ent_coef = 0.01`, `max_size = 50`, validating post-update
    every `20,000` steps. On a 50k-step `seed=101` validation pilot, flat
    `MlpPolicy` scored `17.803%` (`137.0s`), failing to beat `PositionRandom`
    (`13.477%`), whereas `PairwisePositionPolicy` reached `5.407%` (`218.9s`)
    and `4.342%` at `80,000` steps of the `100k` pilot.

---

## 5. Experiments and results

All held-out tables and plots are generated deterministically from the saved
test CSVs by `scripts/make_report_assets.py` into `results/report_assets/`.

### 5.1 Main metric: final gap to OR-Tools

#### Operator-selection suite (full neighborhood scan per iteration)

| Cities | Method | Mean gap (%) | 95% CI (%) |
| ---: | :--- | ---: | :--- |
| 20 | `2opt` | 1.218 | [0.798, 1.692] |
| 20 | `random` (5 seeds) | 0.951 | [0.642, 1.311] |
| 20 | `vnd` | 0.634 | [0.334, 0.982] |
| 20 | `dqn` (5 seeds) | 0.683 | [0.378, 1.035] |
| 20 | `ppo` (5 seeds) | 1.074 | [0.728, 1.467] |
| 35 | `2opt` | 2.598 | [1.983, 3.257] |
| 35 | `random` (5 seeds) | 2.498 | [2.004, 3.023] |
| 35 | `vnd` | 1.817 | [1.340, 2.362] |
| 35 | `dqn` (5 seeds) | 1.898 | [1.414, 2.432] |
| 35 | `ppo` (5 seeds) | 2.834 | [2.347, 3.345] |
| 50 | `2opt` | 3.344 | [2.828, 3.868] |
| 50 | `random` (5 seeds) | 2.940 | [2.521, 3.345] |
| 50 | `vnd` | 2.666 | [2.219, 3.110] |
| 50 | `dqn` (5 seeds) | 2.702 | [2.265, 3.152] |
| 50 | `ppo` (5 seeds) | 3.112 | [2.694, 3.546] |

#### Paired bootstrap hypothesis tests (operator selection)

Negative mean differences favor the left-hand method. Worse/better counts are
out of 100 instances (ties make up the remainder).

| Cities | Comparison | Mean diff (pp) | Paired 95% CI | Supported | Worse / Better |
| ---: | :--- | ---: | :--- | :--- | ---: |
| 20 | **H1:** `dqn - 2opt` | -0.534 | [-0.892, -0.247] | **Yes** | 2 / 31 |
| 20 | **H2:** `dqn - random` | -0.268 | [-0.524, -0.037] | **Yes** | 29 / 37 |
| 20 | **H1-PPO:** `ppo - 2opt` | -0.143 | [-0.424, +0.140] | No | 16 / 41 |
| 20 | **H2-PPO:** `ppo - random` | +0.123 | [-0.050, +0.308] | No | 44 / 25 |
| 20 | `dqn - vnd` | +0.049 | [+0.003, +0.118] | — | 7 / 2 |
| 20 | `ppo - dqn` | +0.391 | [+0.127, +0.707] | — | 40 / 17 |
| 35 | **H1:** `dqn - 2opt` | -0.700 | [-0.990, -0.444] | **Yes** | 10 / 42 |
| 35 | **H2:** `dqn - random` | -0.600 | [-1.000, -0.233] | **Yes** | 31 / 52 |
| 35 | **H1-PPO:** `ppo - 2opt` | +0.235 | [-0.259, +0.726] | No | 43 / 39 |
| 35 | **H2-PPO:** `ppo - random` | +0.336 | [+0.033, +0.645] | No | 57 / 32 |
| 35 | `dqn - vnd` | +0.081 | [+0.037, +0.132] | — | 25 / 2 |
| 35 | `ppo - dqn` | +0.936 | [+0.546, +1.351] | — | 59 / 24 |
| 50 | **H1:** `dqn - 2opt` | -0.642 | [-0.874, -0.434] | **Yes** | 6 / 57 |
| 50 | **H2:** `dqn - random` | -0.238 | [-0.579, +0.102] | No | 41 / 50 |
| 50 | **H1-PPO:** `ppo - 2opt` | -0.232 | [-0.614, +0.138] | No | 41 / 54 |
| 50 | **H2-PPO:** `ppo - random` | +0.172 | [-0.156, +0.484] | No | 59 / 40 |
| 50 | `dqn - vnd` | +0.037 | [-0.012, +0.089] | — | 18 / 3 |
| 50 | `ppo - dqn` | +0.410 | [+0.089, +0.740] | — | 62 / 32 |

#### Separate position-selection suite (1 candidate move per iteration)

| Cities | Method | Mean gap (%) | 95% CI (%) | Paired diff (`H_pos`) | Paired 95% CI | Supported | Worse / Better |
| ---: | :--- | ---: | :--- | ---: | :--- | :--- | ---: |
| 20 | `position_random` | 7.985 | [7.042, 8.958] | — | — | — | — |
| 20 | `position_ppo` | 1.694 | [1.352, 2.050] | **-6.291** | [-7.225, -5.387] | **Yes** | 5 / 95 |
| 35 | `position_random` | 18.297 | [16.746, 19.827] | — | — | — | — |
| 35 | `position_ppo` | 4.614 | [4.107, 5.150] | **-13.683** | [-15.186, -12.297] | **Yes** | 1 / 98 |
| 50 | `position_random` | 20.342 | [19.204, 21.493] | — | — | — | — |
| 50 | `position_ppo` | 6.998 | [6.418, 7.590] | **-13.345** | [-14.353, -12.325] | **Yes** | 0 / 100 |

### 5.2 Per-seed agent results & training cost

Pre-existing DQN summary files measured combined training + validation duration
(`72.7s` mean). PPO (`66.7s` mean training, `19.8s` mean validation) and
Position-PPO (`414.4s` mean training, `21.4s` mean validation) separate pure
training from validation time.

| Agent | Seed | Selected step | 20-city gap (%) | 35-city gap (%) | 50-city gap (%) | Train sec | Val sec |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dqn` | 101 | 90,000 | 0.698 | 1.897 | 2.757 | 62.8 (total) | — |
| `dqn` | 202 | 20,000 | 0.686 | 1.873 | 2.666 | 76.4 (total) | — |
| `dqn` | 303 | 50,000 | 0.678 | 1.843 | 2.693 | 72.3 (total) | — |
| `dqn` | 404 | 30,000 | 0.634 | 1.916 | 2.698 | 76.2 (total) | — |
| `dqn` | 505 | 50,000 | 0.721 | 1.960 | 2.699 | 75.8 (total) | — |
| `ppo` | 101 | 30,000 | 1.171 | 3.211 | 3.200 | 91.5 | 24.4 |
| `ppo` | 202 | 100,000 | 0.634 | 1.886 | 2.669 | 64.0 | 18.4 |
| `ppo` | 303 | 20,000 | 1.178 | 3.274 | 3.139 | 61.6 | 16.7 |
| `ppo` | 404 | 80,000 | 1.171 | 3.199 | 3.210 | 59.5 | 20.1 |
| `ppo` | 505 | 40,000 | 1.218 | 2.598 | 3.344 | 56.8 | 19.4 |
| `position_ppo` | 101 | 80,000 | 1.938 | 5.377 | 7.698 | 500.6 | 22.0 |
| `position_ppo` | 202 | 80,000 | 2.048 | 4.408 | 7.421 | 404.1 | 21.3 |
| `position_ppo` | 303 | 100,000 | 1.756 | 4.559 | 6.224 | 384.2 | 20.9 |
| `position_ppo` | 404 | 60,000 | 1.512 | 4.718 | 6.983 | 383.8 | 20.9 |
| `position_ppo` | 505 | 80,000 | 1.217 | 4.007 | 6.662 | 399.2 | 22.2 |

### 5.3 Secondary metrics: inference time, evaluated moves & convergence

| Cities | Method | Median episode (ms) | Mean evaluated moves |
| ---: | :--- | ---: | ---: |
| 20 | `2opt` | 13.9 | 34,000 |
| 20 | `random` | 29.2 | 47,942 |
| 20 | `vnd` | 27.2 | 38,114 |
| 20 | `dqn` | 35.4 | 50,526 |
| 20 | `ppo` | 48.1 | 49,447 |
| 20 | `position_random` | 14.0 | 200 |
| 20 | `position_ppo` | 141.7 | 200 |
| 35 | `2opt` | 16.5 | 112,000 |
| 35 | `random` | 39.7 | 154,232 |
| 35 | `vnd` | 40.5 | 119,603 |
| 35 | `dqn` | 42.6 | 167,332 |
| 35 | `ppo` | 54.5 | 159,167 |
| 35 | `position_random` | 12.3 | 200 |
| 35 | `position_ppo` | 139.7 | 200 |
| 50 | `2opt` | 18.3 | 235,000 |
| 50 | `random` | 58.2 | 319,884 |
| 50 | `vnd` | 53.6 | 246,736 |
| 50 | `dqn` | 52.2 | 348,272 |
| 50 | `ppo` | 62.6 | 331,706 |
| 50 | `position_random` | 12.8 | 200 |
| 50 | `position_ppo` | 133.8 | 200 |

![Mean gap over all 200 iterations (operator selection)](../results/report_assets/gap_by_iteration.png)

![Mean gap during the first 50 iterations (operator selection)](../results/report_assets/gap_by_iteration_early.png)

![Per-instance final gap distributions (operator selection)](../results/report_assets/gap_distribution.png)

![RL operator choice proportions across episodes](../results/report_assets/operator_choices.png)

![Mean gap over 200 single-move iterations (position selection)](../results/report_assets/position_gap_by_iteration.png)

![Final gap vs. mean evaluated candidate moves](../results/report_assets/gap_vs_evaluations.png)

---

## 6. Analysis: hypotheses, failure cases, and limits

1. **DQN passes H1 at all sizes and H2 at 20 and 35 cities, but trails VND.**
   DQN reliably beats `2opt` at 20, 35, and 50 cities (`-0.534`, `-0.700`,
   `-0.642` pp). Using the 5-seed `random` control (which raised 35-city random
   gap from `2.152%` in the legacy single-seed rollout to `2.498%`), **H2-DQN**
   is supported at 20 (`-0.268`, CI below zero) and 35 cities (`-0.600`, CI
   below zero), and negative but inconclusive at 50 cities (`-0.238`, CI
   `[-0.579, +0.102]`). DQN achieves this by learning a near-VND schedule
   (`2opt` early, then `relocate` and `swap`), yet simple deterministic `vnd`
   beats DQN descriptively at every size (`+0.049`, `+0.081`, `+0.037` pp) while
   evaluating fewer moves (`246,736` vs. `348,272` at $n=50$).
2. **PPO fails H1-PPO and H2-PPO due to seed instability and premature operator lock-in.**
   While PPO `seed=202` learned a strong VND-like policy (`0.634%`, `1.886%`,
   `2.669%`), seeds `101, 303, 404` locked onto `relocate` early and only
   switched to `2opt` near the end of the 200-step horizon (visible as the
   step-down plateaus around iterations `85–105` and `150–170` in the convergence
   plot), and `seed=505` collapsed to `2opt`-like behavior (`1.218%`, `2.598%`,
   `3.344%`). Consequently, seed-averaged PPO (`1.074%`, `2.834%`, `3.112%`)
   underperforms DQN (`ppo - dqn = +0.391, +0.936, +0.410` pp) and `random` at
   35 and 50 cities. Off-policy replay in DQN appears far better suited to
   retaining rare post-plateau switching transitions than on-policy PPO at
   100,000 steps.
3. **The 200-iteration budget does not bind on neighborhood-scan baselines.**
   Across every test episode in `baseline_optimum_summary.csv`, `2opt` hits its
   local optimum by step `13–19`, `vnd` by `17–25`, and 5-seed `random` by
   `33–52`. Because `TSPEnv` rejects non-improving moves, steps `50..200` are
   largely no-ops for converged policies; early-iteration curves (`1..50`) are
   what distinguish convergence speed.
4. **Position-PPO wins H-pos dramatically with 1,000× fewer move evaluations.**
   Choosing both the operator and tour positions (`position_ppo`) beats
   `position_random` across all sizes (`-6.291`, `-13.683`, `-13.345` pp,
   winning on `95/100`, `98/100`, and `100/100` instances at 20, 35, and 50
   cities). Crucially, it reaches `1.694%` at $n=20$ (seed `505` hits `1.217%`,
   matching `2opt`'s `1.218%`) while evaluating **200 candidates** total instead
   of `34,000` (`2opt`) or `50,526` (`dqn`). Its trade-off is neural-network
   inference overhead (`133.8–141.7 ms` vs. `13.9–18.3 ms` for `2opt`) and
   training time (`414.4s` mean per seed).
5. **Limits:** Results apply to uniform random Euclidean instances of 20–50
   cities starting from nearest neighbor, using heuristic OR-Tools references
   rather than exact ILP optima, and 100k training steps on CPU.

---

## 7. Conclusion and next steps

Under an identical 200-iteration neighborhood-scan budget, **DQN** outperforms
classical `2opt` at 20, 35, and 50 cities and outperforms 5-seed `random` at 20
and 35 cities, though deterministic `vnd` remains slightly ahead at lower
inference and candidate cost. **PPO** exhibits high inter-seed variance under the
same 100k-step budget and loses to DQN and `vnd`. In the separate single-move
extension, **Position-PPO** (`PairwisePositionPolicy`) beats single-move
random search by `6.3–13.7` percentage points across all three sizes, closing
nearly the entire gap to `2opt` at 20 cities using only 200 candidate move
evaluations.

With more time, three directions stand out:
1. Adding perturbation/escape operators (e.g., double-bridge kick) when local
   neighborhoods saturate around iteration `20–40`, making the 200-iteration
   horizon binding.
2. Testing longer PPO training or behavior-cloning/replay mixing to prevent
   single-operator lock-in, and evaluating `TSPEnv` with an explicit "already
   failed on current tour" indicator per operator.
3. Scaling `Position-PPO` training steps beyond `100k` or adding graph-attention
   message passing across tour nodes to close the remaining gap at 35 and 50
   cities.
