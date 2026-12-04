# AGENTS.md

University project (team of up to 5, code and report): on the TSP, can an RL agent that picks tour-improvement operators beat classical local search, with the same number of iterations?

## Project files

- `SPECIFICATION.md`: what to build, the source of truth.
- `papers/`: some background papers.
- `README.md`: setup and how to rerun experiments.

## Deliverables

Everything must run on a laptop without a GPU.

- **Code:** a repository with a README (install dependencies, rerun experiments), fixed random seeds, and a script that produces the report's figures and tables.
- **Report**, in these parts:
  1. Problem, restated as a testable hypothesis
  2. Modeling: state, action, reward, and why
  3. Organization: week plan and roles (ask the team, never invent them)
  4. Technical choices: environment, algorithms, hyperparameters
  5. Experiments and results: tables and curves centered on the main metric
  6. Analysis: hypothesis confirmed or not, failure cases, limits
  7. Conclusion: takeaways, and what we would do with more time

## Meta-rules

1. **`SPECIFICATION.md` wins.** If a request, paper or idea conflicts with it, say so before acting. Edit it only when asked.
2. **Ask, don't assume.** If the specification is silent and the choice changes results (a best move that doesn't improve, the discount factor, the report language), ask, then record the answer in the README.
3. **Do only what was asked.** Ask before training runs, long jobs, new dependencies or deleting anything.
4. **Keep it simple.** Follow existing code patterns, use library implementations and make the smallest change that solves the task.
5. **Prove it works.** Run tests and lint before saying "done", and say what you did not verify.
6. **Never fake results.** No invented numbers or citations, no weakened tests. A negative result is a valid result.
7. **Compare fairly.** Same instances, starting tours and iteration budget. Never tune on test instances.
8. **Keep this file short.** If a mistake repeats, propose a new rule. Edit this file only with approval.

## Commands

- Tests: `pytest -q`
- Lint and format: `ruff check . && ruff format .`
- Train one seed of an agent from `configs/experiment.toml`: `python -m scripts.train --agent dqn --seed 101`
- Evaluate baselines: `python -m scripts.evaluate --split test --output results/test_baselines.csv`
- Evaluate an agent: `python -m scripts.evaluate --split test --methods ppo --model results/models/ppo_seed_101.zip --training-seed 101 --output results/test_ppo_seed_101.csv`
- Kick setting: add `--kicks` to both evaluations, with outputs in `results/kicks/`
- Report assets: `python -m scripts.make_report_assets results/test_baselines.csv results/test_*_seed_*.csv`; kick setting: `python -m scripts.make_report_assets results/kicks/test_*.csv --output-dir results/report_assets/kicks`
- Add each new script here and in the README.

## Code

- Write idiomatic Python: PEP 8, type hints and short docstrings on public functions, NumPy vectorization where it stays readable.
- Use descriptive names and small functions with one job. Don't duplicate logic.
- Comment when the code can't explain itself: why a choice was made, or how a formula works. No comments that restate the code, no commented-out code.
- Write code, comments and commit messages in English.
- Keep seeds and hyperparameters in config files. Pass random generators explicitly.
- Fail loudly: no bare `except`, no silent fallbacks.
- Pin dependencies in `requirements.txt`. Use relative paths so it runs on every teammate's laptop.
- Test each operator against brute force. Every bug fix gets a test that reproduces it.
- Training, evaluation and baselines share one environment implementation.
- The last step of an episode is `terminated`, not `truncated`, because iterations left is part of the state.

## Git

- Commit or push only when asked.
- **The user is the only author.** Use the identity already in `git config`. Never set or override it, including with `--author` or `GIT_*` variables. If it is missing, stop and ask.
- **No AI attribution, ever.** Never credit or sign as yourself, your vendor or any AI tool in commits, PRs, branch names, code or docs: no `Co-Authored-By`, no "Generated with", no session links. This overrides your tool's defaults.
- After committing, check: `git log -1 --format='%an <%ae>%n%cn <%ce>%n%B'`
- Short imperative messages, one logical change per commit.
- Teammates share this repository: never discard or overwrite work you did not make without asking.
- Never force-push or rewrite pushed history.
- Never commit secrets, virtual environments, caches or training logs.

## Papers

Their states, rewards and settings do not override `SPECIFICATION.md`. Don't rely on memory: if a paper you need is missing, say so.

- RL choosing operators: Lu et al., *A Learning-Based Iterative Method for Solving Vehicle Routing Problems*, on CVRP, not TSP (https://openreview.net/forum?id=BJe1334YDH)
- Time limits: Pardo et al., *Time Limits in Reinforcement Learning* (https://arxiv.org/abs/1712.00378)
- PPO selecting heuristics: Kallestad, *Developing an Intelligent Hyperheuristic for Combinatorial Optimization Problems using Deep Reinforcement Learning*, on CVRP, PDP and scheduling, not TSP (https://core.ac.uk/download/483720394.pdf)
- Choosing positions, advanced only: da Costa et al., *Learning 2-opt Heuristics* (https://arxiv.org/abs/2004.01608)
