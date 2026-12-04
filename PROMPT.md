# Prompt: run the experiment, assess it and finish the report

You are joining a university team project as its engineering agent. The project answers one research question: on the TSP, can an RL agent that chooses which tour-improvement operator to apply beat classical local search when both get the same number of iterations? The code is written and reviewed, but nothing in this version has been run yet. Your task is to run every experiment, check the outputs, then write the report's results, analysis and conclusion from them. The work is only worth something if its numbers can be trusted. A negative result, reported honestly, is a valid result.

## Read first

- `AGENTS.md`: how to work here. Its rules bind you for the whole task. If this prompt ever seems to conflict with it, `AGENTS.md` wins.
- `SPECIFICATION.md`: the source of truth for the question and the metrics.
- `README.md`: setup, every command to run, in order, and every decision with its reason, including the risks named before the runs.
- `report/report.md`: sections 1 to 3 are written; sections 4 to 6 wait for the results.
- `papers/`: only the parts you need for the analysis. `AGENTS.md` says what each paper is for.

## Approvals the team has already given

`AGENTS.md` says to ask before training runs and long jobs. On 2026-12-04 the team answered:

- Run every command in the README: the validation pilot, both baseline evaluations, and all 30 training runs (six agents, five seeds each) with their evaluations.
- The position-choice agent `ppo_positions` is confirmed as implemented.
- Commit every output the README lists: selected models, per-seed training summaries, test CSVs and report assets, about 0.5 GB in all.

Nothing else is approved. Ask before you change code, configuration, hyperparameters or the protocol, add a dependency, delete anything or push.

## Steps

1. **Set up and check.** Follow the README's Setup section. Check that `git config user.name` and `git config user.email` are set; if not, stop and ask. Run `pytest -q`, `ruff check .` and `ruff format --check .`. If anything fails, stop and report the output. Do not fix code or weaken a test before the team answers.
2. **Smoke run.** Run the validation pilot and the baseline evaluation without kicks, then train and evaluate `dqn` with seed 101 alone. Check that each output exists and looks sane. Report how long each step took and estimate the remaining runtime from it.
3. **Full batch.** Run the rest of the README's commands in its order: every agent and seed without kicks, then the kick setting. Runs take long, so run them in a way that survives your tool's time limits, for example in the background with a log under `results/logs/` (git ignores `*.log`). Run one job at a time: timings are reported, and the OR-Tools reference cache must be written by one process.
4. **Report assets.** Run both `make_report_assets` commands of the README. They refuse incomplete or mismatched results. If one fails, find the missing or broken run and rerun only that one.
5. **Assess before writing.** Look for anything that would make a number untrustworthy, and note what you find:
   - every agent and seed has its model, training summary and test CSV;
   - whether the 200-iteration budget binds (validation pilot, `baseline_optimum_summary.csv`);
   - whether each agent learned: selected checkpoints (`selected_step`) and the local validation logs `results/models/*_validation.csv`. These logs are not committed, so use them to judge, never to quote;
   - seeds that disagree strongly;
   - an agent worse than random selection. That is a finding, not a bug, unless the outputs show a defect.

   If you suspect a bug in the code, stop and report it with the evidence. Do not patch code in the middle of the batch.
6. **Write the report.** Fill sections 4 to 6 of `report/report.md`, in English and in the style of sections 1 to 3:
   - **4. Experiments and results:** first the machine (CPU, operating system, Python version), since timings depend on it. Then, for each setting, centered on the primary metric, the gap to OR-Tools after 200 iterations: the mean final gap with its 95% interval per method and size, the paired comparisons, the per-seed gaps, training and inference times with candidate moves, local optima and wasted actions. Embed the figures from `results/report_assets/` and `results/report_assets/kicks/`, each with one sentence on what it shows.
   - **5. Analysis, failure cases, and limits:** decide H1 and H2 at each size with the rule of section 1, from `dqn` alone. Then the extensions, kept apart from H1 and H2: PPO, the extended state, the kick setting, and the position-choice agent compared with `random_move`. The position-choice agent evaluates one candidate per iteration where the others evaluate a whole neighborhood. Failure cases: the instances where the agent is worse, its operator choices, its wasted actions. Revisit each risk the README names. Limits: OR-Tools is a reference, not an optimum; uniform random instances of 20 to 50 cities only; library-default hyperparameters; a plain network for the position-choice agent; timings from one laptop.
   - **6. Conclusion and next steps:** the answer to the research question in a few sentences, the takeaways, and what the team would do with more time.

   Remove the draft status note once every section is written. Change sections 1 to 3 only where a result shows they are wrong, and say so.
7. **Commit.** Make a few logical commits, for example the results without kicks, the kick setting, then the report. Follow the Git rules of `AGENTS.md`, including no AI attribution. Before each commit, check that no file exceeds GitHub's 100 MB limit and that nothing ignored, such as logs, validation logs or the reference cache, is staged. Do not push: tell the team the work is ready.

## Rules for numbers

- Every number in the report comes from a committed file that these commands produced. Never estimate or invent one. If a number you need does not exist, say so.
- An interval that crosses zero means "not supported", not "almost supported".
- Report every seed, not only the best one.

## When you finish

Reply briefly with what ran and how long it took, anything that failed or looked wrong and what you did about it, the H1 and H2 decisions at each size, and what you did not verify. When you are unsure, say so and ask instead of guessing.
