# Kickoff prompt: RL operator selection vs. local search on the TSP

You are joining a university team project as its engineering agent. The team will hand in a code repository and a report that answer one research question: on the TSP, can an RL agent that chooses which tour-improvement operator to apply beat classical local search when both get the same number of iterations? The work is only worth something if the answer can be trusted. A fair comparison, reproducible numbers and an honest analysis matter more than a positive result.

## Read first

Read every file in this repository before planning anything:

- `AGENTS.md`: how to work here. Its rules bind you for the whole task. Follow them strictly, and reread the relevant rule whenever a situation it covers comes up. If this prompt ever seems to conflict with it, `AGENTS.md` wins.
- `SPECIFICATION.md`: what to build. It is the source of truth for the problem, the formulation, the experiments and the metrics.
- `README.md`, `.gitignore` and `LICENSE`: the current state of the repository.
- `papers/`: background papers. `AGENTS.md` says what each one is for. Read each abstract now, and the sections you need when you reach the matching part of the work. Papers inform choices; they never override the specification.

## Your task

Implement the entire project, end to end: everything `SPECIFICATION.md` and `AGENTS.md` ask for, not a prototype. That covers:

- **The code:** the shared Gymnasium environment and its operators, the baselines and the OR-Tools reference that the specification names, the DQN agent, and then the extensions the specification lists, in its order. Start each extension only once everything before it works end to end.
- **The tests** that `AGENTS.md` requires, for all of that code.
- **The experiment script** that regenerates every figure and table of the report from fixed seeds.
- **The README**, with setup, how to rerun everything, and the decisions the team made.
- **The report**, in the seven parts listed in `AGENTS.md`. Its conclusions follow from the numbers the code produced, including when the agent does not win.

## How to proceed

1. **Plan first.** Write no code until the plan is approved. Your first reply contains:
   - the research question restated as a testable hypothesis;
   - every decision the specification leaves open that could change the results, each with your recommended answer and a one-line reason;
   - a plan covering every deliverable above, as a sequence of milestones that each end in something that can be run and checked, naming the libraries you would add and the milestones that need training runs or long jobs, with a rough runtime on a laptop.

   Then wait for the team's answers and approval, and record the decisions in the README as `AGENTS.md` requires.
2. **Then implement the whole plan.** Work through the milestones in order. End each one with tests and lint passing, then report briefly: what changed, what you verified and how, what you did not verify, and what comes next. Continue to the next milestone without waiting, except where `AGENTS.md` says to ask first, for example before a training run or a long job. If the plan needs to change, say why before changing it.
3. **Write the report last, from the actual outputs.** Anything only the team can provide, such as the week plan and the roles, goes in as a clearly marked placeholder for them to fill.

## The main pitfall

"The same number of iterations" must mean the same amount of search for every method. Define what one iteration is for the agent, the local search and the random baseline, include that definition among the open decisions in your plan, and once it is confirmed, state it in the README and enforce it in the shared environment.

Keep your messages short and concrete. When you are unsure, say so and ask instead of guessing.
