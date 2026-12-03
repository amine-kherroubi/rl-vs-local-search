**Topic 11 — Combining Reinforcement Learning with Local Search**

**Research question:** Can an agent that selects improvement operators for a tour outperform a conventional local search algorithm when both are given the same number of iterations?

**Background:** Classical heuristics improve a tour step by step using simple operators: reversing a segment (2-opt), moving a city to another position (relocate), or swapping two cities (swap). Rather than constructing a solution from scratch, the agent selects which operator to apply at each step.

**Proposed formulation:**
- **State:** Current tour length, improvements achieved by each operator over the previous iterations, and the number of iterations remaining.
- **Action:** The operator to apply (2-opt, relocate, or swap), with each operator applied at its best available position.
- **Reward:** The reduction in tour length obtained.

**Suggested environment:** A TSP with 20 to 50 cities, implemented using Gymnasium, with the operators implemented in NumPy. Each episode starts with a tour constructed using the nearest-neighbor heuristic and lasts for 200 iterations.

**Potential extensions:**
- A DQN agent that selects among the three operators (baseline version).
- A PPO agent instead of DQN.
- **(Advanced):** Allow the agent to also select the position at which to apply the chosen operator.

**Suggested experiments:** Compare the agent against a conventional local search algorithm and a random operator-selection strategy, allowing each method 200 iterations. Measure and report the agent's training time separately.

**Primary metric:** Percentage gap from the OR-Tools solution after 200 iterations.

**Secondary metrics:** Tour-length progression across iterations and computational time during inference.

**References:** Classical 2-opt local search, random operator selection, and Google OR-Tools.