# DECOMPOSITION — the task in named parts, before any code

## 1. The subproblems

The task of finding, evaluating, stress-testing, and recommending an inventory ordering policy is decomposed into six sequential, non-overlapping subproblems:

1. **`shop_environment_and_scoring` (Environment & Evaluation Oracle):** Defines the synthetic inventory Markov Decision Process (`ShopParams`, `InventoryEnv`, `transition_model`) and the single exact evaluation rule (`score_policy`, computing exact infinite-horizon discounted return from `start_stock = 5` with $\gamma = 0.95$).
2. **`order_up_to_sweep` (Simulation-Based Heuristic Search):** Evaluates every deterministic order-up-to level $S \in \{0, \dots, \text{capacity}\}$ using Monte Carlo episode rollouts (`n_episodes` per level) and selects the level with the highest sample mean return.
3. **`value_iteration_solver` (Model-Based Dynamic Programming):** Computes the exact optimal state-value function $V^*(s)$ and greedy optimal policy $\pi^*(s)$ from the full transition tensor $P(s' \mid s, a)$ and expected reward matrix $R(s, a)$ via iterative Bellman optimality backups until $\max_s |V_{k+1}(s) - V_k(s)| < \text{tol}$.
4. **`q_learning_solver` (Model-Free Tabular Control):** Learns an action-value table $Q(s, a)$ solely from simulated daily transitions $(s, a, r, s')$ over a fixed budget of `n_steps` days using $\varepsilon$-greedy exploration and decaying-step-size temporal-difference updates, then extracts the greedy policy.
5. **`controlled_benchmark_harness` (Multi-Seed & Perturbation Experimentation):** Executes all three policy routes under identical shop parameters, discount factor $\gamma$, scoring rule, and ten random seeds (`SEEDS = 0..9`), then repeats the comparison under a perturbed condition (`order_fixed_cost = K > 0`) and across constrained day budgets (`BUDGETS`).
6. **`comparative_decision_synthesis` (Evidence-Grounded Recommendation):** Synthesizes empirical regret, seed variance, sample/compute costs, and algorithmic assumptions into a written recommendation identifying which route a shop manager should adopt and under what conditions that choice reverses.

**Completeness and non-overlap check:** Every requirement in the task statement maps to exactly one subproblem: policy generation (subproblems 2–4), unified scoring and condition/budget perturbation (subproblems 1 and 5), and written justification (subproblem 6). No two subproblems share responsibilities: `shop_environment_and_scoring` never searches for policies, each solver (2–4) implements a distinct information regime (simulation-only, full MDP model, and sample-only), and `controlled_benchmark_harness` orchestrates experiments without altering solver internals. A smaller split (for instance, merging all three solvers into one "policy generator" block) was avoided because each route requires strictly different inputs and failure handling.

---

## 2. Inputs, outputs and data flow

### Subproblem specifications

| Subproblem | Inputs (name, type, shape) | Outputs (name, type, shape) | Failure / invalid-input handling |
| :--- | :--- | :--- | :--- |
| **`1. shop_environment_and_scoring`** | `params: ShopParams` (scalar ints/floats + `demand_probs: tuple[float, ...]`), `policy: TablePolicy` (`probs: ndarray`, shape `(11, 11)`), `gamma: float` | `env: InventoryEnv`, `P: ndarray` `(11, 11, 11)`, `R: ndarray` `(11, 11)`, `mask: ndarray[bool]` `(11, 11)`, `score: float` | `ShopParams.__post_init__` raises `ValueError` if `capacity < 1`, costs `< 0`, or `sum(demand_probs) != 1`. `exact_value` raises `ValueError` if `gamma >= 1.0`. `TablePolicy` rejects rows not summing to 1 or putting weight on illegal orders (`stock + order > capacity`). |
| **`2. order_up_to_sweep`** | `params: ShopParams`, `gamma: float`, `n_episodes: int`, `seed: int` | `result: StrategyResult` (`policy: TablePolicy` `(11, 11)`, `score: float`, `env_steps: int`, `backups: int = 0`, `detail: str`) | `mc_return` raises `ValueError` if `n_episodes < 2`. `order_up_to_policy` raises `ValueError` if `level` is outside `0..capacity`. |
| **`3. value_iteration_solver`** | `P: ndarray` `(11, 11, 11)`, `R: ndarray` `(11, 11)`, `mask: ndarray[bool]` `(11, 11)`, `gamma: float`, `tol: float = 1e-6`, `max_sweeps: int = 10000` | `result: StrategyResult` (`policy: TablePolicy` `(11, 11)`, `score: float`, `env_steps: int = 0`, `backups: int`, `detail: str`) | Raises `ValueError` if `gamma >= 1.0` or if `backup` returns wrong shape or `NaN`/`inf` on legal actions. Raises `RuntimeError` if `max_sweeps` is reached before `max_diff < tol`. |
| **`4. q_learning_solver`** | `env: InventoryEnv`, `mask: ndarray[bool]` `(11, 11)`, `gamma: float`, `n_steps: int`, `seed: int`, `alpha: float`, `alpha_half_life: float`, `epsilon: float` | `result: StrategyResult` (`policy: TablePolicy` `(11, 11)`, `score: float`, `env_steps: int`, `backups: int`, `detail: str`) | Raises `ValueError` if `gamma >= 1.0` or `alpha_half_life <= 0`. `epsilon_greedy` restricts random and argmax choices strictly to `mask[state] == True` so illegal orders are never emitted. |
| **`5. controlled_benchmark_harness`** | `params: ShopParams`, `fee_k: int > 0`, `gamma: float`, `seeds: tuple[int, ...]` (len 10), `q_steps: int`, `sweep_episodes: int`, `budgets: tuple[int, ...]` | `cmp_lecture: Comparison`, `cmp_fee: Comparison`, `budget_rows: list[dict]`, `results.json` | Raises `ValueError` if `len(seeds) < 2`. Final validation check flags `FIXED_COST <= 0`, failed self-checks (`check_bellman_backup`, `check_q_learning`), or missing budget rows. |
| **`6. comparative_decision_synthesis`** | `cmp_lecture: Comparison`, `cmp_fee: Comparison`, `budget_rows: list[dict]`, `results.json` | `JUSTIFICATION.md` (structured engineering recommendation + AI-use declaration) | Any missing experiment or unverified number is caught by cross-checking quoted metrics against `results.json`. |

### Data flow

1. `ShopParams` initializes **`shop_environment_and_scoring`**, producing `InventoryEnv`, `(P, R)`, `mask`, and the `score_policy` evaluator.
2. `(P, R, mask, gamma)` feed **`value_iteration_solver`** (1 deterministic run) $\rightarrow$ outputs `vi: StrategyResult` containing `optimum = vi.score`.
3. `(InventoryEnv, gamma, sweep_episodes, seeds)` feed **`order_up_to_sweep`** (10 seeded runs) $\rightarrow$ outputs `sweep: tuple[StrategyResult, ...]`, each scored by `score_policy`.
4. `(InventoryEnv, mask, gamma, q_steps, seeds)` feed **`q_learning_solver`** (10 seeded runs) $\rightarrow$ outputs `q: tuple[StrategyResult, ...]`, each scored by `score_policy`.
5. **`controlled_benchmark_harness`** aggregates `(vi, sweep, q)` into `cmp_lecture` (at `order_fixed_cost = 0`), perturbs `ShopParams(order_fixed_cost = K)` to produce `cmp_fee` and `budget_rows` across `BUDGETS`, and serializes all metrics to `results.json`.
6. **`comparative_decision_synthesis`** consumes `cmp_lecture`, `cmp_fee`, `budget_rows`, and `results.json` to produce `JUSTIFICATION.md`.

Each subproblem has a self-contained signature (`BackupFn`, `ChooseFn`, `UpdateFn`, `StrategyResult`) and can be implemented and unit-tested independently via `check_bellman_backup` and `check_q_learning` without running the full benchmark.

---

## 3. Constraints, assumptions and the reason for the split

### Constraints per subproblem
- **Information boundaries:** `value_iteration_solver` may read `(P, R)` but uses `0` environment days; `order_up_to_sweep` and `q_learning_solver` may interact only with `InventoryEnv.step()` and `mask` and are strictly forbidden from inspecting `(P, R)`.
- **Experimental invariance:** `controlled_benchmark_harness` must hold `ShopParams`, `gamma = 0.95`, the infinite-horizon `score_policy` oracle, and `SEEDS = (0, 1, ..., 9)` identical across all three routes within each experiment.
- **Legality and truncation:** All solvers must obey `stock + order <= capacity` (`mask[s, a] == True`). In `q_learning_solver`, reaching `horizon = 100` days is treated as *truncation* (resetting `env` while still bootstrapping $\gamma \max_{a'} Q(s', a')$), never as terminal zero future value.

### Key assumptions
- **Stationary Markovian demand with zero lead time:** Daily demand is i.i.d. from `demand_probs`, orders arrive immediately before daily sales, and unmet demand is lost rather than backlogged, making morning stock $s \in \{0, \dots, 10\}$ a sufficient Markov state (matters for Subproblems 1, 3, and 4).
- **Simulator fidelity:** Simulated days in Subproblems 2 and 4 follow the exact same distribution as `transition_model` in Subproblem 1 (matters for fair regret comparison in Subproblem 5).
- **Decaying step size stability:** `alpha / (1 + visits / 50)` satisfies Robbins–Monro convergence conditions for tabular Q-learning in a stationary MDP (matters for Subproblem 4).

### Alternative split considered and rejected
I considered and rejected a **two-stage split** consisting of (A) *All Policy Optimizers* (grouping sweep, value iteration, and Q-learning into one module) and (B) *Evaluation & Reporting*. I rejected it because the three routes operate under fundamentally incompatible data contracts and failure modes: value iteration is deterministic and requires an explicit transition tensor `(P, R)`, whereas sweep and Q-learning are stochastic, require seeded environment rollouts, and differ in whether they optimize over a restricted policy class (`order_up_to_policy`) or arbitrary tabular policies (`TablePolicy`). Keeping them separate isolates model-based planning from sample-based learning and prevents accidental leakage of `(P, R)` into sample-based routes.

### Most critical assumption
The single assumption whose failure would hurt the approach most is **stationarity of the demand distribution (`demand_probs`) with zero lead time**. If real customer demand shifted seasonally or orders arrived with a multi-day delay, morning shelf stock alone would no longer be a Markov state: value iteration's `(P, R)` model would become misspecified, and tabular Q-learning's decaying step size ($\alpha \to 0$) would freeze outdated Q-values and fail to adapt to the new demand regime.
