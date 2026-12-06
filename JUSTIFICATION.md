# JUSTIFICATION — which route, and why

## 1. What was held identical

### Student-written components vs. supplied harness
In `lab07_three_routes.ipynb`, the shop dynamics (`ShopParams`, `InventoryEnv`, `day_outcome`, `transition_model`), policy wrappers (`TablePolicy`, `order_up_to_policy`, `greedy_policy`), exact infinite-horizon evaluator (`score_policy`), and outer drivers (`run_value_iteration`, `run_q_learning`, `run_order_up_to_sweep`, `compare_strategies`) were supplied unchanged. I implemented the three core algorithmic decision and update routines:
1. **`bellman_backup(p_next, reward, mask, v, gamma)`** in Part 2a: computes the one-step Bellman optimality lookahead $Q(s, a) = R(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V(s')$ over all legal stock-order pairs (`stock + order <= 10`) and masks illegal orders with $-\infty$.
2. **`epsilon_greedy(q, state, epsilon, mask, rng)`** in Part 2b: selects a uniformly random legal order from `np.flatnonzero(mask[state])` with probability $\varepsilon$, and otherwise selects the legal action maximizing $Q(\text{state}, a)$.
3. **`q_update(q, state, action, reward, next_state, alpha, gamma, mask)`** in Part 2b: performs the in-place temporal-difference update $Q(s, a) \leftarrow Q(s, a) + \alpha \big[r + \gamma \max_{a' \in \mathcal{A}(s')} Q(s', a') - Q(s, a)\big]$, bootstrapping from the next morning's stock even on the 100th day of an episode because the calendar cutoff is a *truncation* rather than a terminal state.
4. **Delivery fee selection (`FIXED_COST = 200`)** in Part 4b.

**Self-check verification:** Both `check_bellman_backup` and `check_q_learning` passed all assertions (verified again in Part 5, which reported *"nothing missing in the notebook itself"*). `check_bellman_backup` tests shape consistency `(11, 11)`, zero-value lookahead ($Q = R$ when $V = 0$), probability normalization ($Q = R + \gamma c$ when $V = c$), and exact agreement with `day_outcome` expectations on five `(stock, order)` pairs for a non-uniform $V$. It does *not* test multi-sweep convergence or tie-breaking. `check_q_learning` tests deterministic greedy choice ($\varepsilon = 0$), legal support and uniform spread under pure exploration ($\varepsilon = 1$), empirical greedy frequency ($0.8 \le \text{share} \le 0.93$ at $\varepsilon = 0.2$), and single-entry in-place update arithmetic. It does *not* test long-horizon convergence or step-size decay schedules.

### Controlled constants and intentional differences across routes
All three routes were evaluated on the exact same synthetic shop (`capacity = 10`, `price = 500`, `unit_cost = 300`, `holding_cost = 40`, `shortage_cost = 100`, `demand_probs = (0.10, 0.20, 0.25, 0.20, 0.12, 0.08, 0.05)` with mean demand $2.48$ units/day, `start_stock = 5`, `horizon = 100`), the same discount factor $\gamma = 0.95$, the same ten seeds `SEEDS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)` for stochastic routes, and the exact same noise-free scoring rule `score_policy` (`exact_value(..., horizon=None)[5]`). These invariants are enforced in Parts 1, 3, and 4 via `compare_strategies`.

What differed intentionally between routes is their **information access and sample/compute budget**:
- **Value iteration** read the exact model `(P, R)` directly (`env_steps = 0`) and ran 1 deterministic pass (`386` sweeps on the `K = 0` shop, `25,476` expected backups; `24,882` backups on the `K = 200` shop).
- **Order-up-to sweep** had no access to `(P, R)` and evaluated all 11 order-up-to levels over `sweep_episodes = 30` simulated 100-day episodes per level (`33,000` environment days, `0` backups) across each of the 10 seeds.
- **Q-learning** had no access to `(P, R)` and learned from `q_steps = 100,000` simulated days (`100,000` sample backups) per seed with decaying step size $\alpha_n = 0.5 / (1 + n / 50)$ and $\varepsilon = 0.2$.

---

## 2. Why each route behaves as it does

### 1. Order-up-to sweep (Monte Carlo policy search over a parametric class)
- **Underlying principle:** Law of Large Numbers (sample-mean Monte Carlo evaluation) restricted to the one-parameter class of base-stock policies $\pi_S(s) = \max(S - s, 0)$.
- **Expected vs. observed behavior:** When `order_fixed_cost = 0`, inventory theory establishes that a base-stock (order-up-to $S$) policy is globally optimal because ordering costs are purely linear. Our run confirmed this: on the lecture shop (`K = 0`), the sweep achieved a mean score of **8,460.22 tenge** (`score_sd = 0.0`, `regret_mean = 0.0` across all 10 seeds), matching value iteration to full precision. However, when a fixed delivery fee `K = 200` is introduced, ordering 1 unit every day incurs a 200-tenge fee that wipes out the 200-tenge unit margin (`500 - 300`). The true optimum shifts to a two-parameter $(s, S)$ reorder-point policy (batching orders only when stock drops to or below $s$), which lies *outside* the order-up-to $S$ hypothesis class. Consequently, at `K = 200`, the best order-up-to policy stalled at **5,082.21 tenge** (`score_sd = 0.0`), suffering a structural **mean regret of 983.27 tenge** regardless of sample size (`regret_mean = 983.27` even at `90` episodes / `99,000` days in Part 4c).
- **Where it stops applying:** Whenever fixed ordering costs, batch minimums, or non-convex costs make base-stock rules suboptimal (structural approximation bias), or when running $11 \times \text{episodes} \times 100$ real days is too costly or risky because suboptimal levels $S$ must be executed on the live shop.

### 2. Value iteration (Model-based dynamic programming via contraction mapping)
- **Underlying principle:** Bellman Optimality Equation and Banach's Fixed-Point Theorem. Because $\gamma = 0.95 < 1$, the Bellman optimality operator $\mathcal{T}^*$ is a $\gamma$-contraction in the supremum norm on $\mathbb{R}^{11}$, guaranteeing a unique fixed point $V^*$ and an exact optimal deterministic stationary policy $\pi^*$.
- **Expected vs. observed behavior:** Expected rapid, deterministic convergence to the exact global optimum with zero variance. The run confirmed this: value iteration converged in **386 sweeps** (`0.028 s`, `25,476` backups, `0` env steps) to **8,460.22 tenge** at `K = 0`, and in `0.030 s` (`24,882` backups, `0` env steps) to **6,065.48 tenge** at `K = 200`, automatically discovering the optimal $(s, S)$ batch-ordering structure without needing a parametric policy template.
- **Where it stops applying:** When the exact transition tensor $P(s' \mid s, a)$ and reward matrix $R(s, a)$ are unknown (e.g., unknown customer demand distribution), when the state space explodes (curse of dimensionality across hundreds of SKUs or multi-day delivery pipelines), or when dynamics are non-stationary.

### 3. Q-learning (Model-free stochastic approximation / temporal-difference control)
- **Underlying principle:** Off-policy Temporal-Difference (TD) control (Watkins & Dayan, 1992) combined with Robbins–Monro stochastic approximation. Because the policy class is full tabular $Q(s, a)$ over all 66 legal pairs, Q-learning can represent arbitrary $(s, S)$ rules without knowing $(P, R)$, provided every legal pair is visited infinitely often and step sizes satisfy $\sum \alpha_n = \infty, \sum \alpha_n^2 < \infty$.
- **Expected vs. observed behavior:** Expected near-optimal performance given sufficient days, non-zero seed variance from finite-sample demand noise and $\varepsilon = 0.2$ exploration, and lower regret than the order-up-to sweep once `K = 200` breaks base-stock optimality. The runs confirmed every aspect:
  - At `K = 0` (`100,000` days, 10 seeds), Q-learning scored a mean of **8,421.02 tenge** (`sd = 41.49`, `min = 8,341.48`, `max = 8,460.22`), giving a small mean regret of **39.20 tenge**.
  - At `K = 200` (`100,000` days, 10 seeds), Q-learning achieved a mean score of **5,979.31 tenge** (`sd = 108.20`, `min = 5,691.61`, `max = 6,044.34`), cutting mean regret to **86.17 tenge**—more than **11 times lower** than the order-up-to sweep's **983.27 tenge** regret.
  - Across Part 4c's day budgets at `K = 200`, Q-learning's mean regret dropped from **641.80 tenge** (`1,000` days) $\rightarrow$ **351.45** (`3,000` days) $\rightarrow$ **204.64** (`10,000` days) $\rightarrow$ **46.21** (`30,000` days), before rising slightly to **86.17** at `100,000` days due to finite-sample stochastic fluctuations after step sizes decayed (`alpha_half_life = 50`).
- **Where it stops applying:** In high-stakes physical environments where exploratory random orders ($\varepsilon = 0.2$) and tens of thousands of real days (`30,000` days $\approx 82$ years) are unaffordable, or when demand is non-stationary after $\alpha_n$ has decayed near zero.

---

## 3. What was measured

### Experimental conditions and reproducibility
All metrics below were generated by `lab07_three_routes.ipynb` and recorded in `results.json` under identical evaluation conditions: `ShopParams` (`capacity = 10`, `price = 500`, `unit_cost = 300`, `holding_cost = 40`, `shortage_cost = 100`, `start_stock = 5`, `horizon = 100`), $\gamma = 0.95$, `SEEDS = [0..9]`, exact infinite-horizon `score_policy`, `sweep_episodes = 30`, `q_steps = 100,000`, and Q-learning hyperparameters $\alpha_0 = 0.5$, `alpha_half_life = 50`, $\varepsilon = 0.2$. Every run is deterministic given `SEEDS` and can be reproduced directly from the committed notebook.

### Choice of delivery fee (`FIXED_COST = 200`)
I selected `FIXED_COST = 200` tenge per delivery because it equals the exact per-unit gross margin (`price - unit_cost = 500 - 300 = 200` tenge). Economically, ordering a single unit when `K = 200` yields zero gross profit before holding or shortage costs, forcing any good policy to batch replenishments and wait until stock falls below a reorder threshold $s < S - 1$. This cleanly separates unconstrained tabular policies from single-threshold order-up-to rules without making the shop unprofitable (`optimum = 6,065.48 > 0`).

### Summary of measurements across routes and budgets

**Table 1 — Three routes side by side (`gamma = 0.95`, `10` seeds for stochastic routes):**

| Shop condition | Route | Runs | Score mean (tenge) | Score SD | Score min | Score max | Regret mean (tenge) | Env steps | Backups | Sec/run |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lecture shop (`K = 0`)** | Value iteration | 1 | **8,460.22** | 0.00 | 8,460.22 | 8,460.22 | **0.00** | 0 | 25,476 | 0.028 |
| **Lecture shop (`K = 0`)** | Order-up-to sweep | 10 | **8,460.22** | 0.00 | 8,460.22 | 8,460.22 | **0.00** | 33,000 | 0 | 0.563 |
| **Lecture shop (`K = 0`)** | Q-learning | 10 | **8,421.02** | 41.49 | 8,341.48 | 8,460.22 | **39.20** | 100,000 | 100,000 | 4.683 |
| **Delivery fee (`K = 200`)** | Value iteration | 1 | **6,065.48** | 0.00 | 6,065.48 | 6,065.48 | **0.00** | 0 | 24,882 | 0.030 |
| **Delivery fee (`K = 200`)** | Order-up-to sweep | 10 | **5,082.21** | 0.00 | 5,082.21 | 5,082.21 | **983.27** | 33,000 | 0 | 0.567 |
| **Delivery fee (`K = 200`)** | Q-learning | 10 | **5,979.31** | 108.20 | 5,691.61 | 6,044.34 | **86.17** | 100,000 | 100,000 | 4.449 |

**Table 2 — Equal-days budget comparison on the `K = 200` shop (`optimum = 6,065.48` tenge, `10` seeds):**

| Budget (days) | Q-learning regret mean | Q-learning regret SD | Q-learning regret max | Sweep episodes | Sweep days used | Sweep regret mean | Sweep regret max |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1,000** | **641.80** | 355.29 | 1,424.76 | 2 | 2,200 | **1,004.19** | 1,192.48 |
| **3,000** | **351.45** | 221.33 | 747.64 | 2 | 2,200 | **1,004.19** | 1,192.48 |
| **10,000** | **204.64** | 203.23 | 687.30 | 9 | 9,900 | **1,004.19** | 1,192.48 |
| **30,000** | **46.21** | 40.47 | 135.52 | 27 | 29,700 | **983.27** | 983.27 |
| **100,000** | **86.17** | 108.20 | 373.87 | 90 | 99,000 | **983.27** | 983.27 |

### Why regret and shared seeds are used
- **Why regret instead of raw score or percentage:** Regret ($\text{optimum} - \text{score}$, in tenge) directly measures economic loss relative to the best achievable policy on the same shop. With delivery fees, discounted returns can approach zero or turn negative, making percentage ratios undefined or misleading; regret in tenge remains linear and interpretable across all fee regimes.
- **Why the same ten seeds (`0..9`):** Evaluating Q-learning and the sweep on identical `SeedSequence` streams implements common random numbers (paired comparison), removing demand-stream variance when comparing routes and isolating algorithmic variance (`score_sd`) from environment luck.

---

## 4. The choice, and what would reverse it

### Recommended route and target manager
I recommend **Value Iteration** as the primary route whenever the shop manager has an estimated or calibrated demand distribution (`demand_probs`) and known unit economics (`price`, `unit_cost`, `holding_cost`, `shortage_cost`, `order_fixed_cost`) to construct `(P, R)`. For a manager who **does not know the demand distribution** and has **no simulator**—only raw daily Point-of-Sale (POS) logs or live shop days—I recommend **Q-learning** (with decaying step size) over the order-up-to sweep whenever fixed delivery fees (`K > 0`) are present, provided the manager can supply at least **3,000–30,000 days** of historical or simulated experience.

### Quantitative comparison: accuracy vs. cost
- **Value iteration vs. alternatives:** On both shops (`K = 0` and `K = 200`), value iteration achieves **0.00 tenge regret** with **zero variance** (`sd = 0.00`), **0 live shop days**, and **0.03 seconds** of CPU time (`25,476` and `24,882` expected backups). Even on `K = 0`, it saves `33,000` simulated days compared to the sweep and eliminates Q-learning's **39.20 tenge** mean regret (`sd = 41.49`). On `K = 200`, it outperforms Q-learning by **86.17 tenge** on average (up to **373.87 tenge** on Q-learning's worst seed) and outperforms the order-up-to sweep by **983.27 tenge**—nearly 16% of total shop value—without risking a single suboptimal live order.
- **Q-learning vs. order-up-to sweep under fixed delivery fees (`K = 200`):** When `(P, R)` is unavailable, Q-learning beats the sweep at **every single day budget** in Table 2: at `1,000` days (`641.80` vs. `1,004.19` mean regret, even though the sweep actually consumed `2,200` days), at `3,000` days (`351.45` vs. `1,004.19`), at `10,000` days (`204.64` vs. `1,004.19`), and at `30,000` days (`46.21` vs. `983.27`, a **937.06-tenge** advantage). A real shop day costs one calendar day (`30,000` days $\approx 82.2$ years), so neither sample-based route should be trained from scratch on a live store if historical demand data can be used to fit `demand_probs` first.

### Conditions that would reverse the recommendation
1. **No transition model `(P, R)` and no way to estimate demand probabilities (e.g., black-box simulator or censored demand logs):** Reverses from **Value Iteration $\rightarrow$ Q-learning** (if `K > 0` and $\ge 3,000$ simulated/historical days are available).
2. **Zero delivery fee (`K = 0`) with a black-box simulator and moderate sample budget:** Reverses to **Order-up-to sweep**, which achieves **0.00 regret** (`sd = 0.00`) in `33,000` simulated days (`0.56 s`), beating Q-learning's `39.20` mean regret (`sd = 41.49`) at `100,000` days because the sweep exploits the known structural optimality of base-stock policies when `K = 0`.
3. **Extremely tiny budget on a live shop (`<= 1,000` real days) where worst-case tail risk matters:** At `1,000` days on `K = 200`, Q-learning has a lower *mean* regret (`641.80` vs. `1,004.19`), but its *worst-case* seed regret reaches **1,424.76 tenge** (`sd = 355.29`), worse than the sweep's worst seed (`1,192.48 tenge`). A risk-averse manager with `< 2,000` live days and no model would prefer a conservative heuristic over uncalibrated online exploration.
4. **Large multi-product or continuous state spaces (e.g., 500 SKUs or lead-time pipelines):** Tabular value iteration and tabular Q-learning both become intractable due to state-space explosion, reversing the choice toward parametric `(s, S)` heuristics or function-approximation RL.

---

## 5. What this comparison cannot settle

1. **Generalization beyond one synthetic shop and one fee level:** All comparisons were run on a single 11-state synthetic shop (`capacity = 10`, fixed 7-point `demand_probs`, `gamma = 0.95`) and detailed multi-seed/budget runs were performed at only two fee values (`K = 0` and `K = 200`). We cannot claim from these numbers alone how the crossover day budget between Q-learning and the sweep shifts at intermediate fees (e.g., `K = 50` or `K = 100`) or under higher demand variance.
2. **Hyperparameter sensitivity of Q-learning:** We did not vary Q-learning's initial step size ($\alpha_0 = 0.5$), decay half-life (`50`), or exploration rate ($\varepsilon = 0.2$). Notably, on `K = 200`, Q-learning's mean regret increased from **46.21 tenge** (`sd = 40.47`) at `30,000` days to **86.17 tenge** (`sd = 108.20`) at `100,000` days—a difference of **39.96 tenge**, which is smaller than the cross-seed standard deviation at `100,000` days (`108.20 tenge`). Similarly, at `1,000` days on `K = 200`, the difference between Q-learning's mean regret (`641.80`) and the sweep's (`1,004.19`) is `362.39 tenge`, barely above Q-learning's seed spread (`sd = 355.29`).
3. **Model misspecification error in value iteration:** Value iteration achieved `0.00` regret because `transition_model` was given the *exact* ground-truth `demand_probs`. In reality, a manager estimates `demand_probs` from finite sales data; our experiment does not measure how much estimation error in `P` degrades value iteration relative to model-free Q-learning.

**Next steps to make the ranking more reliable:** Run a sensitivity grid across `K in {50, 100, 150, 200, 300}` and Q-learning schedules (`epsilon` decay and `alpha_half_life in {50, 200, 500}`) over `50` seeds, and test value iteration using an *estimated* transition matrix $\hat{P}$ built from $N \in \{100, 500, 2000\}$ historical days rather than the oracle `P`. This tempers Section 4's recommendation: value iteration is unbeatable when the model is accurate, but when `P` must be estimated from scarce data, its advantage over Q-learning narrows.

---

## 6. AI-use declaration

In completing Lab 07, I used a conversational AI assistant (Gemini) as a technical reference and drafting aid while executing all code runs and verifying all metrics personally in Google Colab. Specifically, AI assistance was used for three tasks:
1. **Task decomposition and structure (`DECOMPOSITION.md`):** Reviewing the prompt requirements and ABET PI 1.1 rubric dimensions to organize the problem into six non-overlapping subproblems with explicit input/output array shapes and failure modes before writing any code.
2. **Implementation verification (`lab07_three_routes.ipynb`):** Confirming NumPy tensor contraction syntax (`np.einsum("ast,t->sa", p_next, v)`) for `bellman_backup` and legal-action masking logic for `epsilon_greedy` and `q_update`, after which I executed all cells top-to-bottom in Colab and verified that `check_bellman_backup`, `check_q_learning`, and Part 5's completeness check passed with zero errors.
3. **Prose refinement (`JUSTIFICATION.md`):** Structuring the comparative analysis across the PI 1.3 rubric dimensions and checking that every quoted score, regret, standard deviation, backup count, and runtime matched the exact outputs saved in `results.json`.

All numerical results in `results.json` and `JUSTIFICATION.md` were produced directly by my own execution of `lab07_three_routes.ipynb` in Google Colab, and I can independently explain the Bellman optimality operator, $\varepsilon$-greedy exploration, Robbins–Monro step-size decay, and the economic trade-off between base-stock $(S)$ and $(s, S)$ ordering policies.
