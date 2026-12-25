# supplier-allocation-milp

[![CI](https://github.com/arshdeepdandiala/supplier-allocation-milp/actions/workflows/ci.yml/badge.svg)](https://github.com/arshdeepdandiala/supplier-allocation-milp/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Risk-aware supplier contracts under uncertain demand and supplier disruptions: a two-stage stochastic MILP with
CVaR, solved by sample average approximation in Pyomo and HiGHS, and by a Benders decomposition that scales to
thousands of scenarios.

**Headline.** On 30 real Walmart food items, the stochastic contract plan earns **$8.0K more profit a quarter (+8%)**
than a careful rule-following buyer and $2.3K more than a deterministic plan on mean demand, at a higher fill rate
(**92.7% vs 92.4%**). Adding a small CVaR weight lifts the worst 5% of quarters by **$6.2K over the buyer**. A
"always dual-source" share cap, the usual answer to supplier risk, makes those quarters *worse*.

This repo is part of a connected portfolio:

| Repo | Role here |
| --- | --- |
| [demand-forecast-replenishment](https://github.com/arshdeepdandiala/demand-forecast-replenishment) | Forecasting engine. Its quantile contract gives each item's demand level. |
| [inventory-optimization](https://github.com/arshdeepdandiala/inventory-optimization) | Prices the safety stock a slow or unreliable supplier forces on the DC. |
| **supplier-allocation-milp** (this repo) | Signs the quarterly contracts. |

v1 (a single-cycle deterministic MILP with quantity discounts, capacity, quality and a share cap) is kept as it was
in [docs/v1.md](docs/v1.md). v2 builds on that model.

## 1. Business problem

A grocery distributor's DC signs quarterly contracts for its top food items with a pool of approved suppliers. Each
supplier quotes all-units discount tiers and has a capacity, a lead time and a defect rate, and some quarters it
ships only part of the order (a plant outage, a regional storm, a port strike). When contracted supply falls short
the buyer pays a premium on the spot market, or the shelf goes empty and the sale is lost. Leftover stock sells next
quarter at a discount.

**Question:** how much of each item should we contract from each supplier to maximise expected quarterly profit,
and what does it cost to protect the worst quarters?

## 2. Mathematical formulation

Two-stage stochastic MILP. **First stage (now):** choose suppliers, discount tiers and contracted quantities.
**Second stage (each scenario ω):** demand and each supplier's delivered share are revealed, then the buyer buys spot,
loses sales or carries leftovers. Full derivation and modelling notes: [docs/v2-plan.md](docs/v2-plan.md).

### Sets and parameters

| Symbol | Meaning |
| --- | --- |
| $I$, $J$, $K_{ij}$ | suppliers, items, price tiers of supplier $i$ for item $j$ |
| $\Omega$, $p_\omega$ | scenarios and their probabilities ($1/N$ under SAA, $N = 200$) |
| $d_{j\omega}$ | quarterly demand of item $j$ in scenario $\omega$ |
| $a_{i\omega} \in [0,1]$ | share of supplier $i$'s contracted quantity that arrives in $\omega$ |
| $c_{ijk}$, $f_i$ | contract unit price in tier $k$; fixed cost of using supplier $i$ for the quarter |
| $g_{ij}$ | safety-stock cost per unit contracted from $i$, from its lead-time mean and spread |
| $c^s_j$, $\bar s_j$ | spot price ($1.25\times$ the best list price) and spot capacity |
| $b_j$ | shelf price, charged per lost sale |
| $h_j$, $v_j$ | holding cost and salvage value per leftover unit |
| $\lambda$, $\gamma$ | weight on risk and CVaR level ($\gamma = 0.95$: the worst 5% of quarters) |

### Decision variables

First stage: $x_{ijk} \ge 0$ units contracted, $z_{ijk} \in \{0,1\}$ tier chosen, $y_i \in \{0,1\}$ supplier used.
Second stage: spot buys $s_{j\omega}$, lost sales $u_{j\omega}$, leftovers $e_{j\omega}$. CVaR helpers: $\eta$ (the
value at risk) and $w_\omega \ge 0$.

### Objective

Cost in scenario $\omega$. Contract units are paid for only when they arrive:

```math
Q_\omega = \sum_{i,j,k} c_{ijk}\, a_{i\omega}\, x_{ijk} + \sum_j \big(c^{s}_j s_{j\omega} + b_j u_{j\omega} + (h_j - v_j)\, e_{j\omega}\big)
```

```math
\min \; \sum_i f_i y_i + \sum_{i,j,k} g_{ij} x_{ijk}
+ (1-\lambda) \sum_\omega p_\omega Q_\omega
+ \lambda \Big(\eta + \frac{1}{1-\gamma} \sum_\omega p_\omega w_\omega\Big)
```

### Constraints

```math
\begin{aligned}
&\text{(2) Tier bounds} && L_{ijk}\, z_{ijk} \le x_{ijk} \le \tilde U_{ijk}\, z_{ijk} && \forall i,j,k \\
&\text{(3) One tier per order} && \textstyle\sum_k z_{ijk} \le 1 && \forall i,j \\
&\text{(4) Capacity} && \textstyle\sum_k x_{ijk} \le \mathit{cap}_{ij} && \forall i,j \\
&\text{(5) Activation} && z_{ijk} \le y_i && \forall i,j,k \\
&\text{(7) Quality} && \textstyle\sum_{i,k} q_i\, x_{ijk} \le \bar q_j \sum_{i,k} x_{ijk} && \forall j \\
&\text{(8) Balance} && \textstyle\sum_{i,k} a_{i\omega} x_{ijk} + s_{j\omega} + u_{j\omega} - e_{j\omega} = d_{j\omega} && \forall j, \omega \\
&\text{(9) Spot capacity} && s_{j\omega} \le \bar s_j && \forall j, \omega \\
&\text{(10) CVaR on loss} && w_\omega \ge Q_\omega - \textstyle\sum_j b_j d_{j\omega} - \eta && \forall \omega
\end{aligned}
```

Constraints (2)–(5) and (7) are v1's. The v1 share cap (6), $\sum_k x_{ijk} \le \alpha \sum_{i,k} x_{ijk}$, is optional
so it can be compared with CVaR.

### Modelling choices

- **CVaR on loss, not on cost** (Rockafellar and Uryasev, 2000). Loss is $Q_\omega$ minus the revenue of the
  quarter's demand, so it is −profit. A high-demand quarter costs more but earns more; CVaR on cost would hedge
  against the best quarters. The linear form keeps the model a MILP, and sweeping λ traces the frontier a category
  manager signs off on.
- **Pay on arrival.** Undelivered contract units are not paid for, which is how grocery contracts usually work and
  keeps $Q_\omega$ linear in $x$.
- **Disruptions with a common cause.** Each supplier sits in one of 3 regions. A regional shock hits all suppliers
  in it, and each can also fail alone. Independent failures would make spreading volume look safer than it is.
- **Lead time as a per-unit cost.** $g_{ij} = h_j \cdot 1.645\sqrt{(7+L_i)\sigma_d^2 + \mu_d^2\sigma_{L_i}^2}\,/\,\bar d_j$,
  the safety stock of weekly call-offs at 95% cycle service (Vandeput, *Inventory Optimization: Models and
  Simulations*, ch. 6). It stays linear by pricing each supplier's share on its own. A simulation of the blended
  mix checks the error (section 5).
- **Extensive form, no decomposition.** 200 scenarios × 30 items is about 18,000 second-stage variables and about 480 binaries.
  HiGHS solves it in about 40 s, so Benders would add code without adding speed.
- **Every number out of sample.** Policies are optimised on 200 scenarios and scored on 10,000 fresh ones. The
  in-sample objective has a $4K spread between samples, which is larger than the effect being measured.

### Data

- **Items and demand are real:** the top 30 FOODS_3 steady sellers by CA revenue in Walmart M5. Each quarter's
  demand level comes from the forecasting engine's contract (`forecasts/quantiles.csv.gz`). The spread comes from the
  history of quarter-ahead forecast errors, because the engine's 10-day spread scaled to a quarter covered only 33%
  of hold-out quarters at the 90% level. Lognormal, with one common factor (ρ = 0.16). On three hold-out quarters
  the 50/80/90% intervals hold 54/80/90% of actuals.
- **Suppliers are synthetic** (8 suppliers, 3 regions, 157 offers), from a seeded generator documented in
  [data/README.md](data/README.md). Cheaper suppliers are farther away, slower, less reliable and lower quality. No
  employer data is used.

### Baselines

1. **Careful buyer:** v1's rule-following buyer. Only suppliers that meet the quality target, cheapest first, at most
   50% of an item per supplier.
2. **EV MILP:** the v1 model on mean demand with full delivery. This is what a deterministic planner signs.
3. **EV MILP + 50% cap:** the usual "always dual-source" answer to supplier risk.

### Symbols in code

| Formulation | Code (`stochastic.py`) |
| --- | --- |
| $x_{ijk}, z_{ijk}, y_i$ | `m.x[i, j, k]`, `m.z[i, j, k]`, `m.y[i]` |
| $s_{j\omega}, u_{j\omega}, e_{j\omega}$ | `m.s[j, w]`, `m.u[j, w]`, `m.e[j, w]` |
| $\eta, w_\omega$ | `m.eta`, `m.w[w]` |
| $\lambda, \gamma$ | `lam`, `gamma` arguments of `build_two_stage` |
| $Q_\omega$ | `m.Q[w]` |
| $g_{ij}$ | `Instance.unit_extra`, built by `leadtime.py` |

## 3. Approach and solver choice

- **Pyomo + HiGHS** (`appsi_highs`). Free, pip-installable, and the same model runs on Gurobi by changing the
  solver name.
- **Sample size by experiment, not by habit.** Five independent samples were solved at N = 50, 100, 200 and 400. The
  out-of-sample cost stops improving at N = 200, where the five solutions agree within $0.1K.
- **Second stage in closed form for scoring.** Given a contract plan and one scenario, the best recourse is a simple
  rule (use spot up to capacity if it is cheaper than losing the sale, otherwise lose it). `evaluate.py` scores
  10,000 scenarios with NumPy in a second, instead of solving 10,000 LPs.
- **Benders decomposition for many scenarios** (`benders.py`, M7). The second stage is continuous and always
  feasible, so the master MILP keeps the supplier and tier decisions and every scenario is priced in closed form.
  Cuts are split by item for the expected cost and by scenario for CVaR. Risk-neutral, it solves 1,600 scenarios in
  10 s against 419 s for the full MILP (42×) and stays near 10 s at 6,400. With CVaR it is slower below 400 scenarios
  and 2× faster at 800. Design, dropped versions and the reasoning: [docs/v2-benders.md](docs/v2-benders.md).
- **v1 model rebuilt for scale.** v1 summed constraints by scanning every key, which is quadratic. Index maps make
  the 30-item deterministic model build and solve in about 1 s.

## 4. Results

All figures are per quarter, scored on 10,000 out-of-sample quarters. One quarter is about 145,000 units and $275K
of purchases at list price.

| Policy | Expected cost | Expected profit | Profit in the worst 5% | Fill rate | Suppliers |
| --- | ---: | ---: | ---: | ---: | ---: |
| Careful buyer (50% cap) | $291.9K | $99.9K | $59.4K | 92.4% | 7 |
| EV MILP | $286.2K | $105.6K | $65.7K | 92.1% | 6 |
| EV MILP + 50% cap | $289.7K | $102.1K | $62.7K | 92.3% | 6 |
| **Two-stage SAA** | **$283.9K** | **$107.9K** | $64.5K | **92.7%** | 4 |
| **Two-stage + CVaR λ = 0.25** | $284.3K | $107.5K | **$65.6K** | 92.2% | 4 |

![CVaR vs share cap frontier](docs/figures/v2_frontier.png)

1. **Business impact: +$8.0K profit a quarter (about $32K a year) on 30 items, with fill rate up from 92.4% to
   92.7%,** against a careful buyer. The deterministic MILP alone recovers $5.7K of that. Modelling the uncertainty
   adds $2.3K more (the value of the stochastic solution, VSS = 0.8%).
2. **A deterministic plan is 11% too optimistic.** The EV plan expects to pay $257.1K and actually pays $286.2K,
   because spot buys and lost sales only ever add cost. Budgets built on it miss.
3. **The stochastic plan hedges by buying more cheap volume, not by spreading.** It contracts 8% more units from 4
   suppliers (one or two per region) and lets leftovers carry over, which cuts spot buys by $7.5K.
4. **The bad quarters are low-demand quarters.** Removing all supplier disruptions barely moves the worst 5%; fixing
   demand at its mean removes most of it. CVaR protects them by contracting less, so less is left over. A share cap
   does the opposite: at the same $0.4K of expected profit, CVaR adds $1.1K to the worst quarters and a 60% cap takes
   $1.7K away. Every cap from 80% to 40% makes the tail worse.
5. **Better information is worth 7 times better optimisation.** The expected value of perfect information is $16.1K a
   quarter against a VSS of $2.3K. A tighter quarterly forecast, or a contract that can be adjusted mid-quarter, is
   the bigger lever. That points back to the forecasting engine.

**Recommendation:** sign the two-stage plan with λ = 0.1 to 0.25. It gains $0.8–1.1K of worst-quarter profit for
$0.1–0.4K of expected profit, and fill drops by under a point. Use a share cap only where a contract or regulator
requires one, and price it from the frontier above. Above λ = 0.5 the model overfits the 10 tail scenarios of a
200-scenario sample; solved on 800 scenarios with Benders (M7), λ = 0.9 lifts worst-quarter profit to $68.3K instead.

Details, every table and the SAA stability check: [docs/v2-results.md](docs/v2-results.md).

## 5. Sensitivity analysis

Each scenario changes the instance, re-solves all three models, and scores them on 10,000 quarters drawn under the
same change.

| Scenario | Two-stage gain over EV | Fill, EV → two-stage | CVaR λ = 0.25: worst-5% gain | CVaR's cost in expected profit |
| --- | ---: | --- | ---: | ---: |
| Base | +$2.3K | 92.1% → 92.7% | +$1.1K | −$0.4K |
| Leftovers worth 60%, not 90% | +$2.4K | 92.1% → 89.4% | +$3.1K | −$1.3K |
| Demand spread × 1.5 | +$4.0K | 77.6% → 79.9% | +$3.8K | −$1.3K |
| Disruption odds × 2 | +$2.9K | 90.3% → 91.9% | +$0.9K | −$0.4K |
| Common-cause risk only | +$2.2K | 92.2% → 92.2% | +$1.4K | −$0.2K |
| Spot premium 50% | +$4.9K | 92.1% → 93.6% | +$0.4K | −$0.8K |
| Spot capacity halved | +$2.6K | 87.2% → 89.2% | +$3.1K | −$0.1K |

- **The stochastic plan wins in all 7 scenarios**, by $2.2K to $4.9K a quarter, and more when mistakes cost more.
- **The gain does not depend on generous salvage.** With leftovers worth 60%, the model buys less and accepts lower
  fill instead of overstock, and still wins by $2.4K.
- **CVaR lifts the worst quarters in every scenario**, most where overstock or a demand miss hurts most.
- **The lead-time cost approximation holds.** Simulating the blended supplier mix needs about 4% *more* safety stock
  than the linear $g_{ij}$ ($1,431 vs $1,369 a quarter), because mixing a 6-day and a 13-day supplier adds the
  spread between them. The $62 gap changes no decision.

## 6. Limitations and next steps

- **One quarter, one contract.** No multi-quarter contracts, no mid-quarter re-planning and no price uncertainty.
  EVPI says re-planning is the most valuable extension.
- **Synthetic suppliers.** The cheap-means-risky link is built into the generator, so the size of every supplier
  effect depends on it. Demand is real.
- **Stock-outs cost only lost revenue.** Goodwill and contract penalties are not priced, so the model's fill rate
  (90–93%) is lower than many retailers would accept. A fill-rate floor or a penalty per lost unit is a one-line
  change.
- **Tail estimates rest on 10 scenarios.** The 5% tail of a 200-scenario sample is small. The Benders solver (M7)
  makes larger samples practical, but its CVaR master is heavier than the risk-neutral one, and HiGHS has no
  lazy-constraint callback for branch-and-Benders-cut.
- **Average quality, not lot quality**, as in v1.
- **Next:** a spend and supplier scorecard view on synthetic data, where scorecard results set each supplier's
  disruption risk in this model.

## 7. How to run

```bash
git clone https://github.com/arshdeepdandiala/supplier-allocation-milp && cd supplier-allocation-milp
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m supplier_allocation.evaluate                  # baselines, a few seconds
python -m supplier_allocation.saa                       # two-stage + SAA check (~16 min); also frontier (~23 min), sensitivity (~12 min)
python -m supplier_allocation.benders --scenarios 3200  # Benders, risk-neutral, about 10 s
```

The v2 instance in `data/v2/` is committed. Rebuilding it from M5 needs the `engine` extra; see
[data/README.md](data/README.md). `pytest` runs 77 tests, including small instances with hand-checked optima and Benders checked against the extensive form.

## References

- Rockafellar, R. T. and Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk* 2(3).
- Birge, J. R. and Louveaux, F. (2011). *Introduction to Stochastic Programming*, 2nd ed., ch. 4 (VSS and EVPI).
- Van Slyke, R. and Wets, R. (1969). L-shaped linear programs with applications to optimal control and stochastic
  programming. *SIAM Journal on Applied Mathematics* 17(4).
- Kleywegt, A., Shapiro, A. and Homem-de-Mello, T. (2002). The sample average approximation method for stochastic
  discrete optimization. *SIAM Journal on Optimization* 12(2).
- Vandeput, N. *Inventory Optimization: Models and Simulations*, ch. 6 (lead-time variability) and ch. 9 (demand
  distributions).

## Related projects

Sister repos: [demand-forecast-replenishment](https://github.com/arshdeepdandiala/demand-forecast-replenishment), [inventory-optimization](https://github.com/arshdeepdandiala/inventory-optimization), [capacitated-lot-sizing](https://github.com/arshdeepdandiala/capacitated-lot-sizing). Portfolio and case studies: [arshdeepsingh.ca](https://arshdeepsingh.ca).
