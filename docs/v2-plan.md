# v2 plan: risk-aware sourcing

Status: proposal for review. Nothing in `src/` changes in this PR.

v1 answers "how should we split one known order across suppliers?" with a deterministic MILP. It treats risk with a
single share cap α: no supplier gets more than α of a product. v2 asks the question a buyer actually faces when
signing quarterly contracts: **demand is uncertain, suppliers sometimes fail to deliver, and backup supply costs
more. Which contracts minimise expected cost, and how much do we pay to protect against a bad quarter?**

v2 is core repo 3 of 5. It is connected to the first two:

- **Demand** comes from the [forecasting engine](https://github.com/arshdeepdandiala/demand-forecast-replenishment)'s
  quantile contract (`forecasts/quantiles.csv.gz`, CA DC total). The items are real Walmart M5 food items.
- **Lead-time cost** comes from [inventory-optimization](https://github.com/arshdeepdandiala/inventory-optimization).
  A supplier with a longer or less reliable lead time needs more safety stock, and `iopt` prices it.
- **Suppliers** stay synthetic, made by a documented generator. No public dataset has supplier prices, capacities
  and failure rates, and no employer data is used.

## 1. Business problem

A grocery distributor's DC buys its top food items from a pool of approved suppliers under quarterly contracts.
Each supplier quotes all-units discount tiers, has a capacity, a lead time and an on-time record, and sometimes
delivers only part of an order (a plant outage, a regional storm, a carrier strike). When contracted supply falls
short, the buyer covers the gap on the spot market at a premium, or the shelf goes empty and the sale is lost.

**Question:** how much of each item should we contract from each supplier so that expected quarterly cost
(purchase, fixed, safety stock, spot buys and lost margin) is lowest, and how much expected cost does it take to
cut the cost of the worst 5% of quarters?

## 2. Mathematical formulation

Two-stage stochastic MILP, solved by sample average approximation (SAA) on a set of scenarios Ω.
**First stage (now):** pick suppliers, tiers and contracted quantities. **Second stage (each scenario ω):** demand
and supplier availability are revealed; buy spot or lose sales to cover the gap.

### Sets and new parameters (v1's stay as they are)

| Symbol | Meaning |
| --- | --- |
| $\Omega$, $p_\omega$ | demand-and-disruption scenarios and their probabilities ($p_\omega = 1/\lvert\Omega\rvert$ under SAA) |
| $d_{j\omega}$ | demand of item $j$ over the quarter in scenario $\omega$ (from the engine's quantiles) |
| $a_{i\omega} \in [0,1]$ | share of supplier $i$'s contracted quantity that arrives in scenario $\omega$ |
| $c^{s}_j$ | spot price, $(1+\pi)$ times the item's best contract price |
| $\bar{s}_j$ | spot capacity per quarter |
| $b_j$ | revenue lost per unit short (the M5 shelf price; with the purchase cost already in the objective, the net loss is the margin) |
| $h_j$, $v_j$ | holding cost and salvage value per unit left over at quarter end |
| $g_{ij}$ | safety-stock cost per unit contracted from $i$, priced by `iopt` from $i$'s lead-time mean and spread |
| $\lambda \in [0,1]$, $\gamma$ | weight on risk and the CVaR level (γ = 0.95: the worst 5% of quarters) |

### Decisions

First stage, as v1: $x_{ijk}$, $z_{ijk}$, $y_i$. Second stage, per scenario: spot units $s_{j\omega}$, lost units
$u_{j\omega}$, leftover units $e_{j\omega}$. CVaR helpers: $\eta$ (the value-at-risk) and $w_\omega \ge 0$.

### Model

Scenario cost: contract units are paid for only when they arrive.

```math
Q_\omega = \sum_{i,j,k} c_{ijk}\, a_{i\omega}\, x_{ijk} + \sum_j \big(c^{s}_j s_{j\omega} + b_j u_{j\omega} + (h_j - v_j)\, e_{j\omega}\big)
```

```math
\min \; \sum_i f_i y_i + \sum_{i,j,k} g_{ij} x_{ijk}
+ (1-\lambda) \sum_\omega p_\omega Q_\omega
+ \lambda \Big(\eta + \frac{1}{1-\gamma} \sum_\omega p_\omega w_\omega\Big)
```

```math
\begin{aligned}
&\text{(8) Balance} && \textstyle\sum_{i,k} a_{i\omega} x_{ijk} + s_{j\omega} + u_{j\omega} - e_{j\omega} = d_{j\omega} && \forall j, \omega \\
&\text{(9) Spot capacity} && s_{j\omega} \le \bar{s}_j && \forall j, \omega \\
&\text{(10) CVaR} && w_\omega \ge Q_\omega - \textstyle\sum_j p_j d_{j\omega} - \eta && \forall \omega
\end{aligned}
```

plus v1's (2)–(5) and (7) on the contracted quantities. The share cap (6) becomes optional, so v2 can test it
against CVaR.

### Modelling choices

- **CVaR, linearised** (Rockafellar and Uryasev, 2000). The $\eta + \frac{1}{1-\gamma}\sum p_\omega w_\omega$ form
  keeps the model a MILP. Sweeping λ from 0 to 1 traces the frontier of expected cost against the cost of a bad
  quarter, which is the trade-off a category manager signs off on.
- **Pay on arrival.** Contract units that a disrupted supplier never ships are not paid for. Contracts in grocery
  usually work this way, and it keeps $Q_\omega$ linear.
- **Lead time as a per-unit cost, $g_{ij}$.** The DC's safety stock depends on the lead time of the supplier that
  ships. v2 prices it per unit with `iopt`, at 95% cycle service, as if each supplier's share were planned on its
  own. That is linear and slightly pessimistic, since a blend of suppliers pools lead-time risk. M5 checks the
  error by simulating one blended policy.
- **Disruptions with a common cause.** Each supplier belongs to a region. A regional shock hits every supplier in
  it at once, and a supplier can also fail on its own. Independent failures would make spreading volume look
  safer than it is. That is the main reason a share cap can mislead.
- **Demand over a quarter.** The quarterly demand of each item is built from the engine's weekly 10-day forecasts,
  rescaled to 7 days and summed over 13 weeks. The fitted distribution (`iopt.demand`) gives the scenario draws.
  Weekly errors are assumed independent; M1 tests that against the hold-out year, and the variance is widened if
  the test fails.

### Baselines

Each policy is scored on the same 10,000 fresh scenarios, never on the ones it was optimised on.

1. **Careful buyer** (from v1): rules by hand, cheapest first, share cap.
2. **Expected-value MILP (EV):** v1's model on mean demand with full availability. This is what a deterministic
   planner signs.
3. **EV + 50% share cap:** today's usual answer to supplier risk ("always dual-source").

The textbook measures come for free: the value of the stochastic solution, VSS = cost(EV policy) − cost(stochastic
policy), and the expected value of perfect information, EVPI.

## 3. Milestones

| Milestone | Delivers | Done when |
| --- | --- | --- |
| **M1 data** | `demand.py` reads the engine contract for the top N CA items by revenue (default N = 30) and builds quarterly demand; `suppliers.py` v2 generator (regions, lead times, on-time rate, disruption odds, partial availability); `scenarios.py` draws Ω | Generators documented in `data/README.md`; independence test reported; scenario tests pass |
| **M2 deterministic at scale** | v1 model refactored to index sets per item (v1 builds sums by scanning every key, which is quadratic and slow at 30 items × 8 suppliers); $g_{ij}$ from `iopt`; the three baselines | v1's 23 tests still pass; EV solves the 30-item instance in seconds |
| **M3 two-stage model** | `stochastic.py`: extensive form, λ = 0; SAA stability check (repeat with 5 samples at each of 50, 100, 200 and 400 scenarios and report the in-sample/out-of-sample gap); VSS and EVPI | Gap under 1% at the chosen scenario count; solve time under 5 minutes |
| **M4 CVaR** | λ sweep, frontier plot; share cap vs CVaR at equal expected cost | Frontier and comparison table in `docs/` |
| **M5 analysis** | Out-of-sample scorecard: expected cost, CVaR95, fill rate, spot spend; sensitivity on disruption odds, regional correlation, spot premium and lost margin; check of the $g_{ij}$ approximation | Each claim has a number and a chart |
| **M6 ship** | README v2, v2.0.0, career kit and website card | CI green, release notes |

## 4. Targets

- Out of sample, the stochastic policy beats the EV policy on expected total cost (VSS > 0), with the size and the
  reason reported. If VSS is near zero, that is the finding: say why.
- At equal expected cost, CVaR lowers the worst-5% cost more than a 50% share cap does. If not, report it.
- Every result in dollars per quarter and in fill rate (units delivered ÷ demand).

## 5. Out of scope (scope guard)

- Benders or L-shaped decomposition: the extensive form fits HiGHS at this size. Decomposition is the network-design
  breadth repo's story.
- Multi-period contracts, price uncertainty and supplier scoring models.
- Any ML on supplier data.

## 6. Open decisions for review

1. **Demand source:** engine quantiles for the top 30 CA items (recommended, connects the repos) or v1's synthetic
   products.
2. **Risk measure:** CVaR95 with a λ sweep (recommended), or a chance constraint on fill rate (harder to solve and
   to explain).
3. **Repo name:** keep `supplier-allocation-milp` (recommended: links stay valid, and the model is still a MILP), or
   rename to `risk-aware-sourcing`.

## Changes after M1

- **Lost sales cost the shelf price, not the margin.** The objective already pays for every unit bought, so
  charging only the margin for a lost unit would make losing a sale cheaper than buying it.
- **Leftover stock is credited.** Leftover units sell next quarter, so they earn a salvage value $v_j$ (90% of the
  cheapest contract price) less a quarter of holding. Without the credit the model would under-buy.
- **Quarterly spread comes from history, not from the engine.** The engine's 10-day spread scaled to 91 days covered
  only 33% of hold-out quarters at the 90% level. The level still comes from the engine; the spread comes from the
  quarter-ahead errors of a simple level forecast over the two history years. That covers 84% (see `data/README.md`).
- **Contract items are steady sellers without a recent DC outage.** The engine's level reads a DC-wide stock-out as
  low demand.

## Changes after M2

- **CVaR is taken on loss (−profit), not on cost.** See constraint (10) and `docs/v2-results.md`. A high-demand
  quarter costs more and earns more, so CVaR on cost would hedge against good quarters.
- **Contract items** use a stricter outage rule (a week under 10% of normal sales). See `docs/v2-results.md`.

## Changes after M3

- **N = 200 scenarios.** The out-of-sample cost stops improving there (`docs/v2-results.md`), and the solve takes
  about 36 s.
- **Two baselines' share caps** are untouched; the two-stage model runs without a cap. M4 compares a cap with CVaR.

## Changes after M4

- **Target 2 is met, for a different reason than expected.** At equal expected profit, CVaR gives better worst
  quarters than a share cap. It does so by contracting less for low-demand quarters, not by spreading suppliers.
- **The useful range is λ ≤ 0.5.** Heavier weights overfit the 10 tail scenarios of a 200-scenario sample.

## References

- Rockafellar, R. T. and Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk* 2(3).
- Birge, J. R. and Louveaux, F. (2011). *Introduction to Stochastic Programming*, 2nd ed., ch. 4 (VSS and EVPI).
- Vandeput, N. *Inventory Optimization: Models and Simulations* (IOMS), ch. 6 (lead-time variability) and ch. 9
  (demand distributions), via `iopt`.
- Kleywegt, Shapiro and Homem-de-Mello (2002). The sample average approximation method for stochastic discrete
  optimization. *SIAM J. Optim.* 12(2).
