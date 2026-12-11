# supplier-allocation-milp

[![CI](https://github.com/arshdeepdandiala/supplier-allocation-milp/actions/workflows/ci.yml/badge.svg)](https://github.com/arshdeepdandiala/supplier-allocation-milp/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Order allocation across suppliers with quantity discounts, capacity and risk limits, formulated as a mixed-integer program.

> **v2 in progress:** risk-aware sourcing with uncertain demand and supplier disruptions, a two-stage stochastic
> MILP with CVaR. See the [v2 plan](docs/v2-plan.md) and [results so far](docs/v2-results.md).

## 1. Business problem

A mid-size industrial distributor buys several product families from a pool of approved suppliers each purchasing cycle. Suppliers offer all-units quantity discounts (a bigger order lowers the price of every unit), but each has limited capacity, a minimum order quantity, a fixed cost to place and manage an order, and a different defect rate. Buyers today send most volume to whoever quotes the lowest unit price, which leaves money on the table at the discount breaks and concentrates risk in one supplier.

**Question:** how much of each product should we order from each supplier to minimize total purchasing cost, while meeting demand, staying within supplier capacity, keeping average quality acceptable, and never relying on one supplier for more than a set share of any product?

## 2. Mathematical formulation

Single purchasing cycle, deterministic demand. One mixed-integer linear program.

### Sets

| Symbol | Meaning |
| --- | --- |
| $I$ | suppliers, indexed by $i$ |
| $J$ | products, indexed by $j$ |
| $K_{ij}$ | price tiers that supplier $i$ offers for product $j$, indexed by $k$ |

### Parameters

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $d_j$ | demand for product $j$ this cycle | units |
| $c_{ijk}$ | unit price of product $j$ from supplier $i$ in tier $k$ | \$/unit |
| $L_{ijk}, U_{ijk}$ | lower and upper order quantity of tier $k$ (the first tier's $L$ is the minimum order quantity) | units |
| $\mathit{cap}_{ij}$ | capacity of supplier $i$ for product $j$ | units |
| $f_i$ | fixed cost of using supplier $i$ this cycle (ordering, freight minimum, admin) | \$ |
| $q_i$ | defect rate of supplier $i$ | fraction |
| $\bar{q}_j$ | maximum allowed average defect rate for product $j$ | fraction |
| $h_j$ | cost of holding one unit of product $j$ bought beyond demand until it is used | \$/unit |
| $\beta$ | maximum purchase as a multiple of demand, e.g. 1.25 | ratio |
| $\alpha$ | maximum share of any product's purchase from one supplier | fraction |

### Decision variables

| Symbol | Meaning |
| --- | --- |
| $x_{ijk} \ge 0$ | units of product $j$ bought from supplier $i$ at tier $k$ |
| $z_{ijk} \in \{0,1\}$ | 1 if the order of product $j$ to supplier $i$ falls in tier $k$ |
| $y_i \in \{0,1\}$ | 1 if supplier $i$ receives any order this cycle |
| $e_j \ge 0$ | units of product $j$ bought beyond demand (over-buying to reach a cheaper tier) |

### Objective

Minimize purchase cost, fixed supplier costs, and the holding cost of any over-buying:

```math
\min \; \sum_{i \in I} \sum_{j \in J} \sum_{k \in K_{ij}} c_{ijk}\, x_{ijk} \;+\; \sum_{i \in I} f_i\, y_i \;+\; \sum_{j \in J} h_j\, e_j
```

### Constraints

```math
\begin{aligned}
&\text{(1) Demand} && \textstyle\sum_{i}\sum_{k} x_{ijk} = d_j + e_j && \forall j \\
&\text{(1b) Over-buy limit} && e_j \le (\beta - 1)\, d_j && \forall j \\
&\text{(2) Tier bounds} && L_{ijk}\, z_{ijk} \le x_{ijk} \le \tilde{U}_{ijk}\, z_{ijk} && \forall i,j,k \\
&\text{(3) One tier per order} && \textstyle\sum_{k} z_{ijk} \le 1 && \forall i,j \\
&\text{(4) Capacity} && \textstyle\sum_{k} x_{ijk} \le \mathit{cap}_{ij} && \forall i,j \\
&\text{(5) Supplier activation} && z_{ijk} \le y_i && \forall i,j,k \\
&\text{(6) Diversification} && \textstyle\sum_{k} x_{ijk} \le \alpha\, (d_j + e_j) && \forall i,j \\
&\text{(7) Quality} && \textstyle\sum_{i}\sum_{k} q_i\, x_{ijk} \le \bar{q}_j\, (d_j + e_j) && \forall j
\end{aligned}
```

where $\tilde{U}_{ijk} = \min(U_{ijk},\ \mathit{cap}_{ij},\ \alpha \beta d_j)$, the most any one supplier can be asked for.

### Modelling choices

- **All-units discounts as a multiple-choice model.** Each order picks at most one tier (3), and the tier's binary switches its quantity range on (2). Because the price applies to every unit, cost stays linear in $x_{ijk}$ once the tier is fixed.
- **Tight big-M.** The upper bound in (2) plays the role of big-M. Using $\tilde{U}_{ijk}$, the smallest bound the other constraints already imply, instead of an arbitrary large number gives a tighter LP relaxation, so branch-and-bound proves optimality faster.
- **Disaggregated activation.** (5) links each tier binary to $y_i$ one by one rather than through a single $\sum x \le M y_i$ constraint. It adds rows but gives a much stronger relaxation, which is the usual trade-off in facility-location-style models.
- **Minimum order quantity for free.** The first tier's lower bound $L_{ij1}$ is the MOQ, so (2) and (3) together say "order nothing, or at least the MOQ" without an extra constraint.
- **Over-buying to reach a tier.** With all-units discounts, buying 1,000 units at a lower price can cost less than 950 at a higher one. The excess $e_j$ makes that trade-off visible: it is worth it only while the price saving beats the holding cost $h_j e_j$, and $\beta$ stops the model stockpiling. Shortages and backorders are out of scope.
- **Linear shares and quality.** (6) and (7) are ratios to the total purchase $d_j + e_j$, multiplied through so they stay linear even though $e_j$ is a variable.
- **One share cap.** A single $\alpha$ for all products keeps the data simple; the sensitivity analysis sweeps it from 1.0 down to 0.4 to show the price of diversification. Per-product caps are a one-line change ($\alpha \to \alpha_j$).

### Baseline (current practice)

For each product, rank suppliers by their lowest-tier unit price and fill demand from the cheapest one until its capacity runs out, then the next. The baseline buys exactly the demand and ignores fixed costs, discount breaks, the share cap and quality. It is scored with the same cost function, and its constraint violations are reported.

### Symbols in code

| Formulation | Code (`model.py`) |
| --- | --- |
| $I, J, K_{ij}$ | `m.I`, `m.J`, `m.IJK` |
| $x_{ijk}, z_{ijk}, y_i$ | `m.x[i, j, k]`, `m.z[i, j, k]`, `m.y[i]` |
| $e_j$ | `m.e[j]` |
| $d_j, c_{ijk}, f_i, h_j$ | `m.d[j]`, `m.c[i, j, k]`, `m.f[i]`, `m.h[j]` |
| $\alpha, \beta$ | `m.alpha`, `m.beta` |

## 3. Approach and solver choice

- **Pyomo + HiGHS.** Pyomo keeps the model readable and solver-neutral; HiGHS is a free, fast MILP solver that ships as a pip package, so CI needs no licence. Switching to Gurobi is one argument: `solve(inst, solver="gurobi")`.
- **Size.** The base instance (6 suppliers, 4 products, 21 supplier-product offers, 3 price tiers) has 60 binary variables and solves to proven optimality in under 0.1 s. The tight big-M and disaggregated activation constraints keep the LP relaxation strong, which is what keeps branch-and-bound short.
- **Two baselines.** *Cheapest first* is what a buyer does with no rules: fill demand from the lowest list price. *Careful buyer* follows the rules by hand: it only uses suppliers whose own defect rate meets the target, buys cheapest first, and stops each supplier at the share cap. Both are scored by the same function (`evaluate_allocation`) as the MILP.

## 4. Results

![Policy comparison](docs/figures/policy_comparison.png)

| Policy | Total cost | Suppliers used | Rules broken |
| --- | ---: | ---: | ---: |
| Cheapest first | $621,308 | 2 | 8 (share cap and quality on every product) |
| Careful buyer | $708,465 | 2 | 0 |
| **MILP** | **$663,159** | 4 | 0 |

- **The MILP saves $45,306 (6.4%) against a rule-following buyer.** It gets there by blending: it buys part of each product from S5, the cheapest but lowest-quality supplier, and balances it with high-quality volume so the *average* defect rate stays at 3%. The careful buyer cannot do that by hand, so it drops S5 entirely.
- **Cheapest first is cheaper, but only because it breaks the rules.** Putting 62% to 70% of every product on S5 gives a 4% defect rate against a 3% target.
- It also uses the discount breaks the baselines ignore. Several orders sit right on a limit: S2's 800 units of P1 is exactly where its second price tier starts. It pays $3,100 more in fixed costs than the careful buyer to use four suppliers instead of two.

## 5. Sensitivity analysis

![Share cap sweep](docs/figures/share_cap_sweep.png)

**Share cap (price of diversification).** Tightening the cap from 100% to 60% costs the MILP only $2,656 (0.4%). Below 60% it gets expensive: a 40% cap costs $24,414 (3.7%) more than no cap. The MILP's advantage over the careful buyer grows as the cap tightens, from $45k to $56k.

**Quality target (price of quality).**

| Max average defect rate | MILP cost | Change vs 3% target |
| --- | ---: | ---: |
| 2.5% | $682,233 | +$19,074 |
| 3.0% (base) | $663,159 | |
| 3.5% | $642,051 | -$21,108 |
| 4.0% | $626,085 | -$37,074 |
| 5.0% | $626,085 | -$37,074 |

Each half point of quality target is worth roughly $20k on this instance; above 4% the target stops binding. A 2% target is infeasible: no mix of the offered suppliers averages that low.

All numbers are regenerated by `python -m supplier_allocation.analysis` (CSV files in `results/`).

## 6. Limitations and next steps

- **Average quality, not lot quality.** Constraint (7) caps the *average* defect rate. If each lot must meet the spec on its own, the blending gain shrinks. A buyer should decide which rule matches the contract.
- **One cycle, known demand.** No lead times, no demand uncertainty, no inventory carried between cycles. A multi-period or two-stage stochastic version is the natural extension.
- **Synthetic data.** The generator (see `data/README.md`) ties lower prices to worse quality on purpose. The size of the saving depends on that trade-off.
- **Excess units get no salvage credit.** Over-buying is charged full price plus holding cost, which is conservative (it did not pay off on the base instance).
- **Next steps:** lot-level quality, supplier lead-time and on-time-delivery scores, and a small Streamlit page to change the share cap and quality target interactively.

## 7. How to run

```bash
git clone https://github.com/arshdeepdandiala/supplier-allocation-milp
cd supplier-allocation-milp
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m supplier_allocation.analysis               # solve, compare, write results/ and charts
```

`pytest` runs the 23 tests, including small instances whose optimum is worked out by hand in the test comments.
