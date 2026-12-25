# M7: Benders decomposition by scenario

`python -m supplier_allocation.benders_study` (about an hour) → `results/benders_scaling.csv`,
`docs/figures/benders_scaling.png`. Code: `src/supplier_allocation/benders.py`.

## Why

M3 picked N = 200 scenarios because the extensive form (one copy of the second stage per scenario) took 36 s there
and 95 s at N = 400. M4 then hit the limit of that choice: the 5% CVaR tail of 200 scenarios is only 10 scenarios,
and above λ = 0.5 the model overfits them. The README listed "decomposition (Benders / L-shaped)" as the fix. This
milestone builds it and tests, honestly, whether it beats the full MILP as N grows.

## Does the model suit Benders?

Benders needs the problem to split into a first stage with the hard (integer) decisions and a second stage whose
cost is a convex function of them, with a dual that gives valid cuts. Checked point by point:

| Requirement | This model | Consequence |
| --- | --- | --- |
| Integers only in the first stage | Tiers $z_{ijk}$ and suppliers $y_i$ are first stage; spot $s$, lost $u$, leftover $e$ are continuous | LP duality applies to the second stage |
| Complete recourse | Lost sales absorb any shortfall and leftovers any excess, so every contract is feasible in every scenario | No feasibility cuts, only optimality cuts |
| Convex recourse | Per item and scenario the cost of delivered units $D$ is piecewise linear with slopes $-b_j < -c^s_j < h_j - v_j$ (spot is cheaper than a lost sale; salvage is below the spot price) | The slope is a valid subgradient; the code checks $c^s_j < b_j$ |
| Separable second stage | Each (item, scenario) pair is its own one-row LP once the contract is fixed | Subproblems need no LP solver |

So the model is a textbook fit: **an integer master and continuous, complete, separable recourse.** No fallback
(Lagrangian decomposition, progressive hedging) was needed.

**The subproblem in closed form.** Given contracted quantities $X_{ij}$, scenario ω delivers
$D_{j\omega} = \sum_i a_{i\omega} X_{ij}$ of item $j$. The optimal recourse is: buy spot up to its cap, lose the rest,
carry any excess. The dual of the balance row (8) is the slope of that cost at $D_{j\omega}$:

```math
\pi_{j\omega} = \begin{cases} -b_j & d_{j\omega} - D_{j\omega} > \bar s_j \\ -c^s_j & 0 < d_{j\omega} - D_{j\omega} \le \bar s_j \\ h_j - v_j & D_{j\omega} \ge d_{j\omega} \end{cases}
\qquad \frac{\partial r_{j\omega}}{\partial X_{ij}} = a_{i\omega}\, \pi_{j\omega}
```

`evaluate_recourse` computes every $r_{j\omega}$ and $\pi_{j\omega}$ for all scenarios in one NumPy pass. A test
checks it against the existing scorer in `evaluate.py`, and another checks the subgradient inequality on random
contracts.

## Decomposition

**Master** (MILP, HiGHS through `highspy`): v1's constraints (2)–(7) on $x, z, y$, aggregate columns
$X_{ij} = \sum_k x_{ijk}$ and spend $P_{ij} = \sum_k c_{ijk} x_{ijk}$, the VaR level η, and cut variables:

```math
\min \sum_i f_i y_i + \sum_{ij} g_{ij} X_{ij} + (1-\lambda)\sum_{ij} \bar a_i P_{ij} + \lambda \eta + \sum_{g,j} \theta_{gj} + \sum_\omega \phi_\omega
```

The expected purchase cost is linear in $P$ ($\bar a_i$ is supplier $i$'s mean delivered share), so it stays exact in
the master; only the recourse and the CVaR term are approximated.

**Cuts on the expected recourse, one per item.** The expected recourse is a sum over items, and item $j$'s part depends
only on that item's 3 to 6 offers. So each item gets its own $\theta_{gj}$ (for a group $g$ of scenarios; one group by
default):

```math
\theta_{gj} \ge (1-\lambda) \sum_{\omega \in g} p_\omega \Big( r_{j\omega}(\hat X) + \sum_i a_{i\omega}\, \pi_{j\omega} (X_{ij} - \hat X_{ij}) \Big)
```

**Cuts on CVaR, one per scenario.** With η in the master, $\phi_\omega \ge \frac{\lambda}{1-\gamma} p_\omega
\max(0, L_\omega - \eta)$ is convex in $(X, P, \eta)$, where $L_\omega = \sum_i a_{i\omega} P_{i\cdot} + \sum_j
r_{j\omega} - \text{revenue}_\omega$ is the scenario loss (−profit), as in constraint (10). A cut is its linearisation
at the master point. Items cannot be split here, because the max couples them within a scenario.

**Explicit tail (partial decomposition).** Scenarios that land in the loss tail are written into the master in full
(their $s, u, e$ and balance rows, about 90 columns each) instead of being cut, up to 3 times the tail size. The CVaR
term is then exact for the scenarios that decide it (Crainic et al. 2021).

**Valid bounds.** η lies between the smallest and largest loss any contract can produce, and each $\theta_{gj}$ is at
least its group's recourse at the most favourable delivered quantity. These bounds cut off nothing but keep the
first master LP bounded.

## Algorithm

1. **LP phase.** Relax $z, y$ and cut the master LP until its bounds meet (10–20 rounds, well under a second). Every
   cut stays valid for the MILP (McDaniel and Devine 1977).
2. **MILP master.** Solve it to a 0.05% gap, warm-started with the best contract so far (with exact θ, φ, η so the
   start satisfies every cut). Its dual bound is a valid lower bound on the true problem. Its solution is scored
   exactly; the best score is the upper bound.
3. **Fixed-pattern LP loop.** Fix the master's tier and supplier pattern and cut the LP over quantities alone. This
   finds the best contract for that pattern (a better upper bound) and adds many cuts near it, cheaply, so the next
   MILP solve is better informed.
4. Stop when (upper − lower) / upper ≤ 0.1%, the same gap the extensive form stops at.

## Design choices that were tried and dropped

The first version was the classic L-shaped method, and it did not work here. These numbers are from N = 50,
risk-neutral, where the extensive form takes 8 s:

| Version | Result |
| --- | --- |
| One aggregated cut on all scenarios, cut on tier variables $x_{ijk}$ | 0.43% gap after 600 s. The LP phase needed 360 rounds, and each MILP master took 10–20 s with hundreds of dense cuts |
| 10 or 50 scenario groups | Fewer LP rounds (51, 17), but the MILP master still took 20–35 s and the gap stayed at 0.37–0.47% after 120 s |
| + fixed-pattern LP loop | Upper bound within 0.05% of optimal quickly, but the lower bound stalled at 0.5% |
| + delete slack cuts before each MILP | Worse: cuts slack at one pattern were needed at the next, so it took 106 MILP rounds |
| **Cuts per item** (current) | **Optimal in 13 s: 14 LP rounds, 3 MILP rounds** |

Cutting per item was the change that mattered. A single cut forces the master to learn 30 separate piecewise-linear
item costs through one aggregate function, and a dense cut over 157 offers. A cut per item touches 3–6 columns and
captures that item's cost curve directly. The lesson for an interview: **disaggregate along the structure the
subproblem really has**, here items rather than scenarios.

## Why Python and not C++

The subproblems have a closed form, so "solving" all of them is one vectorised NumPy pass. The time goes to HiGHS
solving the master, which is already C++. The study measures the split: pricing scenarios and building cuts took at
most 0.33 s in any run, under 0.1% of it (`cut_seconds` vs `master_seconds` in the CSV). Porting the
loop to C++ would save that 0.1% and split the repo across two languages. C++ depth lives in the
[lot-sizing engine](https://github.com/arshdeepdandiala/capacitated-lot-sizing) and the routing and network-design repos,
where the hot loop is the algorithm itself.

## Results

Both methods solve the same sample (seed `1000 × N`, the M3 samples for N ≤ 400) to a 0.1% gap with a 900 s limit.
Every solution is re-scored with the same exact objective. "Objective" is the in-sample value the model minimises.

![Benders vs extensive form solve time](figures/benders_scaling.png)

**Risk-neutral (λ = 0)**

| Scenarios N | Extensive form | Benders | Speed-up | Objective, extensive form | Objective, Benders | Benders rounds (LP + MILP) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 17 s | 11 s | 1.6× | $291,874 | $291,929 | 17 + 3 |
| 200 | 34 s | 8 s | 4.2× | $279,309 | $279,213 | 17 + 2 |
| 400 | 65 s | 6 s | 11× | $281,280 | $281,276 | 17 + 2 |
| 800 | 182 s | 21 s | 8.8× | $280,607 | $280,574 | 15 + 4 |
| 1,600 | 419 s | 10 s | **42×** | $286,049 | $285,992 | 15 + 3 |
| 3,200 | not run | 10 s | | | $282,483 | 16 + 3 |
| 6,400 | not run | 12 s | | | $282,202 | 16 + 3 |

**CVaR, λ = 0.25**

| Scenarios N | Extensive form | Benders | Speed-up | Objective, extensive form | Objective, Benders | Benders gap at stop |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 37 s | 81 s | 0.46× | $201,179 | $201,108 | 0.05% |
| 200 | 40 s | 70 s | 0.56× | $193,410 | $193,314 | 0.05% |
| 400 | 106 s | 105 s | 1.0× | $194,726 | $194,728 | 0.05% |
| 800 | 476 s | 229 s | **2.1×** | $194,276 | $194,242 | 0.09% |
| 1,600 | 1,167 s | 900 s (limit) | ≥ 1.3× | $198,664 | $198,554 | 0.10% |
| 3,200 | not run | 900 s (limit) | | | $195,772 | 0.33% |

At N = 1,600 HiGHS ran the extensive form past its 900 s limit and stopped at 1,167 s. Benders stopped at the limit
with a 0.10% gap (the target is 0.10%) and a contract $110 cheaper than the extensive form's.

**Findings**

1. **Risk-neutral: Benders time does not grow with N.** It stays at 6–21 s from 100 to 6,400 scenarios, while the
   extensive form grows about 25× from 100 to 1,600. At 1,600 scenarios Benders is 42× faster, at the same or a
   better objective, with a lower bound that proves it is within 0.1% of optimal. The number of rounds hardly
   changes with N, and pricing every scenario is one NumPy pass, so N only adds milliseconds.
2. **CVaR: Benders loses below 400 scenarios and wins above it, by 2× at 800.** The honest result. CVaR couples the
   items in each scenario, so its cuts cannot be split by item: one dense cut per scenario, plus tail scenarios
   written into the master. The master MILP grows with N, and each solve takes tens of seconds to two minutes instead of a few seconds. The
   extensive form still grows faster, so the lines cross at about 400.
3. **The time is all in the master.** Pricing scenarios and building cuts takes at most 0.33 s of a run (under 0.1%).
   This is what decided Python over C++ (see above).
4. **More scenarios barely change the risk-neutral answer.** Out-of-sample profit stays within $107.6–108.0K from
   N = 100 to 6,400, which agrees with M3's choice of N = 200 for the expectation.

**Does a bigger sample fix M4's overfitting?** M4 found that above λ = 0.5 the frontier turns back: with 200
scenarios the 5% tail is 10 scenarios, and a heavy CVaR weight fits them rather than the real tail. Benders makes
N = 800 (a 40-scenario tail) practical, so the two heavy weights were re-solved (`--tail`, 900 s limit each) and
scored on the same 10,000 out-of-sample quarters:

| CVaR weight | N | Expected profit | Worst-5% profit | Fill rate | Gap at stop |
| --- | ---: | ---: | ---: | ---: | ---: |
| λ = 0.5 | 200 (M4, extensive form) | $106.1K | $67.0K | 90.6% | 0.1% |
| λ = 0.5 | 800 (Benders) | **$106.7K** | $67.1K | 90.9% | 0.11% |
| λ = 0.9 | 200 (M4, extensive form) | $100.5K | $66.4K | 89.0% | 0.1% |
| λ = 0.9 | 800 (Benders) | $98.0K | **$68.3K** | 88.3% | $572 (not converged) |

5. **With 4× the scenarios the frontier no longer turns back.** At N = 200, raising λ from 0.5 to 0.9 *lowered* the
   worst-quarter profit ($67.0K → $66.4K), the sign of overfitting. At N = 800 it raises it ($67.1K → $68.3K), at a
   steep price in expected profit ($8.7K). At λ = 0.5 the larger sample gives $0.5K more expected profit for the same
   tail. Caveat: the λ = 0.9 run stopped at the time limit with a $572 gap, so its numbers are a good contract,
   not a proven optimum.
6. **What this means for the recommendation.** λ = 0.1–0.25 stays the default. For a buyer who really wants to
   protect the worst quarters, a heavy weight now does what it says, provided it is solved on 800+ scenarios, which
   needs Benders.


## Limitations

- **The master MILP is re-solved from scratch each round.** HiGHS has no lazy-constraint callback, so true
  branch-and-Benders-cut (adding cuts inside one branch-and-bound tree) is not possible. With Gurobi or CPLEX
  callbacks the same cut code would be used inside the tree, which usually removes most of the master time.
- **The CVaR master is heavier.** Its cuts are dense (all offers, spend and η) and one per scenario, and the explicit
  tail adds about 90 columns per tail scenario.
- **Timings are from a 4-core cloud container**, with HiGHS free to use its threads in both methods. Absolute seconds
  will differ on a laptop; the ratios are the result.
- **Both methods stop at a 0.1% gap**, so their objectives can differ by up to about 0.2%. The tests check they agree
  to 1e-5 on small instances solved to optimality.

## Questions an interviewer may ask

- *Why not progressive hedging?* PH is for problems where the second stage has integers or no useful dual. Here the
  recourse is continuous and complete, so Benders gives exact bounds and a certificate of optimality; PH would give
  neither for a MILP.
- *Why put η in the master instead of in the subproblem?* CVaR's η couples all scenarios. In the master it is one
  variable, and each scenario's tail term becomes a convex function of $(X, P, \eta)$ that can be cut exactly.
- *Single cut or multi-cut?* Neither by scenario: by item for the expectation, by scenario for CVaR. The table above
  shows why.
- *How do you know the answer is right?* The tests solve small instances both ways to optimality and compare
  objectives; the study re-scores every solution with the same exact function, and Benders reports a lower bound
  that never exceeds the extensive form's objective.

## References

- Van Slyke, R. and Wets, R. (1969). L-shaped linear programs with applications to optimal control and stochastic
  programming. *SIAM Journal on Applied Mathematics* 17(4).
- Birge, J. R. and Louveaux, F. (1988). A multicut algorithm for two-stage stochastic linear programs. *European
  Journal of Operational Research* 34(3).
- McDaniel, D. and Devine, M. (1977). A modified Benders' partitioning algorithm for mixed integer programming.
  *Management Science* 24(3).
- Crainic, T. G., Hewitt, M., Maggioni, F. and Rei, W. (2021). Partial Benders decomposition: general methodology
  and application to stochastic network design. *Transportation Science* 55(2).
- Noyan, N. (2012). Risk-averse two-stage stochastic programming with an application to disaster management.
  *Computers & Operations Research* 39(3).
- Rahmaniani, R., Crainic, T. G., Gendreau, M. and Rei, W. (2017). The Benders decomposition algorithm: a literature
  review. *European Journal of Operational Research* 259(3).
