"""Two-stage stochastic MILP, solved as one extensive form over a scenario sample (SAA).

First stage (signed now, before demand and deliveries are known): v1's tier, MOQ, capacity,
activation and quality constraints on the contracted quantities x_ijk, z_ijk, y_i.
Second stage (each scenario w): buy spot s_jw, lose u_jw, carry leftovers e_jw.
Names follow ``docs/v2-plan.md``; constraint numbers (2)-(10) refer to it.

    min  sum_i f_i y_i + sum g_ij x_ijk + (1 - lam) sum_w p_w Q_w
         + lam (eta + 1/(1 - gamma) sum_w p_w w_w)
    Q_w = sum c_ijk a_iw x_ijk + sum_j (cs_j s_jw + b_j u_jw + (h_j - salv_j) e_jw)
    (8)  sum_i a_iw X_ij + s_jw + u_jw - e_jw = d_jw
    (9)  s_jw <= spot cap_j
    (10) w_w >= Q_w - sum_j b_j d_jw - eta        (CVaR of loss = -profit; M4)

With lam = 0 this is the risk-neutral model of M3.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyomo.environ as pyo
from pyomo.opt import TerminationCondition

from supplier_allocation.model import tight_upper_bound
from supplier_allocation.scenarios import Scenarios
from supplier_allocation.suppliers import RiskInstance

GAMMA = 0.95


def build_two_stage(
    inst: RiskInstance,
    scen: Scenarios,
    lam: float = 0.0,
    gamma: float = GAMMA,
    alpha: float | None = None,
) -> pyo.ConcreteModel:
    """Extensive form. ``alpha`` adds v1's share cap (6) on contracted quantities."""
    b = inst.base
    if alpha is not None:
        from dataclasses import replace

        b = replace(b, alpha=alpha)
    m = pyo.ConcreteModel(name="two_stage_sourcing")
    sup_ix = {i: n for n, i in enumerate(b.suppliers)}
    itm_ix = {j: n for n, j in enumerate(b.products)}
    tiers_of = {(i, j): range(len(b.tiers[(i, j)])) for (i, j) in b.offers}
    suppliers_of = {j: b.suppliers_for(j) for j in b.products}

    m.I = pyo.Set(initialize=b.suppliers)
    m.J = pyo.Set(initialize=b.products)
    m.IJ = pyo.Set(initialize=b.offers, dimen=2)
    m.IJK = pyo.Set(
        initialize=[(i, j, k) for (i, j) in b.offers for k in tiers_of[(i, j)]], dimen=3
    )
    m.W = pyo.RangeSet(0, scen.n - 1)

    def price(i, j, k):
        return b.tiers[(i, j)][k].unit_price

    # First stage
    m.x = pyo.Var(m.IJK, domain=pyo.NonNegativeReals)
    m.z = pyo.Var(m.IJK, domain=pyo.Binary)
    m.y = pyo.Var(m.I, domain=pyo.Binary)
    # Second stage
    m.s = pyo.Var(m.J, m.W, domain=pyo.NonNegativeReals)
    m.u = pyo.Var(m.J, m.W, domain=pyo.NonNegativeReals)
    m.e = pyo.Var(m.J, m.W, domain=pyo.NonNegativeReals)
    # CVaR helpers
    m.eta = pyo.Var(domain=pyo.Reals)
    m.w = pyo.Var(m.W, domain=pyo.NonNegativeReals)

    def contracted(m, i, j):
        return sum(m.x[i, j, k] for k in tiers_of[(i, j)])

    # Upper bounds: contract at most beta x mean demand in total, so the tight big-M of v1
    # (min of tier max, capacity, alpha * beta * mean) still holds.
    m.tier_lower = pyo.Constraint(
        m.IJK, rule=lambda m, i, j, k: b.tiers[(i, j)][k].min_qty * m.z[i, j, k] <= m.x[i, j, k]
    )
    m.tier_upper = pyo.Constraint(
        m.IJK,
        rule=lambda m, i, j, k: m.x[i, j, k] <= tight_upper_bound(b, i, j, k) * m.z[i, j, k],
    )
    m.one_tier = pyo.Constraint(
        m.IJ, rule=lambda m, i, j: sum(m.z[i, j, k] for k in tiers_of[(i, j)]) <= 1
    )
    m.capacity = pyo.Constraint(
        m.IJ, rule=lambda m, i, j: contracted(m, i, j) <= b.capacity[(i, j)]
    )
    m.activation = pyo.Constraint(m.IJK, rule=lambda m, i, j, k: m.z[i, j, k] <= m.y[i])
    m.overbuy = pyo.Constraint(
        m.J,
        rule=lambda m, j: sum(contracted(m, i, j) for i in suppliers_of[j]) <= b.beta * b.demand[j],
    )
    m.quality = pyo.Constraint(
        m.J,
        rule=lambda m, j: (
            sum(b.defect_rate[i] * contracted(m, i, j) for i in suppliers_of[j])
            <= b.max_defect_rate[j] * sum(contracted(m, i, j) for i in suppliers_of[j])
        ),
    )
    if alpha is not None:
        m.share = pyo.Constraint(
            m.IJ,
            rule=lambda m, i, j: (
                contracted(m, i, j) <= alpha * sum(contracted(m, ii, j) for ii in suppliers_of[j])
            ),
        )

    a, d = scen.availability, scen.demand

    # (8) balance and (9) spot capacity
    m.balance = pyo.Constraint(
        m.J,
        m.W,
        rule=lambda m, j, w: (
            sum(a[w, sup_ix[i]] * contracted(m, i, j) for i in suppliers_of[j])
            + m.s[j, w]
            + m.u[j, w]
            - m.e[j, w]
            == d[w, itm_ix[j]]
        ),
    )
    m.spot_cap = pyo.Constraint(m.J, m.W, rule=lambda m, j, w: m.s[j, w] <= inst.spot_capacity[j])

    def scenario_cost(m, w):
        purchase = sum(a[w, sup_ix[i]] * price(i, j, k) * m.x[i, j, k] for (i, j, k) in m.IJK)
        recourse = sum(
            inst.spot_price[j] * m.s[j, w]
            + inst.price[j] * m.u[j, w]
            + (b.holding_cost[j] - inst.salvage[j]) * m.e[j, w]
            for j in m.J
        )
        return purchase + recourse

    m.Q = pyo.Expression(m.W, rule=scenario_cost)
    revenue = {
        w: float(d[w] @ np.array([inst.price[j] for j in b.products])) for w in range(scen.n)
    }
    # (10) CVaR on loss = Q_w - demand revenue_w (= -profit; first-stage costs are the same in
    # every scenario, so they sit outside)
    m.cvar_cut = pyo.Constraint(m.W, rule=lambda m, w: m.w[w] >= m.Q[w] - revenue[w] - m.eta)

    m.first_stage = pyo.Expression(
        expr=sum(b.fixed_cost[i] * m.y[i] for i in m.I)
        + sum(b.unit_extra.get((i, j), 0.0) * m.x[i, j, k] for (i, j, k) in m.IJK)
    )
    p = scen.prob
    m.expected_Q = pyo.Expression(expr=sum(p[w] * m.Q[w] for w in m.W))
    m.cvar = pyo.Expression(expr=m.eta + sum(p[w] * m.w[w] for w in m.W) / (1 - gamma))
    if lam == 0:
        m.obj = pyo.Objective(expr=m.first_stage + m.expected_Q, sense=pyo.minimize)
        m.eta.fix(0.0)
        m.w.fix(0.0)
        m.cvar_cut.deactivate()
    else:
        m.obj = pyo.Objective(
            expr=m.first_stage + (1 - lam) * m.expected_Q + lam * m.cvar, sense=pyo.minimize
        )
    return m


@dataclass
class TwoStageResult:
    status: str
    objective: float | None  # in-sample: first stage + expected second-stage cost (lam = 0)
    allocation: pd.DataFrame  # supplier, product, tier, qty, unit_price
    suppliers_used: list[str]
    solve_seconds: float
    mip_gap: float | None
    model_objective: float | None = None  # the objective minimised (lam-weighted with CVaR)
    build_seconds: float = 0.0  # Pyomo model build, which grows with the scenario count


def solve_two_stage(
    inst: RiskInstance,
    scen: Scenarios,
    lam: float = 0.0,
    gamma: float = GAMMA,
    alpha: float | None = None,
    time_limit: float = 300.0,
    mip_gap: float = 1e-3,
) -> TwoStageResult:
    """Build and solve with HiGHS."""
    t_build = time.perf_counter()
    m = build_two_stage(inst, scen, lam, gamma, alpha)
    build_seconds = time.perf_counter() - t_build
    opt = pyo.SolverFactory("appsi_highs")
    opt.config.time_limit = time_limit
    opt.config.mip_gap = mip_gap
    start = time.perf_counter()
    res = opt.solve(m, load_solutions=False)
    seconds = time.perf_counter() - start
    term = res.solver.termination_condition
    cols = ["supplier", "product", "tier", "qty", "unit_price"]
    if term not in (TerminationCondition.optimal, TerminationCondition.maxTimeLimit) or not len(
        res.solution
    ):
        return TwoStageResult(
            str(term), None, pd.DataFrame(columns=cols), [], seconds, None, None, build_seconds
        )
    m.solutions.load_from(res)
    rows = [
        {
            "supplier": i,
            "product": j,
            "tier": k + 1,
            "qty": pyo.value(m.x[i, j, k]),
            "unit_price": inst.base.tiers[(i, j)][k].unit_price,
        }
        for (i, j, k) in m.IJK
        if pyo.value(m.x[i, j, k]) > 1e-6
    ]
    bound = res.problem.lower_bound
    obj = pyo.value(m.obj)
    gap = (
        abs(obj - bound) / max(1.0, abs(obj)) if bound is not None and np.isfinite(bound) else None
    )
    return TwoStageResult(
        status=str(term),
        objective=pyo.value(m.first_stage + m.expected_Q),
        allocation=pd.DataFrame(rows, columns=cols),
        suppliers_used=[i for i in m.I if pyo.value(m.y[i]) > 0.5],
        solve_seconds=seconds,
        mip_gap=gap,
        model_objective=obj,
        build_seconds=build_seconds,
    )
