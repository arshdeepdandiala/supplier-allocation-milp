"""Pyomo model. Set, parameter and variable names match the README formulation.

Constraint numbers in the comments, (1) to (7), refer to the README.
"""

from __future__ import annotations

import pyomo.environ as pyo

from supplier_allocation.data import Instance


def tight_upper_bound(inst: Instance, i: str, j: str, k: int) -> float:
    """U-tilde_ijk: the smallest upper bound on x_ijk the other constraints already imply.

    Using it as the big-M in (2), instead of an arbitrary large number, tightens the
    LP relaxation without cutting off any feasible solution.
    """
    tier = inst.tiers[(i, j)][k]
    return min(tier.max_qty, inst.capacity[(i, j)], inst.alpha * inst.beta * inst.demand[j])


def build_model(inst: Instance) -> pyo.ConcreteModel:
    """Build the supplier allocation MILP for one instance."""
    m = pyo.ConcreteModel(name="supplier_allocation")

    # Sets
    m.I = pyo.Set(initialize=inst.suppliers)
    m.J = pyo.Set(initialize=inst.products)
    m.IJ = pyo.Set(initialize=inst.offers, dimen=2)
    m.IJK = pyo.Set(
        initialize=[(i, j, k) for (i, j) in inst.offers for k in range(len(inst.tiers[(i, j)]))],
        dimen=3,
    )

    # Parameters
    m.d = pyo.Param(m.J, initialize=inst.demand)
    m.h = pyo.Param(m.J, initialize=inst.holding_cost)
    m.qbar = pyo.Param(m.J, initialize=inst.max_defect_rate)
    m.f = pyo.Param(m.I, initialize=inst.fixed_cost)
    m.q = pyo.Param(m.I, initialize=inst.defect_rate)
    m.cap = pyo.Param(m.IJ, initialize=inst.capacity)
    m.c = pyo.Param(m.IJK, initialize=lambda m, i, j, k: inst.tiers[(i, j)][k].unit_price)
    m.L = pyo.Param(m.IJK, initialize=lambda m, i, j, k: inst.tiers[(i, j)][k].min_qty)
    m.U = pyo.Param(m.IJK, initialize=lambda m, i, j, k: tight_upper_bound(inst, i, j, k))
    m.alpha = pyo.Param(initialize=inst.alpha)
    m.beta = pyo.Param(initialize=inst.beta)

    # Decision variables
    m.x = pyo.Var(m.IJK, domain=pyo.NonNegativeReals)  # units bought per tier
    m.z = pyo.Var(m.IJK, domain=pyo.Binary)  # 1 if the order falls in tier k
    m.y = pyo.Var(m.I, domain=pyo.Binary)  # 1 if supplier i is used
    m.e = pyo.Var(m.J, domain=pyo.NonNegativeReals)  # units bought beyond demand

    # Index maps, built once. Scanning every (i, j, k) key inside each constraint made the
    # build quadratic in the number of offers (fine for v1's 21 offers, slow for v2's 157).
    tiers_of = {(i, j): range(len(inst.tiers[(i, j)])) for (i, j) in inst.offers}
    suppliers_of = {j: inst.suppliers_for(j) for j in inst.products}

    def bought(m, i, j):
        """Total units of product j from supplier i, over all tiers."""
        return sum(m.x[i, j, k] for k in tiers_of[(i, j)])

    def total_bought(m, j):
        return m.d[j] + m.e[j]

    m.purchase_cost = pyo.Expression(expr=sum(m.c[key] * m.x[key] for key in m.IJK))
    # v2: g_ij, the safety-stock cost of a unit sourced from supplier i (zero in v1)
    m.lead_time_cost = pyo.Expression(
        expr=sum(inst.unit_extra.get((i, j), 0.0) * m.x[i, j, k] for (i, j, k) in m.IJK)
    )
    m.fixed_cost = pyo.Expression(expr=sum(m.f[i] * m.y[i] for i in m.I))
    m.holding_cost = pyo.Expression(expr=sum(m.h[j] * m.e[j] for j in m.J))
    m.obj = pyo.Objective(
        expr=m.purchase_cost + m.lead_time_cost + m.fixed_cost + m.holding_cost,
        sense=pyo.minimize,
    )

    # (1) Demand: buy demand plus any deliberate excess
    m.demand = pyo.Constraint(
        m.J,
        rule=lambda m, j: sum(bought(m, i, j) for i in suppliers_of[j]) == total_bought(m, j),
    )
    # (1b) Over-buy limit
    m.overbuy = pyo.Constraint(m.J, rule=lambda m, j: m.e[j] <= (m.beta - 1) * m.d[j])
    # (2) Tier bounds: x is zero unless its tier is chosen, then within [L, U-tilde]
    m.tier_lower = pyo.Constraint(m.IJK, rule=lambda m, *key: m.L[key] * m.z[key] <= m.x[key])
    m.tier_upper = pyo.Constraint(m.IJK, rule=lambda m, *key: m.x[key] <= m.U[key] * m.z[key])
    # (3) One tier per supplier-product order
    m.one_tier = pyo.Constraint(
        m.IJ,
        rule=lambda m, i, j: sum(m.z[i, j, k] for k in tiers_of[(i, j)]) <= 1,
    )
    # (4) Capacity
    m.capacity = pyo.Constraint(m.IJ, rule=lambda m, i, j: bought(m, i, j) <= m.cap[i, j])
    # (5) Supplier activation, disaggregated per tier for a tighter relaxation
    m.activation = pyo.Constraint(m.IJK, rule=lambda m, i, j, k: m.z[i, j, k] <= m.y[i])
    # (6) Diversification: no supplier above alpha of a product's purchase
    m.diversification = pyo.Constraint(
        m.IJ, rule=lambda m, i, j: bought(m, i, j) <= m.alpha * total_bought(m, j)
    )
    # (7) Quality: purchase-weighted defect rate within the product's target
    m.quality = pyo.Constraint(
        m.J,
        rule=lambda m, j: (
            sum(m.q[i] * bought(m, i, j) for i in suppliers_of[j]) <= m.qbar[j] * total_bought(m, j)
        ),
    )
    return m
