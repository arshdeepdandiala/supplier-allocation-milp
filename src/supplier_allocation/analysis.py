"""Score any allocation with the same cost function and constraint checks.

Both the baseline and the MILP solution go through `evaluate_allocation`, so their
numbers are directly comparable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from supplier_allocation.data import Instance, tier_for_quantity

TOL = 1e-6


@dataclass
class Evaluation:
    """Cost breakdown and any broken constraints for one allocation."""

    purchase_cost: float
    fixed_cost: float
    holding_cost: float
    violations: list[str] = field(default_factory=list)

    @property
    def total_cost(self) -> float:
        return self.purchase_cost + self.fixed_cost + self.holding_cost

    @property
    def feasible(self) -> bool:
        return not self.violations


def evaluate_allocation(inst: Instance, alloc: pd.DataFrame) -> Evaluation:
    """Score an allocation with columns `supplier`, `product`, `qty`.

    Rows with zero quantity are ignored. Each order pays the all-units price of the
    tier its quantity falls in, as in the README objective.
    """
    alloc = alloc[alloc["qty"] > TOL]
    violations: list[str] = []
    purchase = 0.0
    for row in alloc.itertuples():
        key = (row.supplier, row.product)
        if key not in inst.tiers:
            violations.append(f"{row.supplier} does not offer {row.product}")
            continue
        tier = tier_for_quantity(inst.tiers[key], row.qty)
        if tier is None:
            violations.append(
                f"{row.supplier}/{row.product}: {row.qty:g} is below MOQ or above capacity"
            )
            continue
        purchase += tier.unit_price * row.qty

    used = set(alloc["supplier"])
    fixed = sum(inst.fixed_cost[i] for i in used)

    holding = 0.0
    for j in inst.products:
        rows = alloc[alloc["product"] == j]
        bought = float(rows["qty"].sum())
        d = inst.demand[j]
        excess = max(0.0, bought - d)
        holding += inst.holding_cost[j] * excess
        if bought < d - TOL:
            violations.append(f"{j}: bought {bought:g} < demand {d:g}")
        if bought > inst.beta * d + TOL:
            violations.append(f"{j}: bought {bought:g} > {inst.beta:g} x demand")
        for row in rows.itertuples():
            if row.qty > inst.alpha * bought + TOL:
                share = row.qty / bought
                violations.append(f"{j}: {row.supplier} has {share:.0%} > {inst.alpha:.0%} share")
        if bought > TOL:
            avg_defect = sum(inst.defect_rate[r.supplier] * r.qty for r in rows.itertuples())
            avg_defect /= bought
            if avg_defect > inst.max_defect_rate[j] + TOL:
                violations.append(
                    f"{j}: defect rate {avg_defect:.2%} > {inst.max_defect_rate[j]:.2%}"
                )

    return Evaluation(purchase, fixed, holding, violations)
