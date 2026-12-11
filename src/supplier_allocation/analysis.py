"""Score any allocation with the same cost function and constraint checks.

Both the baseline and the MILP solution go through `evaluate_allocation`, so their
numbers are directly comparable.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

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


# --- Comparison and sensitivity -------------------------------------------------------

POLICIES = ("Cheapest first", "Careful buyer", "MILP")


def compare_policies(inst: Instance) -> pd.DataFrame:
    """Score the two baselines and the MILP on one instance, one row per policy."""
    from supplier_allocation.baseline import careful_buyer, cheapest_first
    from supplier_allocation.solve import solve

    result = solve(inst)
    allocations = {
        "Cheapest first": cheapest_first(inst),
        "Careful buyer": careful_buyer(inst),
        "MILP": result.allocation,
    }
    rows = []
    for name, alloc in allocations.items():
        ev = evaluate_allocation(inst, alloc)
        rows.append(
            {
                "policy": name,
                "total_cost": ev.total_cost,
                "purchase_cost": ev.purchase_cost,
                "fixed_cost": ev.fixed_cost,
                "holding_cost": ev.holding_cost,
                "suppliers_used": alloc.loc[alloc["qty"] > TOL, "supplier"].nunique(),
                "rules_broken": len(ev.violations),
            }
        )
    return pd.DataFrame(rows)


def sweep(inst: Instance, param: str, values: list[float]) -> pd.DataFrame:
    """Re-solve with one parameter changed: "alpha" (share cap) or "quality" (target)."""
    from supplier_allocation.baseline import careful_buyer
    from supplier_allocation.solve import solve

    rows = []
    for v in values:
        if param == "alpha":
            variant = replace(inst, alpha=v)
        elif param == "quality":
            variant = replace(inst, max_defect_rate={j: v for j in inst.products})
        else:
            raise ValueError(f"unknown parameter {param!r}")
        result = solve(variant)
        careful = evaluate_allocation(variant, careful_buyer(variant))
        rows.append(
            {
                param: v,
                "milp_cost": result.objective,
                "careful_cost": careful.total_cost if careful.feasible else None,
                "milp_suppliers": len(result.suppliers_used),
            }
        )
    return pd.DataFrame(rows)


ALPHAS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4]
QUALITY_TARGETS = [0.025, 0.03, 0.035, 0.04, 0.05]


def main() -> None:
    """Regenerate every number and chart in the README from data/raw."""
    from pathlib import Path

    from supplier_allocation.data import load_instance
    from supplier_allocation.plots import plot_comparison, plot_share_cap

    inst = load_instance(Path("data/raw"))
    results, figures = Path("results"), Path("docs/figures")
    results.mkdir(exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    table = compare_policies(inst)
    alpha_df = sweep(inst, "alpha", ALPHAS)
    quality_df = sweep(inst, "quality", QUALITY_TARGETS)
    table.round(2).to_csv(results / "comparison.csv", index=False)
    alpha_df.round({"milp_cost": 2, "careful_cost": 2}).to_csv(
        results / "sweep_share_cap.csv", index=False
    )
    quality_df.round({"milp_cost": 2, "careful_cost": 2}).to_csv(
        results / "sweep_quality.csv", index=False
    )
    plot_comparison(table, figures / "policy_comparison.png")
    plot_share_cap(alpha_df, inst.alpha, figures / "share_cap_sweep.png")

    print(table.round(0).to_string(index=False))
    print(alpha_df.round({"milp_cost": 0, "careful_cost": 0}).to_string(index=False))
    print(quality_df.round({"milp_cost": 0, "careful_cost": 0}).to_string(index=False))


if __name__ == "__main__":
    main()
