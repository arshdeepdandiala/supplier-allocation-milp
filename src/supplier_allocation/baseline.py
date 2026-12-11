"""Current-practice policy: buy from the cheapest unit price first until capacity runs out.

For each product, suppliers are ranked by their first-tier (list) unit price. The buyer
fills demand from the cheapest supplier up to its capacity, then the next one. If the
remaining quantity is below a supplier's minimum order quantity, the buyer orders the
MOQ anyway. The policy ignores fixed costs, discount breaks, the share cap and quality.
"""

from __future__ import annotations

import pandas as pd

from supplier_allocation.data import Instance


def cheapest_first(inst: Instance) -> pd.DataFrame:
    """Return the baseline allocation as rows of `supplier`, `product`, `qty`."""
    rows = []
    for j in inst.products:
        ranked = sorted(inst.suppliers_for(j), key=lambda i: inst.tiers[(i, j)][0].unit_price)
        remaining = inst.demand[j]
        for i in ranked:
            if remaining <= 0:
                break
            moq = inst.tiers[(i, j)][0].min_qty
            qty = max(min(inst.capacity[(i, j)], remaining), moq)
            rows.append({"supplier": i, "product": j, "qty": qty})
            remaining -= qty
    return pd.DataFrame(rows, columns=["supplier", "product", "qty"])


def careful_buyer(inst: Instance) -> pd.DataFrame:
    """A rule-following buyer: approved suppliers only, cheapest first, share cap respected.

    This is how a careful buyer would apply the rules by hand with a supplier scorecard:
    1. Approved list: suppliers whose own defect rate meets the product's quality target.
       If they cannot cover demand, add the next-best suppliers by defect rate.
    2. Fill demand cheapest list price first, giving no supplier more than alpha of demand.
    It still ignores fixed costs and discount breaks, which is where the MILP gains.
    """
    rows = []
    for j in inst.products:
        offered = inst.suppliers_for(j)
        approved = [i for i in offered if inst.defect_rate[i] <= inst.max_defect_rate[j]]
        others = sorted(
            (i for i in offered if i not in approved), key=lambda i: inst.defect_rate[i]
        )
        share_limit = inst.alpha * inst.demand[j]

        def room(i: str, j: str = j, share_limit: float = share_limit) -> float:
            return min(inst.capacity[(i, j)], share_limit)

        while sum(room(i) for i in approved) < inst.demand[j] and others:
            approved.append(others.pop(0))

        ranked = sorted(approved, key=lambda i: inst.tiers[(i, j)][0].unit_price)
        remaining = inst.demand[j]
        for i in ranked:
            if remaining <= 0:
                break
            moq = inst.tiers[(i, j)][0].min_qty
            qty = max(min(room(i), remaining), moq)
            rows.append({"supplier": i, "product": j, "qty": qty})
            remaining -= qty
    return pd.DataFrame(rows, columns=["supplier", "product", "qty"])
