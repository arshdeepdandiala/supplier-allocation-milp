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
