"""g_ij: the DC's safety-stock cost per unit contracted from supplier i.

The DC calls stock off each contract weekly (review period R = 7 days). Over the risk period
R + L_i, demand is uncertain and so is the lead time, so the safety stock for item j is

    SS_ij = z * sqrt((R + L_i) * var_d + mean_d^2 * sd_L_i^2)        (IOMS ch. 6)

where mean_d and var_d are daily demand moments from the engine's 10-day forecast (variance
proportional to time, as in ``inventory_optimization``). Holding SS_ij all quarter costs
h_j * SS_ij; spread over the quarter's mean demand it is a cost per unit:

    g_ij = h_j * SS_ij / mean_quarter_j

This treats each supplier's share as if it were planned on its own, which keeps the model linear.
A blend is not cheaper, as one might guess: mixing a 6-day and a 13-day supplier adds the spread
between their lead times. M5 simulates the blended mix: the linear cost is about 4% low, about
$60 a quarter on a total of $1.4K (``results/v2_lead_time_check.csv``).
"""

from __future__ import annotations

import numpy as np
from scipy import stats

REVIEW_DAYS = 7
CSL = 0.95  # cycle service level for the DC's safety stock


def safety_stock(mean_d, var_d, lead_mean, lead_sd, csl: float = CSL, review: int = REVIEW_DAYS):
    """Normal safety stock over a review period plus a random lead time."""
    days = review + np.asarray(lead_mean, dtype=float)
    var = days * np.asarray(var_d, dtype=float) + np.asarray(mean_d) ** 2 * np.asarray(lead_sd) ** 2
    return stats.norm.ppf(csl) * np.sqrt(var)


def safety_stock_iopt(
    mean_d, var_d, lead_mean, lead_sd, csl: float = CSL, review: int = REVIEW_DAYS
):
    """The same number from the ``inventory_optimization`` library (the ``engine`` extra)."""
    from inventory_optimization.demand import DemandDist, with_lead_time_variability
    from inventory_optimization.policy import order_up_to_for_csl

    daily = DemandDist.of("normal", mean_d, var_d)
    risk = with_lead_time_variability(daily, review + np.asarray(lead_mean, float), lead_sd)
    return order_up_to_for_csl(risk, csl) - risk.mean


def lead_time_costs(inst) -> dict[tuple[str, str], float]:
    """g_ij for every offer of a ``RiskInstance``, in $ per unit contracted."""
    model = inst.demand_model
    horizon = 10
    out: dict[tuple[str, str], float] = {}
    for jx, j in enumerate(model.items):
        mean_q = float(model.mean[jx])
        mean_d = mean_q / 91
        var_d = float(inst.std10[j]) ** 2 / horizon
        for i in inst.base.suppliers_for(j):
            ss = safety_stock(mean_d, var_d, inst.lead_time_mean[i], inst.lead_time_sd[i])
            out[(i, j)] = round(float(inst.base.holding_cost[j] * ss / mean_q), 6)
    return out
