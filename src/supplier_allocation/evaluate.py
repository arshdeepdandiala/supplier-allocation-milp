"""Score any first-stage contract on scenarios: the v2 cost function and the M2 baselines.

A contract is an allocation table (``supplier``, ``product``, ``qty``), the same format v1
uses. In each scenario w, supplier i delivers ``a_iw`` of what it was contracted for and is paid
only for that (pay on arrival). The buyer then covers any gap on the spot market up to its cap
and loses the rest; leftover units are carried into next quarter at their salvage value.

That recourse is optimal for these prices: spot costs less than the revenue a lost unit takes
away, and buying spot just to hold leftovers never pays. So every scenario is scored in closed
form, with no LP, which makes 10,000 scenarios a fraction of a second.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from supplier_allocation.data import tier_for_quantity
from supplier_allocation.scenarios import Scenarios, draw
from supplier_allocation.suppliers import RiskInstance

GAMMA = 0.95
N_EVAL = 10_000
EVAL_SEED = 2026  # out-of-sample scenarios: never used to fit or optimise anything
RESULTS_DIR = Path("results")


@dataclass(frozen=True)
class Contract:
    """A first-stage decision as arrays: quantity and unit price per (supplier, item)."""

    qty: np.ndarray  # (suppliers, items), X_ij
    price: np.ndarray  # (suppliers, items), the tier price the contracted quantity earns
    fixed: float  # sum of f_i over suppliers with any contract
    lead_time: float  # sum of g_ij X_ij
    violations: list[str]


def to_contract(inst: RiskInstance, alloc: pd.DataFrame) -> Contract:
    """Turn an allocation table into arrays; check MOQ, capacity and the quality target."""
    sup = {i: n for n, i in enumerate(inst.suppliers)}
    itm = {j: n for n, j in enumerate(inst.items)}
    qty = np.zeros((len(sup), len(itm)))
    price = np.zeros_like(qty)
    violations = []
    totals = alloc[alloc["qty"] > 1e-6].groupby(["supplier", "product"])["qty"].sum()
    for (i, j), q in totals.items():
        if (i, j) not in inst.base.tiers:
            violations.append(f"{i} does not offer {j}")
            continue
        tier = tier_for_quantity(inst.base.tiers[(i, j)], q)
        if tier is None:
            violations.append(f"{i}/{j}: {q:g} is below MOQ or above capacity")
            continue
        qty[sup[i], itm[j]] = q
        price[sup[i], itm[j]] = tier.unit_price
    defect = np.array([inst.base.defect_rate[i] for i in inst.suppliers])
    bought = qty.sum(axis=0)
    for j, n in itm.items():
        if bought[n] > 0 and defect @ qty[:, n] > inst.base.max_defect_rate[j] * bought[n] + 1e-6:
            violations.append(f"{j}: average defect rate above target")
    used = qty.sum(axis=1) > 0
    fixed = float(sum(inst.base.fixed_cost[i] for i in inst.suppliers if used[sup[i]]))
    g = np.zeros_like(qty)
    for (i, j), v in inst.base.unit_extra.items():
        g[sup[i], itm[j]] = v
    return Contract(qty, price, fixed, float((g * qty).sum()), violations)


def scenario_costs(inst: RiskInstance, contract: Contract, scen: Scenarios) -> pd.DataFrame:
    """Cost of the contract in every scenario, with its parts. One row per scenario."""
    a = scen.availability  # (n, suppliers)
    delivered = a @ contract.qty  # (n, items)
    purchase = a @ (contract.price * contract.qty)  # paid on arrival, (n, items)
    gap = scen.demand - delivered
    spot_cap = np.array([inst.spot_capacity[j] for j in inst.items])
    spot = np.clip(gap, 0, spot_cap)
    lost = np.clip(gap, 0, None) - spot
    left = np.clip(-gap, 0, None)
    spot_price = np.array([inst.spot_price[j] for j in inst.items])
    shelf = np.array([inst.price[j] for j in inst.items])
    leftover_cost = np.array(
        [inst.base.holding_cost[j] - inst.salvage[j] for j in inst.items]
    )  # negative: a credit
    out = pd.DataFrame(
        {
            "contract": purchase.sum(axis=1),
            "spot": spot @ spot_price,
            "lost_sales": lost @ shelf,
            "leftover": left @ leftover_cost,
            "fixed": contract.fixed,
            "lead_time": contract.lead_time,
            "demand_units": scen.demand.sum(axis=1),
            "demand_revenue": scen.demand @ shelf,
            "lost_units": lost.sum(axis=1),
        }
    )
    out["total"] = out[["contract", "spot", "lost_sales", "leftover", "fixed", "lead_time"]].sum(
        axis=1
    )
    # Profit = revenue on units sold - costs = demand revenue - total, since lost sales are
    # charged at the shelf price. Expected cost and expected profit rank contracts the same way,
    # but risk must be measured on profit: a high-demand quarter costs more and earns more.
    out["profit"] = out["demand_revenue"] - out["total"]
    return out


def cvar(costs: np.ndarray, prob: np.ndarray | None = None, gamma: float = GAMMA) -> float:
    """Mean cost of the worst (1 - gamma) share of scenarios (Rockafellar-Uryasev)."""
    costs = np.asarray(costs, dtype=float)
    prob = np.full(len(costs), 1 / len(costs)) if prob is None else np.asarray(prob)
    order = np.argsort(costs)[::-1]
    tail = 1 - gamma
    taken, total = 0.0, 0.0
    for k in order:
        w = min(prob[k], tail - taken)
        total += w * costs[k]
        taken += w
        if taken >= tail - 1e-12:
            break
    return total / tail


def summarize(costs: pd.DataFrame, gamma: float = GAMMA) -> dict[str, float]:
    """Expected cost and parts, CVaR, and fill rate (units sold / demand)."""
    row = {
        f"exp_{c}": float(costs[c].mean())
        for c in ("total", "contract", "spot", "lost_sales", "leftover", "fixed", "lead_time")
    }
    row["exp_profit"] = float(costs["profit"].mean())
    # CVaR of the loss (-profit); reported as the mean profit of the worst 5% of quarters
    row["worst5_profit"] = -cvar(-costs["profit"].to_numpy(), gamma=gamma)
    row["cost_cvar95"] = cvar(costs["total"].to_numpy(), gamma=gamma)
    row["fill_rate"] = 1 - costs["lost_units"].sum() / costs["demand_units"].sum()
    row["p_any_lost"] = float((costs["lost_units"] > 0.5).mean())
    return row


def with_lead_time_costs(inst: RiskInstance) -> RiskInstance:
    """Attach g_ij to the instance so the MILP and the scoring both see it."""
    from supplier_allocation.leadtime import lead_time_costs

    return replace(inst, base=replace(inst.base, unit_extra=lead_time_costs(inst)))


def baselines(inst: RiskInstance) -> dict[str, pd.DataFrame]:
    """The three M2 policies as allocation tables.

    - Careful buyer: v1's rule-follower with a 50% share cap, buying mean demand.
    - EV MILP: v1's model on mean demand with full availability (what a deterministic planner
      signs), plus the lead-time cost g_ij.
    - EV + 50% cap: the same with "always dual-source".
    """
    from supplier_allocation.baseline import careful_buyer
    from supplier_allocation.solve import solve

    out = {"Careful buyer (50% cap)": careful_buyer(replace(inst.base, alpha=0.5))}
    for name, alpha in (("EV MILP", 1.0), ("EV MILP + 50% cap", 0.5)):
        res = solve(replace(inst.base, alpha=alpha), time_limit=120)
        if res.objective is None:
            raise RuntimeError(f"{name}: {res.status}")
        out[name] = res.allocation
        out[name].attrs.update(planned=res.objective, seconds=res.solve_seconds, status=res.status)
    return out


def compare(inst: RiskInstance, n: int = N_EVAL, seed: int = EVAL_SEED) -> pd.DataFrame:
    """Score every baseline on the same out-of-sample scenarios."""
    scen = draw(inst, n, seed)
    rows = []
    for name, alloc in baselines(inst).items():
        c = to_contract(inst, alloc)
        row = {"policy": name, **summarize(scenario_costs(inst, c, scen))}
        row["planned"] = alloc.attrs.get("planned", np.nan)
        row["suppliers_used"] = int((c.qty.sum(axis=1) > 0).sum())
        row["contracted_units"] = float(c.qty.sum())
        row["violations"] = len(c.violations)
        row["solve_seconds"] = alloc.attrs.get("seconds", np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    from supplier_allocation.suppliers import load_risk_instance

    parser = argparse.ArgumentParser(description="Score the M2 baselines out of sample.")
    parser.add_argument("--scenarios", type=int, default=N_EVAL)
    args = parser.parse_args()
    inst = with_lead_time_costs(load_risk_instance())
    table = compare(inst, args.scenarios)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.round(4).to_csv(RESULTS_DIR / "v2_baselines.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
