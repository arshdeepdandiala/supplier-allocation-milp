"""M5: does the answer survive different assumptions?

For each scenario below, the instance is changed, then three policies are re-solved and scored
on fresh out-of-sample quarters drawn under the same change:

- EV MILP (plan on the mean), two-stage risk-neutral (lam = 0), two-stage CVaR lam = 0.25.

Scenarios: the base case; leftovers worth 60% instead of 90% (salvage); demand spread 1.5x;
disruption odds doubled; regional shocks doubled with no own failures (all risk is common
cause); spot premium 50% instead of 25%; spot capacity halved.

Also checks the lead-time cost g_ij (``leadtime.py``), which prices each supplier's share as if
planned alone, against a simulation of the blended supplier mix.

Run: ``python -m supplier_allocation.sensitivity`` (about 20 minutes).
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from supplier_allocation import evaluate as ev
from supplier_allocation.leadtime import CSL, REVIEW_DAYS, safety_stock
from supplier_allocation.saa import CHOSEN_N
from supplier_allocation.scenarios import draw
from supplier_allocation.solve import solve
from supplier_allocation.stochastic import solve_two_stage
from supplier_allocation.suppliers import RiskInstance, load_risk_instance

CVAR_LAMBDA = 0.25


def variants(inst: RiskInstance) -> dict[str, RiskInstance]:
    """The sensitivity scenarios, each a modified copy of the base instance."""
    cheapest = {j: inst.salvage[j] / 0.9 for j in inst.items}
    m = inst.demand_model
    return {
        "Base": inst,
        "Leftovers worth 60%": replace(inst, salvage={j: 0.6 * cheapest[j] for j in inst.items}),
        "Demand spread x1.5": replace(inst, demand_model=replace(m, sigma=1.5 * m.sigma)),
        "Disruption odds x2": replace(
            inst,
            fail_prob={i: 2 * p for i, p in inst.fail_prob.items()},
            region_shock={r: 2 * p for r, p in inst.region_shock.items()},
        ),
        "Common-cause risk only": replace(
            inst,
            fail_prob={i: 0.0 for i in inst.suppliers},
            region_shock={r: 2 * p for r, p in inst.region_shock.items()},
        ),
        "Spot premium 50%": replace(
            inst, spot_price={j: p / 1.25 * 1.5 for j, p in inst.spot_price.items()}
        ),
        "Spot capacity halved": replace(
            inst, spot_capacity={j: c / 2 for j, c in inst.spot_capacity.items()}
        ),
    }


def run(inst: RiskInstance, n: int, n_eval: int) -> pd.DataFrame:
    rows = []
    for name, var in variants(inst).items():
        sample = draw(var, n, seed=1000 * n)
        eval_scen = draw(var, n_eval, ev.EVAL_SEED)
        plans = {"EV MILP": solve(replace(var.base, alpha=1.0), time_limit=120).allocation}
        for label, lam in (("Two-stage", 0.0), (f"CVaR λ={CVAR_LAMBDA:g}", CVAR_LAMBDA)):
            plans[label] = solve_two_stage(var, sample, lam=lam, time_limit=600).allocation
        for policy, alloc in plans.items():
            c = ev.to_contract(var, alloc)
            out = ev.summarize(ev.scenario_costs(var, c, eval_scen))
            rows.append(
                {
                    "scenario": name,
                    "policy": policy,
                    **out,
                    "contracted_units": float(c.qty.sum()),
                    "suppliers_used": int((c.qty.sum(axis=1) > 0).sum()),
                }
            )
        print(name, flush=True)
    return pd.DataFrame(rows)


def blended_safety_stock(
    shares: np.ndarray,
    lead_mean: np.ndarray,
    lead_sd: np.ndarray,
    mean_d: float,
    var_d: float,
    rng: np.random.Generator,
    n: int = 200_000,
) -> float:
    """Simulated safety stock when each call-off comes from supplier i with probability share_i.

    Lead times are normal, rounded to whole days and at least 1; demand over the risk period is
    normal with variance proportional to its length. SS = 95th percentile - mean.
    """
    pick = rng.choice(len(shares), size=n, p=shares / shares.sum())
    lead = np.maximum(1, np.round(rng.normal(lead_mean[pick], lead_sd[pick])))
    days = REVIEW_DAYS + lead
    demand = rng.normal(mean_d * days, np.sqrt(var_d * days))
    return float(np.quantile(demand, CSL) - demand.mean())


def check_lead_time_cost(inst: RiskInstance, alloc: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Linear g_ij (sum of shares x stand-alone SS) vs a simulated blend, per item, in $."""
    rng = np.random.default_rng(seed)
    q = alloc.groupby(["supplier", "product"])["qty"].sum()
    rows = []
    for jx, j in enumerate(inst.items):
        if j not in q.index.get_level_values(1):
            continue
        sup = [i for i in inst.suppliers if (i, j) in q.index]
        shares = np.array([q[(i, j)] for i in sup])
        lm = np.array([inst.lead_time_mean[i] for i in sup])
        ls = np.array([inst.lead_time_sd[i] for i in sup])
        mean_d = float(inst.demand_model.mean[jx]) / 91
        var_d = float(inst.std10[j]) ** 2 / 10
        linear = float((shares / shares.sum()) @ safety_stock(mean_d, var_d, lm, ls))
        blended = blended_safety_stock(shares, lm, ls, mean_d, var_d, rng)
        h = inst.base.holding_cost[j]
        rows.append(
            {
                "item": j,
                "suppliers": len(sup),
                "linear_ss": linear,
                "simulated_ss": blended,
                "linear_cost": h * linear,
                "simulated_cost": h * blended,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sensitivity of the v2 results.")
    parser.add_argument("--quick", action="store_true", help="N = 50, 2,000 evaluation quarters")
    args = parser.parse_args()
    inst = ev.with_lead_time_costs(load_risk_instance())
    n, n_eval = (50, 2_000) if args.quick else (CHOSEN_N, ev.N_EVAL)
    t0 = time.perf_counter()
    table = run(inst, n, n_eval)
    ev.RESULTS_DIR.mkdir(exist_ok=True)
    table.round(4).to_csv(ev.RESULTS_DIR / "v2_sensitivity.csv", index=False)
    chosen = pd.read_csv(ev.RESULTS_DIR / "v2_two_stage_allocation.csv")
    lt = check_lead_time_cost(inst, chosen)
    lt.round(4).to_csv(ev.RESULTS_DIR / "v2_lead_time_check.csv", index=False)
    wide = table.pivot(index="scenario", columns="policy", values="exp_profit").round(0)
    tail = table.pivot(index="scenario", columns="policy", values="worst5_profit").round(0)
    print(wide.to_string(), tail.to_string(), sep="\n\n")
    print(
        f"lead-time SS: linear ${lt['linear_cost'].sum():,.0f} vs simulated "
        f"${lt['simulated_cost'].sum():,.0f} per quarter"
    )
    print(f"total {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
