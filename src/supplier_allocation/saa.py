"""M3 study: SAA stability, the two-stage policy vs the baselines, VSS and EVPI.

- **Stability.** For each sample size N, solve 5 independent samples and score every solution on
  the same 10,000 out-of-sample scenarios. The in-sample objective is optimistic (the model
  fits its own sample); the out-of-sample cost is the honest number. N is big enough when the
  out-of-sample cost stops improving and its spread across samples is small (Kleywegt et al.
  2002).
- **VSS** = out-of-sample cost of the EV policy - out-of-sample cost of the two-stage policy.
- **EVPI** = in-sample two-stage objective - mean wait-and-see cost on the same sample, where
  each scenario is solved knowing its demand and deliveries in advance.

Run: ``python -m supplier_allocation.saa`` (about 15 minutes; ``--quick`` for a smoke run).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from supplier_allocation import evaluate as ev
from supplier_allocation.scenarios import Scenarios, draw
from supplier_allocation.stochastic import solve_two_stage
from supplier_allocation.suppliers import RiskInstance, load_risk_instance

SAMPLE_SIZES = (50, 100, 200, 400)
REPLICATIONS = 5
CHOSEN_N = 200  # confirmed by the stability table in docs/v2-results.md
RESULTS_DIR = ev.RESULTS_DIR


def stability(
    inst: RiskInstance, eval_scen: Scenarios, sizes=SAMPLE_SIZES, reps: int = REPLICATIONS
) -> pd.DataFrame:
    rows = []
    for n in sizes:
        for rep in range(reps):
            res = solve_two_stage(inst, draw(inst, n, seed=1000 * n + rep))
            out = ev.summarize(
                ev.scenario_costs(inst, ev.to_contract(inst, res.allocation), eval_scen)
            )
            rows.append(
                {
                    "n": n,
                    "rep": rep,
                    "in_sample": res.objective,
                    "out_of_sample": out["exp_total"],
                    "exp_profit": out["exp_profit"],
                    "worst5_profit": out["worst5_profit"],
                    "fill_rate": out["fill_rate"],
                    "suppliers": len(res.suppliers_used),
                    "seconds": res.solve_seconds,
                    "gap": res.mip_gap,
                }
            )
            print(
                f"N={n} rep={rep}: in {res.objective:,.0f} out {out['exp_total']:,.0f} "
                f"({res.solve_seconds:.0f}s)",
                flush=True,
            )
    return pd.DataFrame(rows)


def wait_and_see(inst: RiskInstance, scen: Scenarios) -> np.ndarray:
    """Cost of each scenario when its demand and deliveries are known before signing."""
    costs = []
    for w in range(scen.n):
        one = Scenarios(scen.demand[[w]], scen.availability[[w]], np.ones(1))
        costs.append(solve_two_stage(inst, one, time_limit=60).objective)
    return np.array(costs)


def main() -> None:
    parser = argparse.ArgumentParser(description="SAA stability, VSS and EVPI.")
    parser.add_argument("--quick", action="store_true", help="2 reps at N = 50, 100")
    args = parser.parse_args()
    sizes, reps = ((50, 100), 2) if args.quick else (SAMPLE_SIZES, REPLICATIONS)
    n_chosen = 100 if args.quick else CHOSEN_N

    inst = ev.with_lead_time_costs(load_risk_instance())
    eval_scen = draw(inst, ev.N_EVAL, ev.EVAL_SEED)
    t0 = time.perf_counter()

    stab = stability(inst, eval_scen, sizes, reps)
    RESULTS_DIR.mkdir(exist_ok=True)
    stab.round(4).to_csv(RESULTS_DIR / "v2_saa_stability.csv", index=False)

    # The two-stage policy at the chosen N (rep 0) against the baselines, same scenarios
    sample = draw(inst, n_chosen, seed=1000 * n_chosen)
    rp = solve_two_stage(inst, sample)
    rp.allocation.to_csv(RESULTS_DIR / "v2_two_stage_allocation.csv", index=False)
    table = ev.compare(inst)
    row = {
        "policy": f"Two-stage SAA (N={n_chosen})",
        **ev.summarize(ev.scenario_costs(inst, ev.to_contract(inst, rp.allocation), eval_scen)),
    }
    row.update(
        planned=rp.objective,
        suppliers_used=len(rp.suppliers_used),
        contracted_units=float(rp.allocation["qty"].sum()),
        violations=0,
        solve_seconds=rp.solve_seconds,
    )
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    table.round(4).to_csv(RESULTS_DIR / "v2_two_stage.csv", index=False)

    ev_cost = float(table.loc[table["policy"] == "EV MILP", "exp_total"].iloc[0])
    ws = wait_and_see(inst, sample)
    measures = pd.DataFrame(
        [
            {"measure": "RP in-sample", "value": rp.objective},
            {"measure": "RP out-of-sample", "value": row["exp_total"]},
            {"measure": "EEV out-of-sample", "value": ev_cost},
            {"measure": "VSS", "value": ev_cost - row["exp_total"]},
            {"measure": "WS in-sample", "value": float(ws.mean())},
            {"measure": "EVPI", "value": rp.objective - float(ws.mean())},
        ]
    )
    measures.round(2).to_csv(RESULTS_DIR / "v2_vss_evpi.csv", index=False)

    summary = stab.groupby("n")[["in_sample", "out_of_sample", "fill_rate", "seconds"]].agg(
        ["mean", "std"]
    )
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary.round(1).to_string())
        print(
            table[["policy", "exp_total", "exp_profit", "worst5_profit", "fill_rate"]]
            .round(1)
            .to_string(index=False)
        )
        print(measures.round(0).to_string(index=False))
    print(f"total {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
