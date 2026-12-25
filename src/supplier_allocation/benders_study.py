"""M7 study: Benders vs the extensive-form MILP as the scenario count grows.

For each scenario count N and CVaR weight lam, both methods solve the same sample to a 0.1%
gap, with the same time limit. Every solution is then re-scored two ways:

- **in sample**, with the exact objective (``benders.objective_value``), so the two methods are
  compared on the same number whatever their own reporting does;
- **out of sample**, on the same 10,000 quarters as M3-M5, to show what more scenarios buy.

Run: ``python -m supplier_allocation.benders_study`` (about an hour; ``--quick`` for a smoke
run). Rows are appended to ``results/benders_scaling.csv`` as they finish.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from supplier_allocation import evaluate as ev
from supplier_allocation.benders import objective_value, scenario_data, solve_benders
from supplier_allocation.scenarios import draw
from supplier_allocation.stochastic import GAMMA, solve_two_stage
from supplier_allocation.suppliers import load_risk_instance

# (lam, scenario counts for Benders, largest N the extensive form is attempted at)
GRID = (
    (0.0, (100, 200, 400, 800, 1600, 3200, 6400), 1600),
    (0.25, (100, 200, 400, 800, 1600, 3200), 1600),
)
TIME_LIMIT = 900.0
OUT = ev.RESULTS_DIR / "benders_scaling.csv"
FIGURE = Path("docs/figures/benders_scaling.png")
TAIL_OUT = ev.RESULTS_DIR / "benders_tail.csv"
TAIL_RUNS = ((0.5, 800), (0.9, 800))  # M4 saw these weights overfit 200 scenarios


def _score(inst, scen, sd, alloc: pd.DataFrame, lam: float, eval_scen) -> dict[str, float]:
    c = ev.to_contract(inst, alloc)
    x = np.zeros(len(sd.tiers))
    for t, (i, j, k) in enumerate(sd.tiers):
        hit = alloc[(alloc.supplier == i) & (alloc["product"] == j) & (alloc.tier == k + 1)]
        x[t] = hit.qty.sum()
    y = (c.qty.sum(axis=1) > 0).astype(float)
    fixed = np.array([inst.base.fixed_cost[i] for i in inst.suppliers])
    exact, _, _ = objective_value(sd, x, y, fixed, lam, GAMMA)
    out = ev.summarize(ev.scenario_costs(inst, c, eval_scen))
    return {
        "exact_objective": exact,
        "oos_profit": out["exp_profit"],
        "oos_worst5_profit": out["worst5_profit"],
        "oos_fill_rate": out["fill_rate"],
        "violations": len(c.violations),
    }


def run_one(inst, eval_scen, method: str, lam: float, n: int, time_limit: float) -> dict:
    scen = draw(inst, n, seed=1000 * n)  # the same samples as M3 for N = 50..400
    sd = scenario_data(inst, scen)
    row = {"method": method, "lam": lam, "n": n}
    if method == "Extensive form":
        r = solve_two_stage(inst, scen, lam=lam, time_limit=time_limit)
        row.update(
            status=r.status,
            build_seconds=r.build_seconds,
            solve_seconds=r.solve_seconds,
            seconds=r.build_seconds + r.solve_seconds,
            reported_gap=r.mip_gap,
        )
    else:
        r = solve_benders(inst, scen, lam=lam, time_limit=time_limit)
        row.update(
            status=r.status,
            build_seconds=0.0,
            solve_seconds=r.solve_seconds,
            seconds=r.solve_seconds,
            reported_gap=r.gap,
            lower_bound=r.lower_bound,
            master_seconds=r.master_seconds,
            cut_seconds=r.cut_seconds,
            lp_iterations=r.lp_iterations,
            milp_iterations=r.milp_iterations,
            cuts=r.cuts,
        )
    if r.objective is not None:
        row.update(_score(inst, scen, sd, r.allocation, lam, eval_scen))
    return row


def study(grid=GRID, time_limit: float = TIME_LIMIT, out: Path = OUT) -> pd.DataFrame:
    inst = ev.with_lead_time_costs(load_risk_instance())
    eval_scen = draw(inst, ev.N_EVAL, ev.EVAL_SEED)
    out.parent.mkdir(exist_ok=True)
    rows = []
    for lam, sizes, ef_max in grid:
        for n in sizes:
            methods = ["Benders"] + (["Extensive form"] if n <= ef_max else [])
            for method in methods:
                t0 = time.perf_counter()
                row = run_one(inst, eval_scen, method, lam, n, time_limit)
                rows.append(row)
                pd.DataFrame(rows).round(4).to_csv(out, index=False)
                print(
                    f"lam={lam} N={n} {method}: {row['status']}, "
                    f"{row.get('exact_objective', float('nan')):,.1f}, "
                    f"{row['seconds']:.1f}s (wall {time.perf_counter() - t0:.0f}s)",
                    flush=True,
                )
    return pd.DataFrame(rows)


def tail_check(runs=TAIL_RUNS, time_limit: float = TIME_LIMIT) -> pd.DataFrame:
    """Re-solve M4's heavy CVaR weights on 4x the scenarios (a 40-scenario tail, not 10)."""
    inst = ev.with_lead_time_costs(load_risk_instance())
    eval_scen = draw(inst, ev.N_EVAL, ev.EVAL_SEED)
    rows = []
    for lam, n in runs:
        rows.append(run_one(inst, eval_scen, "Benders", lam, n, time_limit))
        pd.DataFrame(rows).round(4).to_csv(TAIL_OUT, index=False)
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    from supplier_allocation.plots import plot_benders_scaling

    parser = argparse.ArgumentParser(description="Benders vs extensive form as N grows.")
    parser.add_argument("--quick", action="store_true", help="N = 50, 100; 120 s limit")
    parser.add_argument("--plot-only", action="store_true", help="redraw from the CSV")
    parser.add_argument("--tail", action="store_true", help="heavy CVaR weights at N = 800")
    args = parser.parse_args()
    if args.tail:
        tail_check()
        return
    if args.plot_only:
        table = pd.read_csv(OUT)
    elif args.quick:
        quick = ((0.0, (50, 100), 100), (0.25, (50,), 50))
        table = study(quick, 120.0, ev.RESULTS_DIR / "benders_scaling_quick.csv")
    else:
        table = study()
    if not args.quick:
        plot_benders_scaling(table, FIGURE)
    cols = ["method", "lam", "n", "status", "seconds", "exact_objective", "oos_profit"]
    print(table[[c for c in cols if c in table]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
