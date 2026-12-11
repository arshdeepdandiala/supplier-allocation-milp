"""M4: the price of protection. CVaR weight vs a share cap, both on the two-stage model.

Two ways to protect the bad quarters, each swept from "none" to "a lot":

- **CVaR:** weight lam on CVaR95 of the loss (-profit) in the objective, lam = 0 .. 0.9.
- **Share cap:** risk-neutral objective, but no supplier may hold more than alpha of an item,
  alpha = 1.0 .. 0.4 (v1's constraint (6), the usual "always dual-source" rule).

Every solution is scored on the same 10,000 out-of-sample quarters: expected profit and the
mean profit of the worst 5% of quarters. A protection is worth having if it buys more
worst-quarter profit per dollar of expected profit given up.

Run: ``python -m supplier_allocation.frontier`` (about 15 minutes).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from supplier_allocation import evaluate as ev
from supplier_allocation.saa import CHOSEN_N
from supplier_allocation.scenarios import draw
from supplier_allocation.stochastic import solve_two_stage
from supplier_allocation.suppliers import load_risk_instance

LAMBDAS = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9)
ALPHAS = (0.8, 0.6, 0.5, 0.4)
FIGURE = Path("docs/figures/v2_frontier.png")


def sweep(inst, sample, eval_scen, lambdas=LAMBDAS, alphas=ALPHAS) -> pd.DataFrame:
    runs = [("CVaR", lam, None) for lam in lambdas] + [("Share cap", 0.0, a) for a in alphas]
    rows = []
    for family, lam, alpha in runs:
        res = solve_two_stage(inst, sample, lam=lam, alpha=alpha, time_limit=600)
        if res.objective is None:
            print(f"{family} lam={lam} alpha={alpha}: {res.status}", flush=True)
            continue
        c = ev.to_contract(inst, res.allocation)
        out = ev.summarize(ev.scenario_costs(inst, c, eval_scen))
        rows.append(
            {
                "family": family,
                "lam": lam,
                "alpha": alpha if alpha is not None else 1.0,
                **out,
                "suppliers_used": len(res.suppliers_used),
                "contracted_units": float(c.qty.sum()),
                "max_share": float((c.qty / c.qty.sum(axis=0).clip(min=1e-9)).max()),
                "seconds": res.solve_seconds,
                "gap": res.mip_gap,
            }
        )
        print(
            f"{family} lam={lam} alpha={alpha}: profit {out['exp_profit']:,.0f} "
            f"worst5 {out['worst5_profit']:,.0f} ({res.solve_seconds:.0f}s)",
            flush=True,
        )
    return pd.DataFrame(rows)


def main() -> None:
    from supplier_allocation.plots import plot_frontier

    parser = argparse.ArgumentParser(description="CVaR vs share-cap frontier.")
    parser.add_argument("--quick", action="store_true", help="N = 50, three points each")
    args = parser.parse_args()
    inst = ev.with_lead_time_costs(load_risk_instance())
    n = 50 if args.quick else CHOSEN_N
    sample = draw(inst, n, seed=1000 * n)  # the same sample as M3's chosen solution
    eval_scen = draw(inst, ev.N_EVAL, ev.EVAL_SEED)
    lambdas, alphas = ((0.0, 0.5, 0.9), (0.6, 0.4)) if args.quick else (LAMBDAS, ALPHAS)
    t0 = time.perf_counter()
    table = sweep(inst, sample, eval_scen, lambdas, alphas)
    baselines = pd.read_csv(ev.RESULTS_DIR / "v2_two_stage.csv")
    ev.RESULTS_DIR.mkdir(exist_ok=True)
    table.round(4).to_csv(ev.RESULTS_DIR / "v2_frontier.csv", index=False)
    plot_frontier(table, baselines, FIGURE)
    cols = [
        "family",
        "lam",
        "alpha",
        "exp_profit",
        "worst5_profit",
        "fill_rate",
        "suppliers_used",
        "max_share",
        "seconds",
    ]
    print(table[cols].round(3).to_string(index=False))
    print(f"total {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
