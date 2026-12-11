import pandas as pd

from supplier_allocation import evaluate as ev
from supplier_allocation.frontier import sweep
from supplier_allocation.plots import plot_frontier

from .test_evaluate import inst  # noqa: F401


def test_sweep_scores_both_families_and_plots(inst, tmp_path):  # noqa: F811
    sample = ev.draw(inst, 30, seed=1)
    eval_scen = ev.draw(inst, 2_000, seed=2)
    table = sweep(inst, sample, eval_scen, lambdas=(0.0, 0.8), alphas=(0.6,))
    assert table["family"].tolist() == ["CVaR", "CVaR", "Share cap"]
    capped = table[table["family"] == "Share cap"].iloc[0]
    assert capped["max_share"] <= 0.6 + 1e-6
    baselines = pd.DataFrame(
        {
            "policy": ["EV MILP"],
            "exp_profit": [table["exp_profit"].mean()],
            "worst5_profit": [table["worst5_profit"].mean()],
        }
    )
    out = tmp_path / "frontier.png"
    plot_frontier(table, baselines, out)
    assert out.stat().st_size > 10_000
