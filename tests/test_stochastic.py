import numpy as np
import pytest

from supplier_allocation import evaluate as ev
from supplier_allocation.scenarios import Scenarios
from supplier_allocation.stochastic import solve_two_stage

from .test_evaluate import inst  # noqa: F401  (fixture: one item, cheap S1 and dear S2)


def _qty(res) -> dict[str, float]:
    return res.allocation.groupby("supplier")["qty"].sum().to_dict()


def test_one_known_scenario_buys_exactly_demand(inst):  # noqa: F811
    # Demand 100 for sure, both suppliers deliver: buy 100 from S1 at $10 + fixed $100.
    scen = Scenarios(np.array([[100.0]]), np.array([[1.0, 1.0]]), np.ones(1))
    res = solve_two_stage(inst, scen)
    assert res.status == "optimal"
    assert res.objective == pytest.approx(1100.0)
    assert _qty(res) == pytest.approx({"S1": 100.0})


def test_hedges_when_the_cheap_supplier_can_fail(inst):  # noqa: F811
    # S1 fails half the time and then delivers nothing. Spot is capped at 30, a lost unit
    # costs $20. Single-sourcing S1: 0.5 x 1000 + 0.5 x (30 x 15 + 70 x 20) = 1,425 + 100.
    # Adding S2 (fixed $50) for 70 units: the dear supplier covers the failure quarter.
    scen = Scenarios(
        np.array([[100.0], [100.0]]),
        np.array([[1.0, 1.0], [0.0, 1.0]]),
        np.array([0.5, 0.5]),
    )
    res = solve_two_stage(inst, scen)
    q = _qty(res)
    assert q.get("S2", 0.0) > 0
    # Hand check of the optimum the solver must not beat: evaluate its plan in closed form.
    c = ev.to_contract(inst, res.allocation)
    closed_form = ev.summarize(ev.scenario_costs(inst, c, scen))["exp_total"]
    assert res.objective == pytest.approx(closed_form, rel=1e-6)
    single = ev.to_contract(
        inst, ev.pd.DataFrame([{"supplier": "S1", "product": "A", "qty": 100.0}])
    )
    single_cost = ev.summarize(ev.scenario_costs(inst, single, scen))["exp_total"]
    assert single_cost == pytest.approx(1525.0)
    assert res.objective < single_cost


def test_in_sample_objective_equals_the_closed_form_score(inst):  # noqa: F811
    scen = ev.draw(inst, 40, seed=5)
    res = solve_two_stage(inst, scen)
    c = ev.to_contract(inst, res.allocation)
    assert res.objective == pytest.approx(
        ev.summarize(ev.scenario_costs(inst, c, scen))["exp_total"], rel=1e-6
    )


def test_cvar_weight_trades_mean_for_tail(inst):  # noqa: F811
    scen = ev.draw(inst, 60, seed=6)
    neutral = solve_two_stage(inst, scen, lam=0.0)
    averse = solve_two_stage(inst, scen, lam=0.9)

    def score(res):
        return ev.summarize(ev.scenario_costs(inst, ev.to_contract(inst, res.allocation), scen))

    assert score(averse)["exp_total"] >= score(neutral)["exp_total"] - 1e-6
    assert score(averse)["worst5_profit"] >= score(neutral)["worst5_profit"] - 1e-6


def test_share_cap_is_respected(inst):  # noqa: F811
    scen = Scenarios(np.array([[100.0]]), np.array([[1.0, 1.0]]), np.ones(1))
    q = _qty(solve_two_stage(inst, scen, alpha=0.6))
    total = sum(q.values())
    assert max(q.values()) <= 0.6 * total + 1e-6
