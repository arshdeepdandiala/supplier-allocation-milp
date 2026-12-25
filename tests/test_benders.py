import numpy as np
import pytest

from supplier_allocation import benders as bd
from supplier_allocation import evaluate as ev
from supplier_allocation.scenarios import Scenarios, draw
from supplier_allocation.stochastic import solve_two_stage
from supplier_allocation.suppliers import load_risk_instance

from .test_evaluate import inst  # noqa: F401  (fixture: one item, cheap S1 and dear S2)


def _qty(res) -> dict[str, float]:
    return res.allocation.groupby("supplier")["qty"].sum().to_dict()


@pytest.fixture(scope="module")
def real():
    """The repo's 30-item, 8-supplier instance with lead-time costs."""
    return ev.with_lead_time_costs(load_risk_instance())


def test_closed_form_recourse_matches_the_scorer(real):
    # Any contract: the subproblem prices must equal evaluate.scenario_costs, part by part.
    scen = draw(real, 300, seed=11)
    sd = bd.scenario_data(real, scen)
    rng = np.random.default_rng(0)
    n_i, n_j = sd.a.shape[1], sd.d.shape[1]
    qty = rng.uniform(0, 0.6, len(sd.offers)) * sd.d.mean(axis=0)[sd.o_item]
    unit = rng.uniform(1, 5, len(sd.offers))
    q, price = np.zeros((n_i, n_j)), np.zeros((n_i, n_j))
    q[sd.o_sup, sd.o_item], price[sd.o_sup, sd.o_item] = qty, unit
    costs = ev.scenario_costs(real, ev.Contract(q, price, 0.0, 0.0, []), scen)
    rc = bd.evaluate_recourse(sd, qty, unit * qty)
    np.testing.assert_allclose(rc.purchase, costs["contract"], rtol=1e-9)
    np.testing.assert_allclose(
        rc.recourse, costs[["spot", "lost_sales", "leftover"]].sum(axis=1), rtol=1e-9, atol=1e-6
    )


def test_slopes_are_subgradients(real):
    # Convexity check of every cut: r(D2) >= r(D1) + slope(D1) (D2 - D1), item by item.
    scen = draw(real, 200, seed=12)
    sd = bd.scenario_data(real, scen)
    rng = np.random.default_rng(1)
    qs = [rng.uniform(0, 1.2, len(sd.offers)) * sd.d.mean(axis=0)[sd.o_item] / 3 for _ in range(2)]
    r1, r2 = (bd.evaluate_recourse(sd, q, np.zeros_like(q)) for q in qs)
    q1, q2 = (np.zeros((sd.a.shape[1], sd.d.shape[1])) for _ in range(2))
    q1[sd.o_sup, sd.o_item], q2[sd.o_sup, sd.o_item] = qs
    delta = sd.a @ (q2 - q1)  # change in delivered units, (N, J)
    assert np.all(r2.item_cost >= r1.item_cost + r1.slope * delta - 1e-6)


def test_one_known_scenario(inst):  # noqa: F811
    scen = Scenarios(np.array([[100.0]]), np.array([[1.0, 1.0]]), np.ones(1))
    res = bd.solve_benders(inst, scen)
    assert res.status == "optimal"
    assert res.objective == pytest.approx(1100.0, rel=1e-3)
    assert _qty(res) == pytest.approx({"S1": 100.0}, rel=1e-3)


def test_hedging_example_matches_the_extensive_form(inst):  # noqa: F811
    scen = Scenarios(
        np.array([[100.0], [100.0]]), np.array([[1.0, 1.0], [0.0, 1.0]]), np.array([0.5, 0.5])
    )
    ef, bn = solve_two_stage(inst, scen), bd.solve_benders(inst, scen, mip_gap=1e-6)
    assert bn.objective == pytest.approx(ef.objective, rel=1e-6)
    assert _qty(bn).get("S2", 0.0) > 0


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.9])
@pytest.mark.parametrize("groups", [1, 7, 60])
def test_same_optimum_as_the_extensive_form(inst, lam, groups):  # noqa: F811
    scen = draw(inst, 60, seed=6)
    ef = solve_two_stage(inst, scen, lam=lam, mip_gap=1e-6)
    bn = bd.solve_benders(inst, scen, lam=lam, n_groups=groups, mip_gap=1e-6)
    assert bn.status == "optimal"
    assert bn.model_objective == pytest.approx(ef.model_objective, rel=1e-5)
    assert bn.lower_bound <= bn.model_objective + 1e-6


def test_share_cap_is_respected(inst):  # noqa: F811
    scen = Scenarios(np.array([[100.0]]), np.array([[1.0, 1.0]]), np.ones(1))
    q = _qty(bd.solve_benders(inst, scen, alpha=0.6))
    assert max(q.values()) <= 0.6 * sum(q.values()) + 1e-6


@pytest.mark.parametrize("lam", [0.0, 0.25])
def test_real_instance_within_the_gap_of_the_extensive_form(real, lam):
    scen = draw(real, 30, seed=30_000)
    ef = solve_two_stage(real, scen, lam=lam, time_limit=120)
    bn = bd.solve_benders(real, scen, lam=lam, time_limit=120)
    assert bn.status == "optimal"
    # Both stop at a 0.1% gap, so their objectives may differ by up to about 0.2%.
    assert bn.model_objective == pytest.approx(ef.model_objective, rel=2e-3)
    # Benders' lower bound must not exceed the extensive form's solution: it is a true bound.
    assert bn.lower_bound <= ef.model_objective * (1 + 1e-6)
    c = ev.to_contract(real, bn.allocation)
    assert c.violations == []


def test_rejects_a_bad_lambda(inst):  # noqa: F811
    with pytest.raises(ValueError):
        bd.solve_benders(inst, draw(inst, 5), lam=1.0)
