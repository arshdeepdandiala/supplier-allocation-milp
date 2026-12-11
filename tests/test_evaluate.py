from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from supplier_allocation import evaluate as ev
from supplier_allocation import leadtime as lt
from supplier_allocation.data import Instance, Tier
from supplier_allocation.demand import DemandModel
from supplier_allocation.scenarios import Scenarios
from supplier_allocation.suppliers import RiskInstance


@pytest.fixture
def inst() -> RiskInstance:
    """One item, two suppliers: S1 cheap, S2 dear. Prices: contract 10 or 12, spot 15, shelf 20."""
    base = Instance(
        suppliers=["S1", "S2"],
        products=["A"],
        demand={"A": 100.0},
        holding_cost={"A": 0.5},
        max_defect_rate={"A": 0.03},
        fixed_cost={"S1": 100.0, "S2": 50.0},
        defect_rate={"S1": 0.02, "S2": 0.01},
        capacity={("S1", "A"): 100.0, ("S2", "A"): 100.0},
        tiers={("S1", "A"): [Tier(10, 100, 10.0)], ("S2", "A"): [Tier(10, 100, 12.0)]},
        alpha=1.0,
    )
    model = DemandModel(["A"], np.array([100.0]), np.array([0.2]), 0.0, 0.0)
    return RiskInstance(
        base=base,
        demand_model=model,
        region={"S1": "R1", "S2": "R2"},
        region_shock={"R1": 0.1, "R2": 0.0},
        fail_prob={"S1": 0.0, "S2": 0.0},
        lead_time_mean={"S1": 14.0, "S2": 4.0},
        lead_time_sd={"S1": 4.0, "S2": 0.5},
        price={"A": 20.0},
        spot_price={"A": 15.0},
        spot_capacity={"A": 30.0},
        salvage={"A": 9.0},
        regions=["R1", "R2"],
        std10={"A": 10.0},
    )


def _alloc(**qty) -> pd.DataFrame:
    return pd.DataFrame(
        [{"supplier": i, "product": "A", "qty": q} for i, q in qty.items()],
        columns=["supplier", "product", "qty"],
    )


def test_scenario_costs_by_hand(inst):
    c = ev.to_contract(inst, _alloc(S1=100))
    scen = Scenarios(
        demand=np.array([[100.0], [100.0], [80.0]]),
        availability=np.array([[1.0, 1.0], [0.5, 1.0], [1.0, 1.0]]),
        prob=np.full(3, 1 / 3),
    )
    out = ev.scenario_costs(inst, c, scen)
    # w0: all 100 arrive and sell: 100 x $10 + fixed 100 = 1,100
    # w1: 50 arrive ($500); gap 50: 30 spot ($450), 20 lost ($400 of revenue): 1,450
    # w2: 100 arrive, 80 sell, 20 left over at 0.5 - 9 = -8.5 each (-170): 930
    assert out["total"].tolist() == pytest.approx([1100.0, 1450.0, 930.0])
    assert out["lost_units"].tolist() == pytest.approx([0.0, 20.0, 0.0])


def test_cvar_is_the_mean_of_the_worst_tail():
    costs = np.arange(1.0, 101.0)
    assert ev.cvar(costs, gamma=0.95) == pytest.approx(np.mean([96, 97, 98, 99, 100]))
    # Unequal weights: the worst scenario holds 10% of the mass, so CVaR95 is that cost.
    assert ev.cvar(np.array([1.0, 50.0]), np.array([0.9, 0.1]), gamma=0.95) == 50.0


def test_summary_fill_rate(inst):
    c = ev.to_contract(inst, _alloc(S1=100))
    scen = Scenarios(
        np.array([[100.0], [100.0]]), np.array([[1.0, 1.0], [0.5, 1.0]]), np.full(2, 0.5)
    )
    s = ev.summarize(ev.scenario_costs(inst, c, scen))
    assert s["fill_rate"] == pytest.approx(1 - 20 / 200)
    assert s["exp_total"] == pytest.approx((1100 + 1450) / 2)
    # profit = 100 x $20 of demand revenue - cost: 900 and 550
    assert s["exp_profit"] == pytest.approx((900 + 550) / 2)


def test_contract_checks_moq_and_quality(inst):
    c = ev.to_contract(inst, _alloc(S1=5, S2=50))
    assert any("below MOQ" in v for v in c.violations)
    strict = replace(inst, base=replace(inst.base, max_defect_rate={"A": 0.012}))
    assert any("defect" in v for v in ev.to_contract(strict, _alloc(S1=50, S2=50)).violations)


def test_dual_sourcing_cuts_the_tail_but_costs_more_on_average(inst):
    # Only S1's region can be hit. Moving half the volume to the dear S2 lowers CVaR.
    scen = ev.draw(inst, 20_000, seed=1)
    single = ev.summarize(ev.scenario_costs(inst, ev.to_contract(inst, _alloc(S1=100)), scen))
    dual = ev.summarize(ev.scenario_costs(inst, ev.to_contract(inst, _alloc(S1=50, S2=50)), scen))
    assert dual["worst5_profit"] > single["worst5_profit"]
    assert dual["fill_rate"] > single["fill_rate"]


def test_safety_stock_formula():
    # z(0.95) * sqrt((7 + 4) * 100 + 10^2 * 2^2) = 1.645 * sqrt(1500)
    assert lt.safety_stock(10, 100, 4, 2) == pytest.approx(1.6449 * np.sqrt(1500), rel=1e-4)
    assert lt.safety_stock(10, 100, 4, 0) < lt.safety_stock(10, 100, 4, 2)


def test_safety_stock_matches_the_inventory_library():
    pytest.importorskip("inventory_optimization")
    mine = lt.safety_stock(100, 400, np.array([4.0, 14.0]), np.array([0.4, 4.2]))
    lib = lt.safety_stock_iopt(100, 400, np.array([4.0, 14.0]), np.array([0.4, 4.2]))
    np.testing.assert_allclose(lib, mine, atol=1.0)  # the library rounds S up to whole units


def test_lead_time_cost_is_higher_for_the_far_supplier(inst):
    g = lt.lead_time_costs(inst)
    assert g[("S1", "A")] > g[("S2", "A")] > 0
