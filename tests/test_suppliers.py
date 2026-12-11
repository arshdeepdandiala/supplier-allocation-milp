import numpy as np
import pytest

from supplier_allocation import scenarios as sc
from supplier_allocation import suppliers as sp
from supplier_allocation.demand import DemandModel


@pytest.fixture
def inst() -> sp.RiskInstance:
    model = DemandModel(
        items=["A", "B", "C"],
        level=np.array([5000.0, 1200.0, 300.0]),
        sigma=np.array([0.3, 0.4, 0.5]),
        mu=0.0,
        rho=0.1,
    )
    return sp.generate_suppliers(model, {"A": 2.0, "B": 5.0, "C": 10.0}, n_suppliers=6, seed=3)


def test_generator_is_reproducible(inst):
    again = sp.generate_suppliers(inst.demand_model, inst.price, n_suppliers=6, seed=3)
    assert again == inst


def test_every_item_has_three_suppliers_and_falling_tier_prices(inst):
    for j in inst.items:
        offers = inst.base.suppliers_for(j)
        assert len(offers) >= 3
        for i in offers:
            prices = [t.unit_price for t in inst.base.tiers[(i, j)]]
            assert prices == sorted(prices, reverse=True)
            assert all(t.max_qty <= inst.base.capacity[(i, j)] for t in inst.base.tiers[(i, j)])


def test_cost_ladder_is_consistent(inst):
    for j in inst.items:
        prices = [
            t.unit_price
            for (i, jj) in inst.base.offers
            if jj == j
            for t in inst.base.tiers[(i, jj)]
        ]
        # salvage < cheapest contract price < spot price < shelf price
        assert inst.salvage[j] < min(prices) < inst.spot_price[j] < inst.price[j]


def test_cheaper_suppliers_are_riskier(inst):
    # Built-in trade-off: a lower list price comes with a longer lead time and more failures.
    first = {i: inst.base.tiers[(i, "A")][0].unit_price for i in inst.base.suppliers_for("A")}
    cheap, dear = min(first, key=first.get), max(first, key=first.get)
    assert inst.lead_time_mean[cheap] >= inst.lead_time_mean[dear]
    assert inst.fail_prob[cheap] > inst.fail_prob[dear]


def test_save_and_load_round_trip(tmp_path, inst):
    import pandas as pd

    table = pd.DataFrame(
        {
            "item": inst.items,
            "price": [inst.price[j] for j in inst.items],
            "level": inst.demand_model.level,
            "sigma": inst.demand_model.sigma,
        }
    )
    table.attrs.update(mu=0.0, rho=0.1, origin="2015-05-25")
    from supplier_allocation.demand import save_items

    save_items(table, tmp_path)
    sp.save_suppliers(inst, tmp_path)
    back = sp.load_risk_instance(tmp_path)
    assert back.base.tiers == inst.base.tiers
    assert back.region == inst.region
    assert back.fail_prob == inst.fail_prob
    assert back.spot_price == pytest.approx(inst.spot_price)


def test_scenarios_shapes_and_probabilities(inst):
    s = sc.draw(inst, 500, seed=1)
    assert s.demand.shape == (500, 3)
    assert s.availability.shape == (500, 6)
    assert s.prob.sum() == pytest.approx(1.0)
    assert ((s.availability >= 0) & (s.availability <= 1)).all()
    np.testing.assert_array_equal(sc.draw(inst, 500, seed=1).demand, s.demand)


def test_disruption_rate_combines_region_and_own_failure(inst):
    s = sc.draw(inst, 200_000, seed=2)
    for k, i in enumerate(inst.suppliers):
        expected = 1 - (1 - inst.region_shock[inst.region[i]]) * (1 - inst.fail_prob[i])
        assert (s.availability[:, k] < 1).mean() == pytest.approx(expected, abs=0.003)


def test_suppliers_in_one_region_fail_together(inst):
    s = sc.draw(inst, 200_000, seed=3)
    hit = s.availability < 1
    by_region: dict[str, list[int]] = {}
    for k, i in enumerate(inst.suppliers):
        by_region.setdefault(inst.region[i], []).append(k)
    same = next(ks for ks in by_region.values() if len(ks) >= 2)
    a, b = same[:2]
    other = next(
        k
        for k in range(len(inst.suppliers))
        if inst.region[inst.suppliers[k]] != inst.region[inst.suppliers[a]]
    )
    # Joint failures in a region exceed what independence would give; across regions they do not.
    joint_same = (hit[:, a] & hit[:, b]).mean()
    assert joint_same > 2 * hit[:, a].mean() * hit[:, b].mean()
    joint_other = (hit[:, a] & hit[:, other]).mean()
    assert joint_other == pytest.approx(hit[:, a].mean() * hit[:, other].mean(), abs=0.002)
