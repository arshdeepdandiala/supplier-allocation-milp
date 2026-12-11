import pandas as pd
import pytest

from supplier_allocation.analysis import evaluate_allocation
from supplier_allocation.baseline import cheapest_first
from supplier_allocation.data import generate_instance


def test_baseline_on_tiny_instance(tiny_instance) -> None:
    alloc = cheapest_first(tiny_instance)
    qty = dict(zip(alloc["supplier"], alloc["qty"], strict=True))
    # S1 is cheaper, so it is filled to capacity (60); S2 takes the remaining 40.
    assert qty == {"S1": 60.0, "S2": 40.0}

    ev = evaluate_allocation(tiny_instance, alloc)
    # 60 x 9.0 (S1 tier 2) + 40 x 11.0 (S2 tier 1) = 540 + 440; fixed 50 + 30.
    assert ev.purchase_cost == pytest.approx(980.0)
    assert ev.fixed_cost == pytest.approx(80.0)
    assert ev.holding_cost == 0.0
    assert ev.total_cost == pytest.approx(1060.0)
    assert ev.feasible


def test_baseline_meets_demand_and_capacity() -> None:
    inst = generate_instance(seed=42)
    alloc = cheapest_first(inst)
    for j in inst.products:
        assert alloc.loc[alloc["product"] == j, "qty"].sum() >= inst.demand[j]
    for row in alloc.itertuples():
        assert row.qty <= inst.capacity[(row.supplier, row.product)]


def test_evaluation_flags_broken_rules(tiny_instance) -> None:
    alloc = pd.DataFrame(
        [{"supplier": "S1", "product": "P1", "qty": 5.0}]  # below MOQ and short of demand
    )
    ev = evaluate_allocation(tiny_instance, alloc)
    assert not ev.feasible
    assert any("below MOQ" in v for v in ev.violations)
    assert any("demand" in v for v in ev.violations)
