from dataclasses import replace
from pathlib import Path

import pytest

from supplier_allocation.analysis import evaluate_allocation
from supplier_allocation.baseline import cheapest_first
from supplier_allocation.data import Instance, Tier, load_instance
from supplier_allocation.solve import solve

DATA = Path(__file__).resolve().parents[1] / "data" / "raw"


def _qty(result) -> dict[str, float]:
    return {r.supplier: r.qty for r in result.allocation.itertuples()}


def test_tiny_optimum_uses_the_discount_break(tiny_instance) -> None:
    # Hand-worked optimum: 50 from S1 at $9 (tier 2 starts at 50) and 50 from S2 at
    # $10.50 (its tier 2 also starts at 50): 450 + 525 + fixed 80 = 1,055.
    # The baseline fills S1 to 60 and pays S2's tier-1 price on 40: 1,060.
    result = solve(tiny_instance)
    assert result.status == "optimal"
    assert result.objective == pytest.approx(1055.0)
    assert _qty(result) == pytest.approx({"S1": 50.0, "S2": 50.0})


def test_overbuying_pays_when_the_discount_beats_holding_cost() -> None:
    # Demand 95. Buying 95 at $10 costs 950; buying 100 at $8 costs 800 + 5 x $1 = 805.
    inst = Instance(
        suppliers=["S1"],
        products=["P1"],
        demand={"P1": 95.0},
        holding_cost={"P1": 1.0},
        max_defect_rate={"P1": 0.05},
        fixed_cost={"S1": 0.0},
        defect_rate={"S1": 0.01},
        capacity={("S1", "P1"): 200.0},
        tiers={("S1", "P1"): [Tier(10, 100, 10.0), Tier(100, 200, 8.0)]},
        alpha=1.0,
        beta=1.25,
    )
    result = solve(inst)
    assert result.objective == pytest.approx(805.0)
    assert result.excess["P1"] == pytest.approx(5.0)


def test_quality_target_drops_the_low_quality_supplier(tiny_instance) -> None:
    # A 2% target allows S1 (4% defects) at most a third of the volume, which no
    # longer pays for its $50 fixed cost. Best is S2 alone: 100 x 10.50 + 30 = 1,080.
    strict = replace(tiny_instance, max_defect_rate={"P1": 0.02})
    result = solve(strict)
    assert result.objective == pytest.approx(1080.0)
    assert result.suppliers_used == ["S2"]


def test_infeasible_instance_is_reported(tiny_instance) -> None:
    # A 40% cap needs three suppliers for 100% of demand; only two exist.
    result = solve(replace(tiny_instance, alpha=0.4))
    assert result.status == "infeasible"
    assert result.objective is None


def test_base_instance_solution_is_feasible_and_matches_evaluator() -> None:
    inst = load_instance(DATA)
    result = solve(inst)
    assert result.status == "optimal"

    ev = evaluate_allocation(inst, result.allocation)
    assert ev.feasible, ev.violations
    # The evaluator and the model must agree on cost.
    assert ev.total_cost == pytest.approx(result.objective, rel=1e-6)


def test_without_share_and_quality_rules_milp_never_loses_to_baseline() -> None:
    # The baseline breaks the share and quality rules, so compare like with like:
    # with those rules switched off, the baseline is a feasible solution, so the
    # optimum can only be cheaper or equal.
    inst = load_instance(DATA)
    relaxed = replace(inst, alpha=1.0, max_defect_rate={j: 1.0 for j in inst.products})
    baseline_cost = evaluate_allocation(relaxed, cheapest_first(relaxed)).total_cost
    assert solve(relaxed).objective <= baseline_cost + 1e-6


def test_lead_time_cost_can_flip_the_choice(tiny_instance) -> None:
    # A per-unit cost on S1 above its price edge sends the volume to S2 where it fits.
    base = solve(tiny_instance)
    costly = replace(tiny_instance, unit_extra={("S1", "P1"): 5.0})
    result = solve(costly)
    assert result.objective > base.objective
    assert _qty(result).get("S1", 0.0) < _qty(base)["S1"]
