import pytest

from supplier_allocation.analysis import POLICIES, compare_policies, evaluate_allocation, sweep
from supplier_allocation.baseline import careful_buyer
from supplier_allocation.data import generate_instance
from supplier_allocation.solve import solve


def test_careful_buyer_follows_the_rules_on_the_base_instance() -> None:
    inst = generate_instance(seed=42)
    assert evaluate_allocation(inst, careful_buyer(inst)).feasible


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_milp_never_costs_more_than_a_feasible_careful_buyer(seed: int) -> None:
    # Whenever the careful buyer's plan follows every rule, it is a feasible MILP
    # solution, so the optimum can only be cheaper or equal.
    inst = generate_instance(seed=seed)
    careful = evaluate_allocation(inst, careful_buyer(inst))
    result = solve(inst)
    if careful.feasible:
        assert result.objective <= careful.total_cost + 1e-6


def test_compare_policies_has_one_row_per_policy() -> None:
    table = compare_policies(generate_instance(seed=42))
    assert list(table["policy"]) == list(POLICIES)
    milp = table.set_index("policy").loc["MILP"]
    assert milp["rules_broken"] == 0


def test_sweep_rejects_unknown_parameter() -> None:
    with pytest.raises(ValueError):
        sweep(generate_instance(seed=42), "colour", [1.0])
