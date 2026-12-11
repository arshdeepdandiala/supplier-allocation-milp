import pytest

from supplier_allocation.data import Instance, Tier


@pytest.fixture
def tiny_instance() -> Instance:
    """Two suppliers, one product; small enough to check every number by hand.

    S1 is cheaper but holds only 60 of the 100 units of demand.
    """
    return Instance(
        suppliers=["S1", "S2"],
        products=["P1"],
        demand={"P1": 100.0},
        holding_cost={"P1": 1.0},
        max_defect_rate={"P1": 0.05},
        fixed_cost={"S1": 50.0, "S2": 30.0},
        defect_rate={"S1": 0.04, "S2": 0.01},
        capacity={("S1", "P1"): 60.0, ("S2", "P1"): 100.0},
        tiers={
            ("S1", "P1"): [Tier(10, 50, 10.0), Tier(50, 60, 9.0)],
            ("S2", "P1"): [Tier(20, 50, 11.0), Tier(50, 100, 10.5)],
        },
        alpha=1.0,
        beta=1.25,
    )
