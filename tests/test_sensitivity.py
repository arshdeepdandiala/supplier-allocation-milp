import numpy as np
import pytest

from supplier_allocation import sensitivity as sn
from supplier_allocation.leadtime import safety_stock

from .test_evaluate import inst  # noqa: F401


def test_variants_change_one_thing_each(inst):  # noqa: F811
    v = sn.variants(inst)
    assert v["Base"] is inst
    assert v["Leftovers worth 60%"].salvage["A"] == pytest.approx(inst.salvage["A"] / 0.9 * 0.6)
    assert v["Demand spread x1.5"].demand_model.sigma[0] == pytest.approx(0.3)
    assert v["Common-cause risk only"].fail_prob == {"S1": 0.0, "S2": 0.0}
    assert v["Spot premium 50%"].spot_price["A"] == pytest.approx(15.0 / 1.25 * 1.5)
    assert v["Spot capacity halved"].spot_capacity["A"] == 15.0


def test_blend_of_one_supplier_matches_the_formula():
    rng = np.random.default_rng(0)
    # One supplier, lead time 10 +- 0: no rounding effect, so simulation = closed form
    sim = sn.blended_safety_stock(np.array([1.0]), np.array([10.0]), np.array([0.0]), 50, 400, rng)
    assert sim == pytest.approx(float(safety_stock(50, 400, 10.0, 0.0)), rel=0.02)


def test_blend_of_two_lead_times_needs_more_than_the_weighted_average():
    rng = np.random.default_rng(1)
    lm, ls = np.array([4.0, 14.0]), np.array([0.0, 0.0])
    linear = float(np.array([0.5, 0.5]) @ safety_stock(50, 400, lm, ls))
    blended = sn.blended_safety_stock(np.array([0.5, 0.5]), lm, ls, 50, 400, rng)
    assert blended > linear
