from supplier_allocation.data import (
    Tier,
    generate_instance,
    load_instance,
    save_instance,
    tier_for_quantity,
)


def test_generator_is_reproducible() -> None:
    assert generate_instance(seed=7) == generate_instance(seed=7)
    assert generate_instance(seed=7) != generate_instance(seed=8)


def test_every_product_has_at_least_three_suppliers() -> None:
    inst = generate_instance(seed=42)
    for j in inst.products:
        assert len(inst.suppliers_for(j)) >= 3


def test_tiers_are_contiguous_and_get_cheaper() -> None:
    inst = generate_instance(seed=42)
    for key, tiers in inst.tiers.items():
        assert tiers, key
        for lower, upper in zip(tiers, tiers[1:], strict=False):
            assert lower.max_qty == upper.min_qty
            assert upper.unit_price < lower.unit_price
        assert tiers[-1].max_qty <= inst.capacity[key]


def test_tier_lookup_picks_cheaper_tier_at_a_break() -> None:
    tiers = [Tier(10, 50, 10.0), Tier(50, 60, 9.0)]
    assert tier_for_quantity(tiers, 5) is None  # below MOQ
    assert tier_for_quantity(tiers, 30).unit_price == 10.0
    assert tier_for_quantity(tiers, 50).unit_price == 9.0  # all-units break
    assert tier_for_quantity(tiers, 61) is None  # above capacity


def test_csv_round_trip(tmp_path) -> None:
    inst = generate_instance(seed=3)
    save_instance(inst, tmp_path)
    loaded = load_instance(tmp_path)
    assert loaded.offers == inst.offers
    assert loaded.demand == inst.demand
    for key in inst.offers:
        assert loaded.tiers[key] == inst.tiers[key]
