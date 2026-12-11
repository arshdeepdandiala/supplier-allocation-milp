"""v2 supplier generator: price tiers plus lead times and disruption risk.

No public dataset has supplier prices, capacities and failure rates, so suppliers are synthetic.
Items and demand are real (``demand.py``). Every assumption is listed in ``data/README.md``.

The trade-off built in on purpose: a cheaper supplier tends to be farther away, so it has a
longer and less reliable lead time, a higher chance of failing in a quarter, and worse quality.
Suppliers sit in regions, and a regional shock (a storm, a port strike) hits all of a region's
suppliers in the same quarter.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from supplier_allocation.data import Instance, Tier, _round_to
from supplier_allocation.demand import OUT_DIR, DemandModel, load_demand_model

COST_SHARE = 0.70  # unit cost as a share of the shelf price (same as repos 2 and 3)
HOLDING_RATE = 0.25  # per year, share of unit cost
SPOT_PREMIUM = 0.25  # spot price over the item's best contract list price
SPOT_SHARE = 0.50  # spot market can supply this share of mean quarterly demand
SALVAGE_SHARE = 0.90  # leftover units are worth this share of the cheapest contract price


@dataclass(frozen=True)
class RiskInstance:
    """Everything the v2 models need. ``base`` holds v1's sets, tiers, capacities and quality."""

    base: Instance  # demand = mean quarterly demand, so v1's model gives the EV solution
    demand_model: DemandModel
    region: dict[str, str]  # supplier -> region
    region_shock: dict[str, float]  # region -> probability of a shock in a quarter
    fail_prob: dict[str, float]  # supplier -> probability of failing on its own in a quarter
    lead_time_mean: dict[str, float]  # days
    lead_time_sd: dict[str, float]  # days
    price: dict[str, float]  # shelf price per item, the revenue lost per unit short
    spot_price: dict[str, float]
    spot_capacity: dict[str, float]
    salvage: dict[str, float]  # value of a leftover unit at quarter end
    std10: dict[str, float] = field(default_factory=dict)  # engine 10-day std, for g_ij
    partial: tuple[float, float] = (0.0, 0.6)  # share delivered when disrupted ~ U(lo, hi)
    regions: list[str] = field(default_factory=list)

    @property
    def suppliers(self) -> list[str]:
        return self.base.suppliers

    @property
    def items(self) -> list[str]:
        return self.base.products


def generate_suppliers(
    model: DemandModel,
    price: dict[str, float],
    n_suppliers: int = 8,
    n_regions: int = 3,
    seed: int = 7,
) -> RiskInstance:
    """Build a reproducible supplier pool for the items in ``model``."""
    rng = np.random.default_rng(seed)
    suppliers = [f"S{i + 1}" for i in range(n_suppliers)]
    regions = [f"R{r + 1}" for r in range(n_regions)]
    items = model.items
    mean = dict(zip(items, model.mean, strict=True))

    # Regions: every region gets at least two suppliers when there are enough of them.
    order = rng.permutation(np.resize(np.arange(n_regions), n_suppliers))
    region = {i: regions[r] for i, r in zip(suppliers, order, strict=True)}
    region_shock = {r: round(float(rng.uniform(0.03, 0.08)), 3) for r in regions}

    # Supplier traits, all driven by how cheap the supplier is (factor 0.92 cheap .. 1.10 dear).
    factor = {i: float(rng.uniform(0.92, 1.10)) for i in suppliers}
    cheapness = {i: (1.10 - factor[i]) / 0.18 for i in suppliers}  # 0 dear .. 1 cheap
    defect_rate = {
        i: float(np.clip(0.01 + 0.03 * cheapness[i] + rng.normal(0, 0.004), 0.005, 0.05))
        for i in suppliers
    }
    lead_time_mean = {i: float(round(4 + 10 * cheapness[i] + rng.uniform(0, 2))) for i in suppliers}
    lead_time_sd = {i: round(lead_time_mean[i] * (0.1 + 0.3 * cheapness[i]), 1) for i in suppliers}
    fail_prob = {
        i: round(float(0.02 + 0.06 * cheapness[i] + rng.uniform(0, 0.01)), 3) for i in suppliers
    }
    fixed_cost = {i: float(_round_to(rng.uniform(500, 2000), 50)) for i in suppliers}

    unit_cost = {j: COST_SHARE * price[j] for j in items}
    capacity: dict[tuple[str, str], float] = {}
    tiers: dict[tuple[str, str], list[Tier]] = {}
    for j in items:
        offered = [i for i in suppliers if rng.random() < 0.6]
        while len(offered) < 3:
            offered.append(str(rng.choice([i for i in suppliers if i not in offered])))
        d = mean[j]
        for i in sorted(offered):
            cap = float(_round_to(rng.uniform(0.4, 0.9) * d, 10))
            moq = float(_round_to(rng.uniform(0.03, 0.08) * d, 10))
            break_2 = float(_round_to(rng.uniform(0.20, 0.35) * d, 10))
            break_3 = float(_round_to(rng.uniform(0.40, 0.70) * d, 10))
            price_1 = round(unit_cost[j] * factor[i], 4)
            price_2 = round(price_1 * (1 - rng.uniform(0.03, 0.06)), 4)
            price_3 = round(price_1 * (1 - rng.uniform(0.06, 0.10)), 4)
            candidate = [
                Tier(moq, break_2, price_1),
                Tier(break_2, break_3, price_2),
                Tier(break_3, cap, price_3),
            ]
            capacity[(i, j)] = cap
            tiers[(i, j)] = [
                Tier(t.min_qty, min(t.max_qty, cap), t.unit_price)
                for t in candidate
                if t.min_qty < min(t.max_qty, cap)
            ]

    list_price = {
        j: min(tiers[(i, jj)][0].unit_price for (i, jj) in tiers if jj == j) for j in items
    }
    best_price = {
        j: min(t.unit_price for (i, jj) in tiers if jj == j for t in tiers[(i, jj)]) for j in items
    }
    base = Instance(
        suppliers=suppliers,
        products=items,
        demand={j: round(mean[j], 1) for j in items},
        holding_cost={j: round(HOLDING_RATE / 4 * unit_cost[j], 4) for j in items},
        max_defect_rate={j: 0.03 for j in items},
        fixed_cost=fixed_cost,
        defect_rate=defect_rate,
        capacity=capacity,
        tiers=tiers,
        alpha=1.0,
        beta=1.25,
    )
    return RiskInstance(
        base=base,
        demand_model=model,
        region=region,
        region_shock=region_shock,
        fail_prob=fail_prob,
        lead_time_mean=lead_time_mean,
        lead_time_sd=lead_time_sd,
        price=dict(price),
        spot_price={j: round((1 + SPOT_PREMIUM) * list_price[j], 4) for j in items},
        spot_capacity={j: float(_round_to(SPOT_SHARE * mean[j], 10)) for j in items},
        salvage={j: round(SALVAGE_SHARE * best_price[j], 4) for j in items},
        regions=regions,
    )


def save_suppliers(inst: RiskInstance, out_dir: Path = OUT_DIR) -> None:
    """Write ``suppliers.csv``, ``regions.csv``, ``offers.csv`` and ``item_costs.csv``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    b = inst.base
    pd.DataFrame(
        {
            "supplier": b.suppliers,
            "region": [inst.region[i] for i in b.suppliers],
            "fixed_cost": [b.fixed_cost[i] for i in b.suppliers],
            "defect_rate": [round(b.defect_rate[i], 4) for i in b.suppliers],
            "lead_time_mean": [inst.lead_time_mean[i] for i in b.suppliers],
            "lead_time_sd": [inst.lead_time_sd[i] for i in b.suppliers],
            "fail_prob": [inst.fail_prob[i] for i in b.suppliers],
        }
    ).to_csv(out_dir / "suppliers.csv", index=False)
    pd.DataFrame(
        {"region": inst.regions, "shock_prob": [inst.region_shock[r] for r in inst.regions]}
    ).to_csv(out_dir / "regions.csv", index=False)
    pd.DataFrame(
        {
            "item": b.products,
            "holding_cost": [b.holding_cost[j] for j in b.products],
            "max_defect_rate": [b.max_defect_rate[j] for j in b.products],
            "spot_price": [inst.spot_price[j] for j in b.products],
            "spot_capacity": [inst.spot_capacity[j] for j in b.products],
            "salvage": [inst.salvage[j] for j in b.products],
        }
    ).to_csv(out_dir / "item_costs.csv", index=False)
    pd.DataFrame(
        [
            {
                "supplier": i,
                "item": j,
                "tier": k + 1,
                "min_qty": t.min_qty,
                "max_qty": t.max_qty,
                "unit_price": t.unit_price,
                "capacity": b.capacity[(i, j)],
            }
            for (i, j) in b.offers
            for k, t in enumerate(b.tiers[(i, j)])
        ]
    ).to_csv(out_dir / "offers.csv", index=False)


def load_risk_instance(in_dir: Path = OUT_DIR) -> RiskInstance:
    """Read the files written by ``demand.save_items`` and ``save_suppliers``."""
    model = load_demand_model(in_dir)
    items = pd.read_csv(in_dir / "items.csv").set_index("item")
    sup = pd.read_csv(in_dir / "suppliers.csv").set_index("supplier")
    reg = pd.read_csv(in_dir / "regions.csv").set_index("region")
    cost = pd.read_csv(in_dir / "item_costs.csv").set_index("item")
    off = pd.read_csv(in_dir / "offers.csv").sort_values(["supplier", "item", "tier"])
    tiers: dict[tuple[str, str], list[Tier]] = {}
    capacity: dict[tuple[str, str], float] = {}
    for (i, j), grp in off.groupby(["supplier", "item"]):
        tiers[(i, j)] = [
            Tier(float(r.min_qty), float(r.max_qty), float(r.unit_price)) for r in grp.itertuples()
        ]
        capacity[(i, j)] = float(grp["capacity"].iloc[0])
    names = model.items
    base = Instance(
        suppliers=list(sup.index),
        products=names,
        demand={j: round(float(m), 1) for j, m in zip(names, model.mean, strict=True)},
        holding_cost=cost["holding_cost"].astype(float).to_dict(),
        max_defect_rate=cost["max_defect_rate"].astype(float).to_dict(),
        fixed_cost=sup["fixed_cost"].astype(float).to_dict(),
        defect_rate=sup["defect_rate"].astype(float).to_dict(),
        capacity=capacity,
        tiers=tiers,
        alpha=1.0,
        beta=1.25,
    )
    return RiskInstance(
        base=base,
        demand_model=model,
        region=sup["region"].to_dict(),
        region_shock=reg["shock_prob"].astype(float).to_dict(),
        fail_prob=sup["fail_prob"].astype(float).to_dict(),
        lead_time_mean=sup["lead_time_mean"].astype(float).to_dict(),
        lead_time_sd=sup["lead_time_sd"].astype(float).to_dict(),
        price=items["price"].astype(float).to_dict(),
        std10=items["std10"].astype(float).to_dict() if "std10" in items else {},
        spot_price=cost["spot_price"].astype(float).to_dict(),
        spot_capacity=cost["spot_capacity"].astype(float).to_dict(),
        salvage=cost["salvage"].astype(float).to_dict(),
        regions=list(reg.index),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the v2 supplier pool.")
    parser.add_argument("--suppliers", type=int, default=8)
    parser.add_argument("--regions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    model = load_demand_model()
    price = pd.read_csv(OUT_DIR / "items.csv").set_index("item")["price"].to_dict()
    inst = generate_suppliers(model, price, args.suppliers, args.regions, args.seed)
    save_suppliers(inst)
    print(
        f"Wrote {len(inst.suppliers)} suppliers in {len(inst.regions)} regions, "
        f"{len(inst.base.offers)} offers for {len(inst.items)} items to {OUT_DIR}"
    )


if __name__ == "__main__":
    main()
