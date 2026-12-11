"""Instance data: the synthetic supplier generator, CSV export and loader.

Every number the model uses comes from here, so the generator's assumptions are
documented in one place (see data/README.md). Names follow the README formulation:
suppliers I, products J, price tiers K_ij, demand d_j, and so on.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Tier:
    """One all-units price tier: every unit costs `unit_price` when L <= qty <= U."""

    min_qty: float  # L_ijk (the first tier's L is the minimum order quantity)
    max_qty: float  # U_ijk
    unit_price: float  # c_ijk


@dataclass(frozen=True)
class Instance:
    """All sets and parameters of one supplier allocation problem."""

    suppliers: list[str]  # I
    products: list[str]  # J
    demand: dict[str, float]  # d_j
    holding_cost: dict[str, float]  # h_j
    max_defect_rate: dict[str, float]  # q-bar_j
    fixed_cost: dict[str, float]  # f_i
    defect_rate: dict[str, float]  # q_i
    capacity: dict[tuple[str, str], float]  # cap_ij, only for offered pairs
    tiers: dict[tuple[str, str], list[Tier]]  # K_ij, cheapest tier last
    alpha: float = 0.6  # max share of a product's purchase from one supplier
    beta: float = 1.25  # max purchase as a multiple of demand
    unit_extra: dict[tuple[str, str], float] = field(default_factory=dict)  # g_ij, v2 only

    @property
    def offers(self) -> list[tuple[str, str]]:
        """(supplier, product) pairs that have a price list."""
        return sorted(self.tiers)

    def suppliers_for(self, product: str) -> list[str]:
        return [i for (i, j) in self.offers if j == product]


def tier_for_quantity(tiers: list[Tier], qty: float) -> Tier | None:
    """Return the cheapest tier whose range contains `qty`, or None below the MOQ."""
    tol = 1e-6 * max(1.0, qty)  # solver output can sit a hair outside a bound
    matching = [t for t in tiers if t.min_qty - tol <= qty <= t.max_qty + tol]
    return min(matching, key=lambda t: t.unit_price) if matching else None


def _round_to(x: float, step: int) -> int:
    return int(max(step, round(x / step) * step))


def generate_instance(
    n_suppliers: int = 6,
    n_products: int = 4,
    seed: int = 42,
    alpha: float = 0.6,
    beta: float = 1.25,
) -> Instance:
    """Build a reproducible synthetic instance. See data/README.md for the assumptions."""
    rng = np.random.default_rng(seed)
    suppliers = [f"S{i + 1}" for i in range(n_suppliers)]
    products = [f"P{j + 1}" for j in range(n_products)]

    # Supplier traits: cheaper suppliers tend to have worse quality.
    price_factor = {i: rng.uniform(0.90, 1.15) for i in suppliers}
    defect_rate = {}
    for i in suppliers:
        raw = 0.045 - 0.12 * (price_factor[i] - 0.90) + rng.normal(0, 0.004)
        defect_rate[i] = float(np.clip(raw, 0.005, 0.05))
    fixed_cost = {i: float(_round_to(rng.uniform(500, 2000), 50)) for i in suppliers}

    base_price = {j: float(rng.uniform(20, 100)) for j in products}
    demand = {j: float(_round_to(rng.uniform(800, 3000), 10)) for j in products}
    holding_cost = {j: round(0.05 * base_price[j], 2) for j in products}
    max_defect_rate = {j: 0.03 for j in products}

    capacity: dict[tuple[str, str], float] = {}
    tiers: dict[tuple[str, str], list[Tier]] = {}
    for j in products:
        # Each product is offered by a random subset of at least 3 suppliers.
        offered = [i for i in suppliers if rng.random() < 0.8]
        while len(offered) < 3:
            extra = rng.choice([i for i in suppliers if i not in offered])
            offered.append(str(extra))
        for i in sorted(offered):
            d = demand[j]
            cap = float(_round_to(rng.uniform(0.4, 0.9) * d, 10))
            moq = float(_round_to(rng.uniform(0.03, 0.08) * d, 10))
            break_2 = float(_round_to(rng.uniform(0.20, 0.35) * d, 100))
            break_3 = float(_round_to(rng.uniform(0.40, 0.70) * d, 100))
            price_1 = round(base_price[j] * price_factor[i], 2)
            price_2 = round(price_1 * (1 - rng.uniform(0.04, 0.08)), 2)
            price_3 = round(price_1 * (1 - rng.uniform(0.08, 0.15)), 2)
            # Clip breaks to capacity; drop tiers the supplier can never reach.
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

    return Instance(
        suppliers=suppliers,
        products=products,
        demand=demand,
        holding_cost=holding_cost,
        max_defect_rate=max_defect_rate,
        fixed_cost=fixed_cost,
        defect_rate=defect_rate,
        capacity=capacity,
        tiers=tiers,
        alpha=alpha,
        beta=beta,
    )


def save_instance(inst: Instance, out_dir: Path) -> None:
    """Write the instance as three tidy CSVs (suppliers, products, offers)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "supplier": inst.suppliers,
            "fixed_cost": [inst.fixed_cost[i] for i in inst.suppliers],
            "defect_rate": [round(inst.defect_rate[i], 4) for i in inst.suppliers],
        }
    ).to_csv(out_dir / "suppliers.csv", index=False)
    pd.DataFrame(
        {
            "product": inst.products,
            "demand": [inst.demand[j] for j in inst.products],
            "holding_cost": [inst.holding_cost[j] for j in inst.products],
            "max_defect_rate": [inst.max_defect_rate[j] for j in inst.products],
        }
    ).to_csv(out_dir / "products.csv", index=False)
    rows = [
        {
            "supplier": i,
            "product": j,
            "tier": k + 1,
            "min_qty": t.min_qty,
            "max_qty": t.max_qty,
            "unit_price": t.unit_price,
            "capacity": inst.capacity[(i, j)],
        }
        for (i, j) in inst.offers
        for k, t in enumerate(inst.tiers[(i, j)])
    ]
    pd.DataFrame(rows).to_csv(out_dir / "offers.csv", index=False)


def load_instance(in_dir: Path, alpha: float = 0.6, beta: float = 1.25) -> Instance:
    """Read the CSVs written by `save_instance` back into an Instance."""
    sup = pd.read_csv(in_dir / "suppliers.csv")
    prod = pd.read_csv(in_dir / "products.csv")
    off = pd.read_csv(in_dir / "offers.csv").sort_values(["supplier", "product", "tier"])
    tiers: dict[tuple[str, str], list[Tier]] = {}
    capacity: dict[tuple[str, str], float] = {}
    for (i, j), grp in off.groupby(["supplier", "product"]):
        tiers[(i, j)] = [
            Tier(float(r.min_qty), float(r.max_qty), float(r.unit_price)) for r in grp.itertuples()
        ]
        capacity[(i, j)] = float(grp["capacity"].iloc[0])
    return Instance(
        suppliers=list(sup["supplier"]),
        products=list(prod["product"]),
        demand=dict(zip(prod["product"], prod["demand"].astype(float), strict=True)),
        holding_cost=dict(zip(prod["product"], prod["holding_cost"].astype(float), strict=True)),
        max_defect_rate=dict(
            zip(prod["product"], prod["max_defect_rate"].astype(float), strict=True)
        ),
        fixed_cost=dict(zip(sup["supplier"], sup["fixed_cost"].astype(float), strict=True)),
        defect_rate=dict(zip(sup["supplier"], sup["defect_rate"].astype(float), strict=True)),
        capacity=capacity,
        tiers=tiers,
        alpha=alpha,
        beta=beta,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic supplier instance.")
    parser.add_argument("--suppliers", type=int, default=6)
    parser.add_argument("--products", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    inst = generate_instance(args.suppliers, args.products, args.seed)
    save_instance(inst, args.out)
    print(f"Wrote {len(inst.offers)} offers for {len(inst.products)} products to {args.out}")


if __name__ == "__main__":
    main()
