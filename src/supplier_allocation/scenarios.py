"""Scenario draws for the two-stage model: quarterly demand and supplier availability.

Availability ``a_iw`` is the share of supplier i's contracted quantity that arrives in
scenario w. A supplier is disrupted when its region has a shock or it fails on its own; a
disrupted supplier delivers ``U(lo, hi)`` of its contract (each supplier draws its own share),
anyone else delivers in full.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from supplier_allocation.suppliers import RiskInstance


@dataclass(frozen=True)
class Scenarios:
    demand: np.ndarray  # (n, items), d_jw
    availability: np.ndarray  # (n, suppliers), a_iw
    prob: np.ndarray  # (n,), p_w

    @property
    def n(self) -> int:
        return len(self.prob)


def draw_availability(inst: RiskInstance, rng: np.random.Generator, n: int) -> np.ndarray:
    """Draw (n, suppliers) delivered shares with regional common causes."""
    shock = {r: rng.random(n) < inst.region_shock[r] for r in inst.regions}
    columns = []
    for i in inst.suppliers:
        hit = shock[inst.region[i]] | (rng.random(n) < inst.fail_prob[i])
        share = rng.uniform(*inst.partial, size=n)
        columns.append(np.where(hit, share, 1.0))
    return np.stack(columns, axis=1)


def draw(inst: RiskInstance, n: int, seed: int = 0) -> Scenarios:
    """Draw ``n`` equally likely scenarios. The same seed gives the same scenarios."""
    rng = np.random.default_rng(seed)
    demand = inst.demand_model.sample(rng, n)
    availability = draw_availability(inst, rng, n)
    return Scenarios(demand=demand, availability=availability, prob=np.full(n, 1.0 / n))
