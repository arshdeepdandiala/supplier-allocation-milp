"""M7: Benders decomposition by scenario for the two-stage CVaR model.

The extensive form in ``stochastic.py`` copies the second stage once per scenario, so its size
and solve time grow with N. Benders keeps only the first stage (tiers, MOQs, activation, quality,
share cap) in a small master MILP and replaces the scenarios with cuts.

Why the model suits Benders (``docs/v2-benders.md`` has the full argument):

- **Continuous recourse.** Spot buys s, lost sales u and leftovers e are continuous, so the
  recourse cost is convex and piecewise linear in the contract, and LP duality gives valid cuts.
  The integer variables (tiers, suppliers) are all first stage.
- **Complete recourse.** Lost sales absorb any shortfall and leftovers absorb any excess, so
  every contract is feasible in every scenario. Only optimality cuts are needed.
- **The subproblem has a closed form.** Given the contract, each (item, scenario) pair is a
  one-row LP: buy spot up to its cap, lose the rest, carry any excess. Its dual is the slope of
  the cost at the delivered quantity: -b_j (short beyond the spot cap), -cs_j (short within it)
  or h_j - salv_j (excess). So no LP solver runs for the subproblems: one NumPy pass prices
  every scenario and gives every cut coefficient.

CVaR is kept exact. With eta (the VaR level) in the master, the scenario part of the objective,

    Phi(x, eta) = sum_w p_w [ (1 - lam) R_w(X) + lam / (1 - gamma) max(0, L_w(x) - eta) ],

is jointly convex in (x, eta), so it is cut in (x, eta) space. L_w = purchase_w + R_w - rev_w
is the scenario loss (-profit), as in the extensive form's constraint (10). The expected
purchase cost is linear in x, so it stays in the master objective exactly.

Cuts come in two families. The expected recourse is separable by item, so each item (and
group of scenarios) gets its own theta_gj, cut on that item's few offers only; this
disaggregation is what makes the method fast here. The CVaR term couples items within a
scenario, so it gets one phi per scenario, and scenarios found in the loss tail are written into
the master in full (partial decomposition).

The loop: (1) cut the LP relaxation of the master, where cuts are cheap (McDaniel and Devine
1977); then repeat (2) solve the master MILP for a supplier and tier pattern and a lower bound,
and (3) fix that pattern and cut the LP over quantities, which gives the best contract for the
pattern (an upper bound) and many cuts near it, until the bounds meet.

Run: ``python -m supplier_allocation.benders --scenarios 1000 --lam 0.25``.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field

import highspy
import numpy as np
import pandas as pd

from supplier_allocation.evaluate import cvar
from supplier_allocation.model import tight_upper_bound
from supplier_allocation.scenarios import Scenarios
from supplier_allocation.stochastic import GAMMA
from supplier_allocation.suppliers import RiskInstance


@dataclass(frozen=True)
class ScenarioData:
    """The instance and the scenarios as arrays.

    Tier columns t = (i, j, k) carry the integer structure; offer columns o = (i, j) carry the
    contracted quantity X_ij and spend P_ij = sum_k c_ijk x_ijk, which is all the second stage
    sees. Cuts are written on X and P only, so they are 2-3x sparser than on x.
    """

    tiers: list[tuple[str, str, int]]
    offers: list[tuple[str, str]]
    t_offer: np.ndarray  # (T,) offer of each tier column
    t_sup: np.ndarray  # (T,) supplier index of each tier column
    price: np.ndarray  # (T,) c_ijk
    min_qty: np.ndarray  # (T,) L_ijk
    upper: np.ndarray  # (T,) tight big-M U~_ijk
    o_sup: np.ndarray  # (O,) supplier index of each offer
    o_item: np.ndarray  # (O,) item index of each offer
    extra: np.ndarray  # (O,) g_ij, the lead-time cost per unit
    a: np.ndarray  # (N, I) a_iw, delivered share
    d: np.ndarray  # (N, J) d_jw
    p: np.ndarray  # (N,) p_w
    spot_price: np.ndarray  # (J,) cs_j
    spot_cap: np.ndarray  # (J,)
    shelf: np.ndarray  # (J,) b_j, revenue lost per unit short
    leftover: np.ndarray  # (J,) h_j - salv_j (negative: a credit)
    rev: np.ndarray  # (N,) demand revenue, sum_j b_j d_jw


def scenario_data(inst: RiskInstance, scen: Scenarios) -> ScenarioData:
    b = inst.base
    sup_ix = {i: n for n, i in enumerate(b.suppliers)}
    itm_ix = {j: n for n, j in enumerate(b.products)}
    offers = b.offers
    off_ix = {o: n for n, o in enumerate(offers)}
    tiers = [(i, j, k) for (i, j) in offers for k in range(len(b.tiers[(i, j)]))]
    shelf = np.array([inst.price[j] for j in b.products])
    spot_price = np.array([inst.spot_price[j] for j in b.products])
    if np.any(spot_price >= shelf):
        # The closed-form recourse buys spot before losing a sale; it needs cs_j < b_j.
        raise ValueError("spot price must be below the shelf price for every item")
    return ScenarioData(
        tiers=tiers,
        offers=offers,
        t_offer=np.array([off_ix[(i, j)] for i, j, _ in tiers]),
        t_sup=np.array([sup_ix[i] for i, _, _ in tiers]),
        price=np.array([b.tiers[(i, j)][k].unit_price for i, j, k in tiers]),
        min_qty=np.array([b.tiers[(i, j)][k].min_qty for i, j, k in tiers]),
        upper=np.array([tight_upper_bound(b, i, j, k) for i, j, k in tiers]),
        o_sup=np.array([sup_ix[i] for i, _ in offers]),
        o_item=np.array([itm_ix[j] for _, j in offers]),
        extra=np.array([b.unit_extra.get(o, 0.0) for o in offers]),
        a=scen.availability,
        d=scen.demand,
        p=scen.prob,
        spot_price=spot_price,
        spot_cap=np.array([inst.spot_capacity[j] for j in b.products]),
        shelf=shelf,
        leftover=np.array([b.holding_cost[j] - inst.salvage[j] for j in b.products]),
        rev=scen.demand @ shelf,
    )


@dataclass(frozen=True)
class Recourse:
    """Second-stage outcome of one contract in every scenario."""

    purchase: np.ndarray  # (N,) paid on arrival, sum_ij a_iw P_ij
    item_cost: np.ndarray  # (N, J) r_jw: spot + lost sales + leftovers of item j
    slope: np.ndarray  # (N, J) dr_jw / dD_jw, the dual of balance (8)

    @property
    def recourse(self) -> np.ndarray:  # (N,) R_w = sum_j r_jw
        return self.item_cost.sum(axis=1)

    @property
    def cost(self) -> np.ndarray:  # Q_w
        return self.purchase + self.recourse


def evaluate_recourse(sd: ScenarioData, qty: np.ndarray, spend: np.ndarray) -> Recourse:
    """Solve every subproblem in closed form for offer quantities X (O,) and spend P (O,)."""
    n_sup, n_itm = sd.a.shape[1], sd.d.shape[1]
    q = np.zeros((n_sup, n_itm))
    q[sd.o_sup, sd.o_item] = qty
    gap = sd.d - sd.a @ q  # demand - delivered
    short = np.clip(gap, 0.0, None)
    spot = np.minimum(short, sd.spot_cap)
    item_cost = (
        spot * sd.spot_price + (short - spot) * sd.shelf + np.clip(-gap, 0.0, None) * sd.leftover
    )
    slope = np.where(gap > sd.spot_cap, -sd.shelf, np.where(gap > 0.0, -sd.spot_price, sd.leftover))
    paid = np.bincount(sd.o_sup, weights=spend, minlength=n_sup)  # (I,)
    return Recourse(purchase=sd.a @ paid, item_cost=item_cost, slope=slope)


def aggregate(sd: ScenarioData, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tier quantities x (T,) -> offer quantities X (O,) and spend P (O,)."""
    n_o = len(sd.offers)
    return (
        np.bincount(sd.t_offer, weights=x, minlength=n_o),
        np.bincount(sd.t_offer, weights=sd.price * x, minlength=n_o),
    )


def objective_value(
    sd: ScenarioData, x: np.ndarray, y: np.ndarray, fixed: np.ndarray, lam: float, gamma: float
) -> tuple[float, float, float]:
    """Exact objective of a first-stage solution: (model objective, risk-neutral cost, VaR).

    The model objective is first stage + (1 - lam) E[Q] + lam CVaR(L); with the optimal eta
    (the VaR of L), this is what the extensive form minimises.
    """
    qty, spend = aggregate(sd, x)
    rc = evaluate_recourse(sd, qty, spend)
    first = float(fixed @ y + sd.extra @ qty)
    expected = float(sd.p @ rc.cost)
    if lam == 0:
        return first + expected, first + expected, 0.0
    loss = rc.cost - sd.rev
    tail = cvar(loss, sd.p, gamma)
    return (
        first + (1 - lam) * expected + lam * tail,
        first + expected,
        _value_at_risk(loss, sd.p, gamma),
    )


def _value_at_risk(loss: np.ndarray, p: np.ndarray, gamma: float) -> float:
    order = np.argsort(loss)
    cum = np.cumsum(p[order])
    return float(loss[order][min(np.searchsorted(cum, gamma - 1e-12), len(loss) - 1)])


Row = tuple[list[int], list[float], float, float]  # columns, coefficients, lower, upper


def _add_rows(h: highspy.Highs, rows: list[Row]) -> None:
    if not rows:
        return
    starts, idx, val = [], [], []
    for cols, coefs, _, _ in rows:
        starts.append(len(idx))
        idx.extend(cols)
        val.extend(coefs)
    h.addRows(
        len(rows),
        np.array([r[2] for r in rows], dtype=float),
        np.array([r[3] for r in rows], dtype=float),
        len(idx),
        np.array(starts, dtype=np.int32),
        np.array(idx, dtype=np.int32),
        np.array(val, dtype=float),
    )


class _Master:
    """The master problem in HiGHS.

    Columns, in order: x (T), z (T), y (I), X (O), P (O), eta, theta (G x J), phi (H, only
    with CVaR). It holds the first-stage constraints (2)-(7) of the extensive form and the
    cuts found so far.
    """

    def __init__(
        self,
        inst: RiskInstance,
        sd: ScenarioData,
        lam: float,
        alpha: float | None,
        starts: np.ndarray,
        cvar_starts: np.ndarray,
        threads: int | None,
    ) -> None:
        b = inst.base
        self.n_t, self.n_i, self.n_o, self.n_g = (
            len(sd.tiers),
            len(b.suppliers),
            len(sd.offers),
            len(starts),
        )
        n_t, n_i, n_o, n_g = self.n_t, self.n_i, self.n_o, self.n_g
        self.z0, self.y0 = n_t, 2 * n_t
        self.q0 = self.y0 + n_i
        self.s0 = self.q0 + n_o
        self.eta = self.s0 + n_o
        self.n_j = len(b.products)
        self.theta0 = self.eta + 1
        self.phi0 = self.theta0 + n_g * self.n_j
        n_phi = self.n_phi = len(cvar_starts) if lam > 0 else 0
        self.explicit: list[int] = []  # scenarios whose recourse is written out in full
        self.integer = False
        h = self.h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        if threads:
            h.setOptionValue("threads", threads)
        inf = highspy.kHighsInf

        # Objective: first stage + (1 - lam) E[purchase] + lam eta + sum theta + sum phi.
        # E[purchase] = sum_ij E[a_i] P_ij is linear, so it is exact here, not cut.
        mean_a = sd.p @ sd.a
        self.fixed = np.array([b.fixed_cost[i] for i in b.suppliers])
        cost = np.concatenate(
            [
                np.zeros(2 * n_t),
                self.fixed,
                sd.extra,
                (1 - lam) * mean_a[sd.o_sup],
                [lam],
                np.ones(n_g * self.n_j + n_phi),
            ]
        )
        # eta lies between the smallest and largest scenario loss any contract can give
        # (the optimal eta is a quantile of those losses), so these bounds cut nothing off.
        d_max = b.beta * np.array([b.demand[j] for j in b.products])
        worst = sd.price.max() * d_max.sum() + sd.spot_price @ sd.spot_cap
        eta_lo, eta_hi = (-float(sd.rev.max()), float(worst)) if lam > 0 else (0.0, 0.0)
        # theta_gj >= (1 - lam) sum_{w in g} p_w min r_jw: delivered units never exceed
        # beta d_j and r_jw is convex in them, so its minimum is at d_jw or at beta d_j.
        # phi_g >= 0.
        over = np.clip(d_max - sd.d, 0.0, None)
        under = np.clip(sd.d - d_max, 0.0, None)
        spot = np.minimum(under, sd.spot_cap)
        r_min = (
            over * np.minimum(sd.leftover, 0.0) + spot * sd.spot_price + (under - spot) * sd.shelf
        )
        theta_lo = (1 - lam) * np.add.reduceat(sd.p[:, None] * r_min, starts, axis=0).ravel()
        lower = np.concatenate(
            [np.zeros(2 * n_t + n_i + 2 * n_o), [eta_lo], theta_lo, np.zeros(n_phi)]
        )
        upper = np.concatenate(
            [
                sd.upper,
                np.ones(n_t + n_i),
                np.full(2 * n_o, inf),
                [eta_hi],
                np.full(n_g * self.n_j + n_phi, inf),
            ]
        )
        empty = np.array([], dtype=np.int32)
        h.addCols(len(cost), cost, lower, upper, 0, empty, empty, np.array([], dtype=float))

        z0, y0, q0, s0 = self.z0, self.y0, self.q0, self.s0
        rows: list[Row] = []
        for t in range(n_t):
            rows.append(([z0 + t, t], [sd.min_qty[t], -1.0], -inf, 0.0))  # (2) tier floor
            rows.append(([t, z0 + t], [1.0, -sd.upper[t]], -inf, 0.0))  # (2) tier ceiling
            rows.append(([z0 + t, y0 + int(sd.t_sup[t])], [1.0, -1.0], -inf, 0.0))  # (5)
        tiers_of = [np.flatnonzero(sd.t_offer == o).tolist() for o in range(n_o)]
        for o, ts in enumerate(tiers_of):
            rows.append(([z0 + t for t in ts], [1.0] * len(ts), -inf, 1.0))  # (3) one tier
            rows.append(([q0 + o], [1.0], -inf, b.capacity[sd.offers[o]]))  # (4) capacity
            rows.append((ts + [q0 + o], [1.0] * len(ts) + [-1.0], 0.0, 0.0))  # X = sum_k x
            rows.append(  # P = sum_k c x
                (ts + [s0 + o], [float(sd.price[t]) for t in ts] + [-1.0], 0.0, 0.0)
            )
        defect = np.array([b.defect_rate[i] for i in b.suppliers])
        for jn, j in enumerate(b.products):
            os_ = np.flatnonzero(sd.o_item == jn).tolist()
            cols = [q0 + o for o in os_]
            rows.append((cols, [1.0] * len(os_), -inf, b.beta * b.demand[j]))  # (7)
            q = [defect[sd.o_sup[o]] - b.max_defect_rate[j] for o in os_]
            rows.append((cols, q, -inf, 0.0))  # quality target
            if alpha is not None:  # (6) X_ij <= alpha sum_i' X_i'j
                for o in os_:
                    rows.append((cols, [float(oo == o) - alpha for oo in os_], -inf, 0.0))
        _add_rows(h, rows)

    def add_explicit(self, w: int, sd: ScenarioData, k: float) -> None:
        """Write scenario w's recourse into the master: s, u, e for every item, and

            phi_w >= k p_w (sum_i a_iw P_i + sum_j (cs_j s_j + b_j u_j + (h_j - salv_j) e_j)
                            - rev_w - eta),   a_w X_.j + s_j + u_j - e_j = d_jw.

        Its CVaR term is then exact in the master instead of cut. Needs one phi per scenario.
        """
        h, n_j, inf = self.h, self.n_j, highspy.kHighsInf
        c0 = h.getNumCol()  # s_j = c0 + j, u_j = c0 + n_j + j, e_j = c0 + 2 n_j + j
        lo = np.zeros(3 * n_j)
        hi = np.concatenate([sd.spot_cap, np.full(2 * n_j, inf)])
        empty = np.array([], dtype=np.int32)
        h.addCols(3 * n_j, np.zeros(3 * n_j), lo, hi, 0, empty, empty, np.array([], dtype=float))
        a = sd.a[w]
        rows: list[Row] = []
        for j in range(n_j):
            os_ = np.flatnonzero(sd.o_item == j)
            cols = [self.q0 + int(o) for o in os_] + [c0 + j, c0 + n_j + j, c0 + 2 * n_j + j]
            coefs = [float(a[sd.o_sup[o]]) for o in os_] + [1.0, 1.0, -1.0]
            rows.append((cols, coefs, float(sd.d[w, j]), float(sd.d[w, j])))
        kp = k * sd.p[w]
        cols = (
            [self.s0 + o for o in range(self.n_o)]
            + list(range(c0, c0 + 3 * n_j))
            + [self.eta, self.phi0 + w]
        )
        coefs = np.concatenate(
            [-kp * a[sd.o_sup], -kp * sd.spot_price, -kp * sd.shelf, -kp * sd.leftover, [kp, 1.0]]
        )
        rows.append((cols, coefs.tolist(), float(-kp * sd.rev[w]), inf))
        _add_rows(h, rows)
        self.explicit.append(w)

    @property
    def binaries(self) -> slice:
        return slice(self.z0, self.q0)

    def set_integer(self, on: bool) -> None:
        self.integer = on
        idx = np.arange(self.z0, self.q0, dtype=np.int32)
        kind = highspy.HighsVarType.kInteger if on else highspy.HighsVarType.kContinuous
        self.h.changeColsIntegrality(len(idx), idx, np.full(len(idx), kind.value, np.uint8))

    def fix_binaries(self, values: np.ndarray | None) -> None:
        """Fix z and y to ``values`` (None frees them to [0, 1])."""
        idx = np.arange(self.z0, self.q0, dtype=np.int32)
        lo = np.zeros(len(idx)) if values is None else values
        hi = np.ones(len(idx)) if values is None else values
        self.h.changeColsBounds(len(idx), idx, lo, hi)


@dataclass
class BendersResult:
    status: str
    objective: float | None  # in-sample first stage + E[Q], as TwoStageResult.objective
    model_objective: float | None  # what was minimised (lam-weighted)
    lower_bound: float
    gap: float | None
    allocation: pd.DataFrame
    suppliers_used: list[str]
    solve_seconds: float
    master_seconds: float  # HiGHS time on the master (LP and MILP)
    cut_seconds: float  # pricing the scenarios and building cuts
    milp_iterations: int
    lp_iterations: int
    cuts: int
    history: list[dict] = field(default_factory=list)


def solve_benders(
    inst: RiskInstance,
    scen: Scenarios,
    lam: float = 0.0,
    gamma: float = GAMMA,
    alpha: float | None = None,
    n_groups: int = 1,
    cvar_groups: int | None = None,
    time_limit: float = 300.0,
    mip_gap: float = 1e-3,
    lp_gap: float = 1e-5,
    max_iterations: int = 1000,
    threads: int | None = None,
    explicit_tail: float = 3.0,
) -> BendersResult:
    """Solve the same model as ``solve_two_stage`` by Benders decomposition.

    ``n_groups`` sets how the expected-recourse cuts aggregate scenarios (1 = one cut per item
    over all scenarios, ``scen.n`` = one per item and scenario). ``cvar_groups`` does the same
    for the CVaR cuts; the default, one per scenario, is what keeps CVaR models converging.
    ``explicit_tail`` (with one CVaR cut per scenario): scenarios found in the loss tail are
    written into the master in full, up to this multiple of the tail size (1 - gamma) N.
    0 turns it off. See ``_Master.add_explicit``.
    Stops when (best objective - lower bound) / best objective <= ``mip_gap``.

    Loop: (1) LP relaxation of the master, cut until its bounds meet. Then repeat: (2) solve
    the master MILP to get a supplier and tier pattern and a valid lower bound; (3) fix that
    pattern and cut the LP over the quantities alone, which gives the best contract for the
    pattern (an upper bound) and many cuts near it. Step (3) is what keeps the number of
    expensive MILP solves small.
    """
    if not 0.0 <= lam < 1.0:
        raise ValueError("lam must be in [0, 1)")
    start = time.perf_counter()
    if alpha is not None:
        from dataclasses import replace

        inst = replace(inst, base=replace(inst.base, alpha=alpha))
    sd = scenario_data(inst, scen)
    n = scen.n
    n_groups = max(1, min(n_groups, n))
    starts = np.arange(n_groups) * n // n_groups  # contiguous blocks of scenarios
    h_groups = n if cvar_groups is None else max(1, min(cvar_groups, n))
    cvar_starts = np.arange(h_groups) * n // h_groups
    m = _Master(inst, sd, lam, alpha, starts, cvar_starts, threads)
    per_scenario = lam > 0 and h_groups == n and explicit_tail > 0
    max_explicit = int(np.ceil(explicit_tail * (1 - gamma) * n)) if per_scenario else 0
    explicit: set[int] = set()
    k = lam / (1 - gamma)
    clock = {"master": 0.0, "cuts": 0.0}
    history: list[dict] = []
    best = {"obj": np.inf, "sol": None}
    lower = -np.inf
    n_cuts = 0

    def elapsed() -> float:
        return time.perf_counter() - start

    offers_of = [np.flatnonzero(sd.o_item == j) for j in range(m.n_j)]

    def add_cuts(sol: np.ndarray) -> float:
        """Price every scenario at the master point and add each violated cut.

        Two families. Expected recourse is separable by item, so each (group g, item j) gets
        theta_gj >= (1 - lam) sum_{w in g} p_w r_jw(X_.j): a cut on that item's few offers
        only. The CVaR term couples items within a scenario, so each group gets
        phi_g >= lam / (1 - gamma) sum_{w in g} p_w max(0, L_w - eta), cut in (X, P, eta).
        Returns the exact model objective at the point, using the master's eta.
        """
        nonlocal n_cuts
        t0 = time.perf_counter()
        qty, spend, eta = sol[m.q0 : m.s0], sol[m.s0 : m.eta], sol[m.eta]
        theta = sol[m.theta0 : m.phi0].reshape(len(starts), m.n_j)
        rc = evaluate_recourse(sd, qty, spend)
        a_o = sd.a[:, sd.o_sup]  # (N, O)
        inf = highspy.kHighsInf
        rows: list[Row] = []

        # Expected-recourse cuts
        pw = sd.p * (1 - lam)
        t_val = np.add.reduceat(pw[:, None] * rc.item_cost, starts, axis=0)  # (G, J)
        t_grad = np.add.reduceat(pw[:, None] * a_o * rc.slope[:, sd.o_item], starts, axis=0)
        tol = 1e-7 * max(1.0, float(np.abs(t_val).sum()))
        for g, j in zip(*np.nonzero(t_val > theta + tol), strict=True):
            os_ = offers_of[j]
            grad = t_grad[g, os_]
            cols = [m.q0 + int(o) for o in os_] + [m.theta0 + int(g) * m.n_j + int(j)]
            rhs = t_val[g, j] - grad @ qty[os_]
            rows.append((cols, np.append(-grad, 1.0).tolist(), float(rhs), inf))
        value = float(t_val.sum())

        # CVaR cuts
        if lam > 0:
            phi = sol[m.phi0 : m.phi0 + m.n_phi]
            loss = rc.cost - sd.rev
            u = sd.p * k * (loss > eta)
            c_val = np.add.reduceat(sd.p * k * np.clip(loss - eta, 0.0, None), cvar_starts)
            c_x = np.add.reduceat(a_o * (u[:, None] * rc.slope[:, sd.o_item]), cvar_starts, axis=0)
            c_p = np.add.reduceat(a_o * u[:, None], cvar_starts, axis=0)
            c_eta = -np.add.reduceat(u, cvar_starts)
            cols = list(range(m.q0, m.eta + 1))
            if per_scenario and len(m.explicit) < max_explicit:
                # Partial decomposition: move the worst new tail scenarios into the master.
                tail = [w for w in np.argsort(-loss) if loss[w] > eta and w not in explicit]
                for w in tail[: max_explicit - len(m.explicit)]:
                    m.add_explicit(int(w), sd, k)
                    explicit.add(int(w))
            for g in np.flatnonzero(c_val > phi + tol):
                if per_scenario and int(g) in explicit:
                    continue
                rhs = c_val[g] - c_x[g] @ qty - c_p[g] @ spend - c_eta[g] * eta
                coefs = np.concatenate([-c_x[g], -c_p[g], [-c_eta[g], 1.0]])
                rows.append((cols + [m.phi0 + int(g)], coefs.tolist(), float(rhs), inf))
            value += float(c_val.sum())

        _add_rows(m.h, rows)
        n_cuts += len(rows)
        exact = float(
            m.fixed @ sol[m.y0 : m.q0]
            + sd.extra @ qty
            + (1 - lam) * (sd.p @ rc.purchase)
            + lam * eta
            + value
        )
        clock["cuts"] += time.perf_counter() - t0
        return exact

    def run_master() -> tuple[np.ndarray | None, float, float]:
        t0 = time.perf_counter()
        m.h.setOptionValue("time_limit", max(1.0, time_limit - elapsed()))
        m.h.run()
        clock["master"] += time.perf_counter() - t0
        info = m.h.getInfo()
        has_sol = info.primal_solution_status == 2  # feasible
        sol = np.array(m.h.getSolution().col_value) if has_sol else None
        obj = info.objective_function_value
        return sol, obj, (info.mip_dual_bound if m.integer else obj)

    def lp_loop(phase: str, tol: float) -> tuple[float, np.ndarray | None]:
        """Cut the LP master until its bounds meet; return its bound and best point."""
        best_val, best_sol, obj = np.inf, None, -np.inf
        for it in range(1, max_iterations + 1):
            sol, obj, _ = run_master()
            if m.h.getModelStatus() != highspy.HighsModelStatus.kOptimal or sol is None:
                break
            val = add_cuts(sol)
            if val < best_val:
                best_val, best_sol = val, sol
            history.append(
                {"phase": phase, "iter": it, "lower": obj, "upper": best_val, "seconds": elapsed()}
            )
            if best_val - obj <= tol * max(1.0, abs(best_val)) or elapsed() > time_limit:
                break
        return obj, best_sol

    def complete(sol: np.ndarray) -> np.ndarray:
        """A master solution that satisfies every cut: exact theta, phi, eta and recourse."""
        out = np.zeros(m.h.getNumCol())
        out[: m.q0] = sol[: m.q0]
        out[m.binaries] = np.round(out[m.binaries])
        qty, spend = aggregate(sd, out[: m.n_t])
        out[m.q0 : m.s0], out[m.s0 : m.eta] = qty, spend
        rc = evaluate_recourse(sd, qty, spend)
        loss = rc.cost - sd.rev
        eta = _value_at_risk(loss, sd.p, gamma) if lam > 0 else 0.0
        out[m.eta] = eta
        pw = sd.p * (1 - lam)
        out[m.theta0 : m.phi0] = np.add.reduceat(pw[:, None] * rc.item_cost, starts, axis=0).ravel()
        if lam > 0:
            excess = sd.p * k * np.clip(loss - eta, 0.0, None)
            out[m.phi0 : m.phi0 + m.n_phi] = np.add.reduceat(excess, cvar_starts)
            q = np.zeros((sd.a.shape[1], m.n_j))
            q[sd.o_sup, sd.o_item] = qty
            c0 = m.phi0 + m.n_phi
            for n_, w in enumerate(m.explicit):
                gap = sd.d[w] - sd.a[w] @ q
                spot = np.clip(gap, 0.0, sd.spot_cap)
                col = c0 + 3 * m.n_j * n_
                out[col : col + m.n_j] = spot
                out[col + m.n_j : col + 2 * m.n_j] = np.clip(gap, 0.0, None) - spot
                out[col + 2 * m.n_j : col + 3 * m.n_j] = np.clip(-gap, 0.0, None)
        return out

    def consider(sol: np.ndarray) -> None:
        """Score a point with integral z, y exactly and keep it if it is the best so far."""
        x, y = sol[: m.n_t], np.round(sol[m.y0 : m.q0])
        obj, _, var = objective_value(sd, x, y, m.fixed, lam, gamma)
        if obj < best["obj"]:
            keep = sol.copy()
            keep[m.binaries] = np.round(keep[m.binaries])
            keep[m.eta] = var
            best.update(obj=obj, sol=keep)

    # (1) LP relaxation: cheap cuts, valid for the MILP too.
    m.set_integer(False)
    lp_loop("LP", lp_gap)
    lp_its = sum(1 for r in history if r["phase"] == "LP")

    # (2) + (3)
    status, milp_its = "iteration_limit", 0
    m.h.setOptionValue("mip_rel_gap", mip_gap / 2)
    for milp_its in range(1, max_iterations + 1):
        m.set_integer(True)
        if best["sol"] is not None:
            warm = highspy.HighsSolution()
            warm.col_value = complete(best["sol"]).tolist()
            m.h.setSolution(warm)
        sol, _, bound = run_master()
        lower = max(lower, bound)
        if sol is None:
            status = "time_limit"
            break
        consider(sol)
        add_cuts(sol)
        history.append(
            {
                "phase": "MILP",
                "iter": milp_its,
                "lower": lower,
                "upper": best["obj"],
                "seconds": elapsed(),
            }
        )
        if (best["obj"] - lower) <= mip_gap * max(1.0, abs(best["obj"])):
            status = "optimal"
            break
        if elapsed() > time_limit:
            status = "time_limit"
            break
        # (3) fix the pattern and cut the quantities
        m.set_integer(False)
        m.fix_binaries(np.round(sol[m.binaries]))
        _, pattern_best = lp_loop("fixed", lp_gap)
        m.fix_binaries(None)
        if pattern_best is not None:
            consider(pattern_best)
        if (best["obj"] - lower) <= mip_gap * max(1.0, abs(best["obj"])):
            status = "optimal"
            break

    seconds = elapsed()
    cols = ["supplier", "product", "tier", "qty", "unit_price"]
    sol = best["sol"]
    if sol is None:
        return BendersResult(
            status,
            None,
            None,
            lower,
            None,
            pd.DataFrame(columns=cols),
            [],
            seconds,
            clock["master"],
            clock["cuts"],
            milp_its,
            lp_its,
            n_cuts,
            history,
        )
    x, y = sol[: m.n_t], sol[m.y0 : m.q0]
    model_obj, neutral, _ = objective_value(sd, x, y, m.fixed, lam, gamma)
    alloc = [
        {
            "supplier": i,
            "product": j,
            "tier": kk + 1,
            "qty": float(x[t]),
            "unit_price": float(sd.price[t]),
        }
        for t, (i, j, kk) in enumerate(sd.tiers)
        if x[t] > 1e-6
    ]
    return BendersResult(
        status=status,
        objective=neutral,
        model_objective=model_obj,
        lower_bound=lower,
        gap=(model_obj - lower) / max(1.0, abs(model_obj)),
        allocation=pd.DataFrame(alloc, columns=cols),
        suppliers_used=[i for n_, i in enumerate(inst.suppliers) if y[n_] > 0.5],
        solve_seconds=seconds,
        master_seconds=clock["master"],
        cut_seconds=clock["cuts"],
        milp_iterations=milp_its,
        lp_iterations=lp_its,
        cuts=n_cuts,
        history=history,
    )


def main() -> None:
    from supplier_allocation import evaluate as ev
    from supplier_allocation.scenarios import draw
    from supplier_allocation.suppliers import load_risk_instance

    parser = argparse.ArgumentParser(description="Benders for the two-stage CVaR model.")
    parser.add_argument("--scenarios", type=int, default=1000)
    parser.add_argument("--lam", type=float, default=0.0)
    parser.add_argument("--groups", type=int, default=1)
    parser.add_argument("--time-limit", type=float, default=600.0)
    args = parser.parse_args()
    inst = ev.with_lead_time_costs(load_risk_instance())
    scen = draw(inst, args.scenarios, seed=1000 * args.scenarios)
    res = solve_benders(inst, scen, lam=args.lam, n_groups=args.groups, time_limit=args.time_limit)
    print(
        f"{res.status}: objective {res.model_objective:,.1f}, bound {res.lower_bound:,.1f}, "
        f"gap {res.gap:.2%}, {res.lp_iterations} LP + {res.milp_iterations} MILP iterations, "
        f"{res.cuts} cuts, {res.solve_seconds:.1f}s (master {res.master_seconds:.1f}s, "
        f"cuts {res.cut_seconds:.1f}s)"
    )


if __name__ == "__main__":
    main()
