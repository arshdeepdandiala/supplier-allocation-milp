"""Solve the model with HiGHS (default) and return the allocation as a DataFrame."""

from __future__ import annotations

import time
from dataclasses import dataclass

import pandas as pd
import pyomo.environ as pyo
from pyomo.opt import TerminationCondition

from supplier_allocation.data import Instance
from supplier_allocation.model import build_model


@dataclass
class SolveResult:
    status: str  # Pyomo termination condition, e.g. "optimal", "infeasible"
    objective: float | None
    allocation: pd.DataFrame  # columns: supplier, product, tier, qty, unit_price
    excess: dict[str, float]  # e_j, units bought beyond demand
    suppliers_used: list[str]
    solve_seconds: float


def solve(
    inst: Instance,
    solver: str = "appsi_highs",
    time_limit: float = 60.0,
    mip_gap: float = 1e-4,
) -> SolveResult:
    """Build and solve the MILP. Swap `solver` for "gurobi" if you have a licence."""
    m = build_model(inst)
    opt = pyo.SolverFactory(solver)
    if solver == "appsi_highs":
        opt.config.time_limit = time_limit
        opt.config.mip_gap = mip_gap
        options = {}
    elif solver == "gurobi":
        options = {"TimeLimit": time_limit, "MIPGap": mip_gap}
    else:
        options = {}

    start = time.perf_counter()
    res = opt.solve(m, load_solutions=False, options=options)
    seconds = time.perf_counter() - start

    term = res.solver.termination_condition
    if term not in (TerminationCondition.optimal, TerminationCondition.maxTimeLimit) or not len(
        res.solution
    ):
        return SolveResult(str(term), None, _empty(), {}, [], seconds)
    m.solutions.load_from(res)

    rows = [
        {
            "supplier": i,
            "product": j,
            "tier": k + 1,
            "qty": pyo.value(m.x[i, j, k]),
            "unit_price": pyo.value(m.c[i, j, k]),
        }
        for (i, j, k) in m.IJK
        if pyo.value(m.x[i, j, k]) > 1e-6
    ]
    return SolveResult(
        status=str(term),
        objective=pyo.value(m.obj),
        allocation=pd.DataFrame(rows, columns=_empty().columns),
        excess={j: pyo.value(m.e[j]) for j in m.J},
        suppliers_used=[i for i in m.I if pyo.value(m.y[i]) > 0.5],
        solve_seconds=seconds,
    )


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=["supplier", "product", "tier", "qty", "unit_price"])
