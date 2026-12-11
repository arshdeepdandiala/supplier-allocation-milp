"""Quarterly demand for the v2 contract items, built on the forecasting engine.

The engine (repo ``demand-forecast-replenishment``) forecasts 10-day demand at the CA DC (store
``CA``) each week. A quarterly contract needs the demand of a whole quarter, signed at its start.

- **Level:** the engine's 10-day mean at the quarter's first origin, scaled to 91 days.
- **Spread:** the engine's 10-day spread scaled to 91 days is far too narrow. On the hold-out it
  covers only a third of quarters at the 90% level, because an item's level drifts over a
  quarter. The spread therefore comes from history instead: the log error of a quarter-ahead
  level forecast (trailing 28-day mean x 91), measured weekly over the two training years
  before the hold-out. Nothing from the hold-out is used to set it.

Demand in scenario w is ``d_jw = level_j * exp(mu + sigma_j * (sqrt(rho) Z0 + sqrt(1 - rho) Z_j))``:
lognormal, with one common factor Z0 so that items move together as much as they did in history.

Only steady sellers are contract items: an item must have sold in every 28-day window of the
history, and must not have had a week selling under 10% of normal at the whole DC in the 8 weeks
before the quarter (the engine's level then reads the outage, not demand). Items that come and
go are bought spot or by promotion, which is outside this model.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

QUARTER_DAYS = 91
LEVEL_DAYS = 28  # the history forecast: trailing 28-day mean
HISTORY_DAYS = 728  # two years of weekly forecast origins before the hold-out
N_ITEMS = 30
OUTAGE_DAYS = 7  # a week selling under OUTAGE_SHARE of normal at the DC = a supply outage
OUTAGE_SHARE = 0.10
OUTAGE_LOOKBACK = 56
SHRINK = 0.5  # weight of the item's own sigma; the rest is the median over items
OUT_DIR = Path("data/v2")
RESULTS_DIR = Path("results")


@dataclass(frozen=True)
class DemandModel:
    """Lognormal quarterly demand with one common factor. Arrays are indexed like ``items``."""

    items: list[str]
    level: np.ndarray  # engine level for the quarter, units
    sigma: np.ndarray  # sd of the log error per item
    mu: float  # mean log error of the history forecast (its bias)
    rho: float  # correlation of log errors between items

    @property
    def median(self) -> np.ndarray:
        return self.level * np.exp(self.mu)

    @property
    def mean(self) -> np.ndarray:
        return self.level * np.exp(self.mu + self.sigma**2 / 2)

    def quantile(self, p: float) -> np.ndarray:
        return self.level * np.exp(self.mu + self.sigma * stats.norm.ppf(p))

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Draw ``n`` joint scenarios, shape (n, items)."""
        z0 = rng.standard_normal((n, 1))
        zj = rng.standard_normal((n, len(self.items)))
        z = np.sqrt(self.rho) * z0 + np.sqrt(1 - self.rho) * zj
        return self.level * np.exp(self.mu + self.sigma * z)


def steady_sellers(daily: np.ndarray, end: int, history: int = HISTORY_DAYS) -> np.ndarray:
    """Mask of items with no missing day and a sale in every 28-day window before ``end``."""
    window = daily[:, end - history - LEVEL_DAYS : end]
    ok = ~np.isnan(window).any(axis=1)
    checks = np.arange(end - history, end + 1, 7)
    sums = np.stack(
        [np.nan_to_num(daily[:, t - LEVEL_DAYS : t]).sum(axis=1) for t in checks], axis=1
    )
    return ok & (sums.min(axis=1) > 0)


def recent_outage(daily: np.ndarray, end: int, lookback: int = OUTAGE_LOOKBACK) -> np.ndarray:
    """Mask of items that had a supply outage at the DC in the ``lookback`` days before ``end``.

    An outage is any 7-day window selling under ``OUTAGE_SHARE`` of a normal week, where normal
    is the average of the ``lookback`` days before that. Stray sales of 1 to 4 units (returns,
    the last cases on a shelf) do not hide it. After an outage the engine's level reads the
    outage, not demand.
    """
    recent = np.nan_to_num(daily[:, end - lookback : end])
    normal = np.nanmean(daily[:, end - 2 * lookback : end - lookback], axis=1) * OUTAGE_DAYS
    kernel = np.ones(OUTAGE_DAYS)
    weekly = np.stack([np.convolve(row, kernel, mode="valid") for row in recent])
    return (weekly < OUTAGE_SHARE * normal[:, None]).any(axis=1)


def origins(end: int, history: int = HISTORY_DAYS) -> np.ndarray:
    """Weekly day indices at which a whole quarter ahead still ends before ``end``."""
    return np.arange(end - history, end - QUARTER_DAYS + 1, 7)


def select_items(daily: np.ndarray, price: np.ndarray, end: int, n: int = N_ITEMS) -> np.ndarray:
    """Indices of the ``n`` steady sellers with the most revenue in the year before ``end``."""
    revenue = np.nansum(daily[:, end - 364 : end], axis=1) * np.nan_to_num(price)
    revenue[~steady_sellers(daily, end) | recent_outage(daily, end)] = -np.inf
    top = np.argsort(-revenue)[:n]
    if not np.isfinite(revenue[top]).all():
        raise ValueError(f"fewer than {n} steady sellers")
    return top


def history_log_errors(daily: np.ndarray, end: int) -> np.ndarray:
    """log(actual quarter / (trailing 28-day mean x 91)), shape (items, origins)."""
    errors = []
    for t in origins(end):
        level = daily[:, t - LEVEL_DAYS : t].mean(axis=1) * QUARTER_DAYS
        actual = daily[:, t : t + QUARTER_DAYS].sum(axis=1)
        errors.append(np.log(actual / level))
    return np.stack(errors, axis=1)


def fit_errors(errors: np.ndarray, shrink: float = SHRINK) -> tuple[float, np.ndarray, float]:
    """Return (mu, sigma per item, rho) from history log errors (items x origins).

    sigma is shrunk toward the median over items, because one item's history holds only about
    eight independent quarters. rho is the mean pairwise correlation between items.
    """
    mu = float(errors.mean())
    own = errors.std(axis=1)
    sigma = shrink * own + (1 - shrink) * np.median(own)
    corr = np.corrcoef(errors)
    rho = float(np.clip(corr[np.triu_indices(len(corr), 1)].mean(), 0.0, 0.99))
    return mu, sigma, rho


def engine_std(contract: pd.DataFrame, items: list[str], origin: pd.Timestamp) -> np.ndarray:
    """The engine's 10-day demand std at ``origin``: the short-horizon uncertainty that safety
    stock covers between weekly call-offs (not the quarterly spread)."""
    rows = contract[contract["origin"] == origin].set_index("item_id")
    return rows.loc[items, "std"].to_numpy()


def engine_level(contract: pd.DataFrame, items: list[str], origin: pd.Timestamp) -> np.ndarray:
    """The engine's 10-day mean at ``origin`` for ``items``, scaled to a quarter."""
    rows = contract[contract["origin"] == origin].set_index("item_id")
    missing = sorted(set(items) - set(rows.index))
    if missing:
        raise ValueError(f"items missing from the contract at {origin.date()}: {missing}")
    horizon = int(rows["horizon_days"].iloc[0])
    return rows.loc[items, "mean"].to_numpy() * QUARTER_DAYS / horizon


def coverage(model: DemandModel, actual: np.ndarray) -> dict[str, float]:
    """Share of actual quarters inside the model's central 50/80/90% intervals, plus z stats."""
    z = (np.log(actual / model.level) - model.mu) / model.sigma
    out = {
        f"cover_{int(lv * 100)}": float((np.abs(z) < stats.norm.ppf(0.5 + lv / 2)).mean())
        for lv in (0.5, 0.8, 0.9)
    }
    out["z_mean"] = float(z.mean())
    out["z_sd"] = float(z.std())
    return out


def build(
    contract_path: str | None = None,
    network_path: str | None = None,
    n_items: int = N_ITEMS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the item table for the first hold-out quarter and the hold-out coverage check.

    Needs the ``engine`` extra (``inventory_optimization``) and its M5 network
    (``python -m inventory_optimization.data``).
    """
    import inventory_optimization as iopt

    net = iopt.data.read_network(Path(network_path)) if network_path else iopt.data.read_network()
    daily = net.dc_demand()
    contract = iopt.demand.read_contract(
        contract_path or iopt.demand.CONTRACT_URL, stores=(iopt.demand.DC_STORE,)
    )
    quarter_origins = np.sort(contract["origin"].unique())[::13]
    end = int(np.searchsorted(net.dates, quarter_origins[0]))  # history ends before this day
    top = select_items(daily, net.price, end, n_items)
    items = [str(x) for x in net.items[top]]
    mu, sigma, rho = fit_errors(history_log_errors(daily[top], end))

    checks = []
    for origin in quarter_origins:
        start = int(np.searchsorted(net.dates, origin)) + 1
        if start + QUARTER_DAYS > daily.shape[1]:
            break
        model = DemandModel(
            items, engine_level(contract, items, pd.Timestamp(origin)), sigma, mu, rho
        )
        actual = daily[top, start : start + QUARTER_DAYS].sum(axis=1)
        checks.append(
            {"origin": pd.Timestamp(origin).date(), "n": len(items), **coverage(model, actual)}
        )

    first = DemandModel(
        items, engine_level(contract, items, pd.Timestamp(quarter_origins[0])), sigma, mu, rho
    )
    table = pd.DataFrame(
        {
            "item": items,
            "price": net.price[top].round(2),
            "level": first.level.round(1),
            "sigma": sigma.round(4),
            "mean": first.mean.round(1),
            "q05": first.quantile(0.05).round(1),
            "q95": first.quantile(0.95).round(1),
            "std10": engine_std(contract, items, pd.Timestamp(quarter_origins[0])).round(2),
        }
    )
    table.attrs.update(mu=mu, rho=rho, origin=str(pd.Timestamp(quarter_origins[0]).date()))
    return table, pd.DataFrame(checks)


def save_items(table: pd.DataFrame, out_dir: Path = OUT_DIR) -> None:
    """Write ``items.csv`` and ``demand_model.csv`` (the shared mu, rho and quarter origin)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "items.csv", index=False)
    pd.DataFrame([table.attrs]).to_csv(out_dir / "demand_model.csv", index=False)


def load_demand_model(in_dir: Path = OUT_DIR) -> DemandModel:
    """Read the demand model written by ``save_items``."""
    items = pd.read_csv(in_dir / "items.csv")
    shared = pd.read_csv(in_dir / "demand_model.csv").iloc[0]
    return DemandModel(
        items=list(items["item"]),
        level=items["level"].to_numpy(float),
        sigma=items["sigma"].to_numpy(float),
        mu=float(shared["mu"]),
        rho=float(shared["rho"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build quarterly demand for the contract items.")
    parser.add_argument("--contract", default=None, help="local path to quantiles.csv.gz")
    parser.add_argument("--network", default=None, help="iopt's data/processed/network.npz")
    parser.add_argument("--items", type=int, default=N_ITEMS)
    args = parser.parse_args()
    table, checks = build(args.contract, args.network, args.items)
    save_items(table)
    RESULTS_DIR.mkdir(exist_ok=True)
    checks.round(3).to_csv(RESULTS_DIR / "demand_coverage.csv", index=False)
    print(
        f"{len(table)} items, quarter from {table.attrs['origin']}: "
        f"mu={table.attrs['mu']:.3f}, rho={table.attrs['rho']:.2f}, "
        f"mean demand {table['mean'].sum():,.0f} units"
    )
    print(checks.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
