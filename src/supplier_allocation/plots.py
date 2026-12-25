"""Charts for the README. Static PNGs, light background, direct labels instead of legends."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE = "#257de0"  # MILP (categorical slot 1)
ORANGE = "#f47230"  # careful buyer (categorical slot 2)
GREY = "#b8b8b8"  # baselines in the bar chart
INK = "#191919"
QUIET = "#666666"
GRID = "#e6e6e6"


def _style(ax: plt.Axes) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=QUIET, labelsize=10, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_comparison(table: pd.DataFrame, path: Path) -> None:
    """Horizontal bars: total cost per policy, the MILP highlighted."""
    order = ["MILP", "Careful buyer", "Cheapest first"]
    t = table.set_index("policy").loc[order]
    fig, ax = plt.subplots(figsize=(8, 2.8), dpi=200)
    colors = [BLUE, GREY, GREY]
    ax.barh(order, t["total_cost"] / 1e3, color=colors, height=0.55)
    _style(ax)
    for y, (_, row) in enumerate(t.iterrows()):
        note = f"${row.total_cost / 1e3:,.0f}k"
        if row.rules_broken:
            note += f"  (breaks {int(row.rules_broken)} rules)"
        ax.text(row.total_cost / 1e3 + 6, y, note, va="center", fontsize=10, color=INK)
    ax.set_xlim(0, t["total_cost"].max() / 1e3 * 1.3)
    ax.set_xlabel("Total cost, $ thousands", color=QUIET, fontsize=10)
    ax.tick_params(axis="y", labelsize=11, labelcolor=INK)
    saving = t.loc["Careful buyer", "total_cost"] - t.loc["MILP", "total_cost"]
    pct = saving / t.loc["Careful buyer", "total_cost"]
    ax.set_title(
        f"The MILP costs ${saving / 1e3:,.0f}k ({pct:.1%}) less than a rule-following buyer",
        loc="left",
        fontsize=12,
        color=INK,
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_share_cap(sweep_df: pd.DataFrame, base_alpha: float, path: Path) -> None:
    """Cost vs the maximum share per supplier, MILP and careful buyer."""
    df = sweep_df.sort_values("alpha", ascending=False)
    x = df["alpha"] * 100
    fig, ax = plt.subplots(figsize=(8, 4), dpi=200)
    for col, color, label in [
        ("careful_cost", ORANGE, "Careful buyer"),
        ("milp_cost", BLUE, "MILP"),
    ]:
        y = df[col] / 1e3
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=5)
        ax.text(x.iloc[-1] - 1.5, y.iloc[-1], label, va="center", fontsize=10, color=INK)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.grid(axis="x", visible=False)
    ax.invert_xaxis()
    ax.set_xlim(102, 33)
    ax.axvline(base_alpha * 100, color=QUIET, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(
        base_alpha * 100 - 1,
        ax.get_ylim()[1],
        f"base case: {base_alpha:.0%} cap",
        va="top",
        fontsize=9,
        color=QUIET,
    )
    ax.set_xlabel("Maximum share of a product from one supplier (%)", color=QUIET, fontsize=10)
    ax.set_ylabel("Total cost, $ thousands", color=QUIET, fontsize=10)
    ax.set_title(
        "Diversification is almost free down to a 60% cap, then gets expensive",
        loc="left",
        fontsize=12,
        color=INK,
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_frontier(table: pd.DataFrame, baselines: pd.DataFrame, path: Path) -> None:
    """Expected profit vs worst-5% profit: the CVaR sweep, the share-cap sweep, the baselines.

    Up and to the right is better. Each line runs from no protection to a lot of it.
    """
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200)
    for family, color, key, fmt in (
        ("CVaR", BLUE, "lam", "λ={:g}"),
        ("Share cap", ORANGE, "alpha", "cap {:.0%}"),
    ):
        t = table[table["family"] == family].sort_values("exp_profit")
        ax.plot(
            t["exp_profit"] / 1e3,
            t["worst5_profit"] / 1e3,
            color=color,
            linewidth=2,
            marker="o",
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=1.5,
            zorder=3,
        )
        for row in t.itertuples():
            ax.annotate(
                fmt.format(getattr(row, key)),
                (row.exp_profit / 1e3, row.worst5_profit / 1e3),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
                color=QUIET,
            )
        end = t.iloc[0]
        ax.annotate(
            family,
            (end.exp_profit / 1e3, end.worst5_profit / 1e3),
            xytext=(-8, -14),
            textcoords="offset points",
            fontsize=10,
            color=INK,
            ha="right",
            fontweight="bold",
        )
    keep = baselines[~baselines["policy"].str.startswith("Two-stage")]
    ax.scatter(keep["exp_profit"] / 1e3, keep["worst5_profit"] / 1e3, color=GREY, s=36, zorder=2)
    for row in keep.itertuples():
        ax.annotate(
            row.policy,
            (row.exp_profit / 1e3, row.worst5_profit / 1e3),
            xytext=(5, -11),
            textcoords="offset points",
            fontsize=8,
            color=QUIET,
        )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=QUIET, labelsize=9, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Expected profit per quarter ($K)", color=QUIET, fontsize=9)
    ax.set_ylabel("Profit in the worst 5% of quarters ($K)", color=QUIET, fontsize=9)
    ax.set_title(
        "Protection bought per dollar of expected profit: CVaR vs a share cap",
        loc="left",
        fontsize=11,
        color=INK,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_benders_scaling(table: pd.DataFrame, path: Path, time_limit: float = 900.0) -> None:
    """Solve time vs scenario count, Benders against the extensive form, one panel per lam."""
    lams = sorted(table["lam"].unique())
    fig, axes = plt.subplots(1, len(lams), figsize=(9, 3.6), dpi=200, sharey=True)
    axes = [axes] if len(lams) == 1 else list(axes)
    for ax, lam in zip(axes, lams, strict=True):
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        for method, color, dy in (("Extensive form", ORANGE, 8), ("Benders", BLUE, -10)):
            t = table[(table["lam"] == lam) & (table["method"] == method)].sort_values("n")
            if t.empty:
                continue
            ax.plot(t["n"], t["seconds"], color=color, marker="o", markersize=4, linewidth=1.8)
            done = t["status"].astype(str).str.contains("optimal")
            ax.scatter(
                t.loc[~done, "n"],
                t.loc[~done, "seconds"],
                s=60,
                facecolors="white",
                edgecolors=color,
                zorder=3,
                linewidths=1.5,
            )
            last = t.iloc[-1]
            ax.annotate(
                method,
                (last["n"], last["seconds"]),
                xytext=(6, dy),
                textcoords="offset points",
                va="center",
                fontsize=10,
                color=color,
            )
        ax.axhline(time_limit, color=QUIET, linewidth=0.8, linestyle=":")
        ax.text(
            table["n"].min(),
            time_limit * 1.15,
            f"{time_limit:.0f} s limit",
            fontsize=9,
            color=QUIET,
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ticks = [100, 400, 1600, 6400]
        ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
        ax.set_xticks([], minor=True)
        ax.set_yticks([10, 100, 1000], ["10", "100", "1,000"])
        ax.set_yticks([], minor=True)
        ax.set_xlim(70, 12000)
        ax.set_xlabel("Scenarios N", color=QUIET, fontsize=10)
        title = "Risk-neutral" if lam == 0 else f"CVaR, λ = {lam:g}"
        ax.set_title(title, loc="left", fontsize=11, color=INK)
    axes[0].set_ylabel("Seconds to a 0.1% gap", color=QUIET, fontsize=10)
    fig.suptitle(
        "Benders stays near 10 s without CVaR; with CVaR it pulls ahead from 800 scenarios",
        x=0.01,
        ha="left",
        fontsize=12,
        color=INK,
    )
    fig.text(0.01, 0.01, "Hollow marker: stopped at the time limit", fontsize=8, color=QUIET)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)
