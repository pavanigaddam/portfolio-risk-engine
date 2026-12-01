"""Turn backtest results into a markdown tear sheet and charts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files; no display needed (works in CI)
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from riskengine import metrics  # noqa: E402
from riskengine.backtest import BacktestResult  # noqa: E402

_PCT = {
    "annual_return",
    "annual_volatility",
    "max_drawdown",
    "var_95",
    "cvar_95",
    "best_period",
    "worst_period",
}


def comparison_table(results: list[BacktestResult], risk_free: float = 0.0) -> pd.DataFrame:
    rows = {}
    for res in results:
        row = res.summary(risk_free).to_dict()
        row["annual_turnover"] = res.annual_turnover
        rows[res.strategy] = row
    return pd.DataFrame(rows)


def _fmt(name: str, value: float) -> str:
    if pd.isna(value):
        return "–"
    return f"{value:.2%}" if name in _PCT else f"{value:.2f}"


def to_markdown(table: pd.DataFrame) -> str:
    header = "| Metric | " + " | ".join(table.columns) + " |"
    sep = "|---|" + "---:|" * len(table.columns)
    lines = [header, sep]
    for metric, row in table.iterrows():
        cells = " | ".join(_fmt(metric, v) for v in row)
        lines.append(f"| {metric.replace('_', ' ')} | {cells} |")
    return "\n".join(lines)


def plot_wealth(results: list[BacktestResult], path: Path) -> None:
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    for res in results:
        top.plot(res.wealth.index, res.wealth, label=res.strategy, linewidth=1.4)
        dd = metrics.drawdown_series(res.returns)
        bottom.plot(dd.index, dd, linewidth=1.0)
    top.set_ylabel("Growth of $1 (log scale)")
    top.set_yscale("log")
    top.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:.2f}"))
    top.yaxis.set_minor_formatter(plt.FuncFormatter(lambda v, _: f"${v:.2f}"))
    top.legend(frameon=False)
    top.grid(alpha=0.3)
    bottom.set_ylabel("Drawdown")
    bottom.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    bottom.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_frontier(frontier: pd.DataFrame, points: dict[str, tuple[float, float]], path: Path):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(frontier["volatility"], frontier["return"], linewidth=2, label="Efficient frontier")
    for label, (vol, ret) in points.items():
        ax.scatter(vol, ret, s=40, zorder=3)
        ax.annotate(label, (vol, ret), textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xlabel("Annual volatility")
    ax.set_ylabel("Expected annual return")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
