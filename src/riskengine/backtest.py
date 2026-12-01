"""A daily, close-to-close portfolio backtester.

Timeline for each trading day t:
1. The portfolio earns r_t on the weights it held at the end of day t-1.
2. Weights drift with prices: w_i <- w_i * (1 + r_i,t) / (1 + r_p,t).
3. If t is a rebalance date, the strategy sees returns up to and including t,
   we trade at t's close to the new target, and pay costs on the turnover.

Because trades happen at the close and only affect the *next* day's return,
there is no look-ahead bias. `tests/test_backtest.py` checks this directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from riskengine import metrics
from riskengine.strategies import Strategy

_PERIODS = {"D": "D", "W": "W", "M": "M", "Q": "Q", "Y": "Y"}


def rebalance_dates(index: pd.DatetimeIndex, frequency: str) -> pd.DatetimeIndex:
    """Last trading day of each period (week, month, quarter, year) in `index`."""
    freq = frequency.upper()
    if freq not in _PERIODS:
        raise ValueError(f"frequency must be one of {list(_PERIODS)}, got {frequency!r}")
    if freq == "D":
        return index
    periods = index.to_period(_PERIODS[freq])
    last_in_period = pd.Series(index, index=index).groupby(periods).max()
    return pd.DatetimeIndex(last_in_period.to_numpy())


@dataclass
class BacktestResult:
    strategy: str
    returns: pd.Series  # net daily portfolio returns
    weights: pd.DataFrame  # end-of-day weights after any rebalance
    turnover: pd.Series  # one-way turnover on each rebalance date
    costs: pd.Series  # cost charged on each rebalance date (as a return)
    extra: dict = field(default_factory=dict)

    @property
    def wealth(self) -> pd.Series:
        return metrics.cumulative_returns(self.returns)

    def summary(self, risk_free: float = 0.0) -> metrics.Summary:
        return metrics.summary(self.returns, risk_free)

    def trim(self, start: pd.Timestamp) -> BacktestResult:
        """Same result restricted to dates >= start (to compare strategies over one window)."""
        return BacktestResult(
            strategy=self.strategy,
            returns=self.returns.loc[start:],
            weights=self.weights.loc[start:],
            turnover=self.turnover.loc[start:],
            costs=self.costs.loc[start:],
            extra=dict(self.extra),
        )

    @property
    def annual_turnover(self) -> float:
        years = len(self.returns) / metrics.TRADING_DAYS
        return float(self.turnover.sum() / years) if years > 0 else float("nan")


class Backtester:
    def __init__(
        self,
        prices: pd.DataFrame,
        strategy: Strategy,
        rebalance: str = "M",
        cost_bps: float = 5.0,
    ) -> None:
        if cost_bps < 0:
            raise ValueError("cost_bps cannot be negative")
        self.prices = prices
        self.strategy = strategy
        self.rebalance = rebalance
        self.cost_rate = cost_bps / 10_000.0

    def run(self) -> BacktestResult:
        asset_returns = self.prices.pct_change().iloc[1:]
        if asset_returns.isna().any().any():
            raise ValueError("Returns contain NaN; clean prices first (data.clean_prices)")

        dates = asset_returns.index
        rebal = set(rebalance_dates(dates, self.rebalance))
        warmup = max(self.strategy.lookback, 1)

        # First allocation happens at the first rebalance date with enough history.
        eligible = [d for d in dates[warmup - 1 :] if d in rebal]
        if not eligible:
            raise ValueError("Not enough history for the strategy's lookback window")
        start = dates.get_loc(eligible[0])

        r = asset_returns.to_numpy()
        n_days, n_assets = r.shape
        w = np.zeros(n_assets)
        port = np.zeros(n_days)
        weights_out = np.full((n_days, n_assets), np.nan)
        turnover, costs = {}, {}

        for t in range(start, n_days):
            date = dates[t]
            if t > start:
                day_ret = float(w @ r[t])
                port[t] = day_ret
                grown = w * (1.0 + r[t])
                w = grown / grown.sum() if grown.sum() > 0 else grown

            if date in rebal:
                history = asset_returns.iloc[: t + 1]  # up to and including today: no future data
                target = self.strategy.target_weights(history).reindex(asset_returns.columns)
                target = target.fillna(0.0).to_numpy()
                self._check_weights(target, date)

                trade = float(np.abs(target - w).sum())
                # First allocation is from cash, so count it as one-way turnover of 1.
                one_way = trade / 2.0 if t > start else 1.0
                cost = one_way * self.cost_rate
                port[t] = (1.0 + port[t]) * (1.0 - cost) - 1.0
                turnover[date], costs[date] = one_way, cost
                w = target

            weights_out[t] = w

        idx = dates[start:]
        return BacktestResult(
            strategy=self.strategy.name,
            returns=pd.Series(port[start:], index=idx, name=self.strategy.name),
            weights=pd.DataFrame(weights_out[start:], index=idx, columns=asset_returns.columns),
            turnover=pd.Series(turnover, name="turnover", dtype="float64"),
            costs=pd.Series(costs, name="cost", dtype="float64"),
        )

    @staticmethod
    def _check_weights(w: np.ndarray, date) -> None:
        if not np.isfinite(w).all():
            raise ValueError(f"Strategy returned non-finite weights on {date:%Y-%m-%d}")
        if (w < -1e-9).any():
            raise ValueError(f"Strategy returned negative weights on {date:%Y-%m-%d}")
        if not np.isclose(w.sum(), 1.0, atol=1e-6):
            raise ValueError(f"Weights sum to {w.sum():.6f} on {date:%Y-%m-%d}, expected 1")
