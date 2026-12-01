"""Allocation strategies.

A strategy only ever sees returns *up to and including* the rebalance date.
The backtester enforces that by slicing history before calling `target_weights`,
so a strategy cannot peek at the future even by accident.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from riskengine.optimize import estimate_inputs, max_sharpe, min_variance


class Strategy(ABC):
    """Base class: turn past returns into target weights that sum to 1."""

    #: Periods of history needed before the first allocation.
    lookback: int = 0

    @abstractmethod
    def target_weights(self, history: pd.DataFrame) -> pd.Series: ...

    @property
    def name(self) -> str:
        return type(self).__name__


class EqualWeight(Strategy):
    def target_weights(self, history: pd.DataFrame) -> pd.Series:
        n = history.shape[1]
        return pd.Series(1.0 / n, index=history.columns)


class FixedWeights(Strategy):
    """Rebalance back to a fixed mix, e.g. a 60/40 stock/bond portfolio."""

    def __init__(self, weights: dict[str, float]) -> None:
        total = sum(weights.values())
        if not np.isclose(total, 1.0):
            raise ValueError(f"Weights must sum to 1, got {total:.4f}")
        if any(w < 0 for w in weights.values()):
            raise ValueError("Negative weights (shorting) are not supported")
        self.weights = pd.Series(weights, dtype="float64")

    def target_weights(self, history: pd.DataFrame) -> pd.Series:
        missing = set(self.weights.index) - set(history.columns)
        if missing:
            raise KeyError(f"No price data for {sorted(missing)}")
        return self.weights.reindex(history.columns).fillna(0.0)


class InverseVolatility(Strategy):
    """Weight each asset by 1 / its recent volatility, so each contributes similar risk."""

    def __init__(self, lookback: int = 63) -> None:
        self.lookback = lookback

    def target_weights(self, history: pd.DataFrame) -> pd.Series:
        vol = history.tail(self.lookback).std(ddof=1)
        if (vol <= 0).any():
            raise ValueError("An asset had zero volatility over the lookback window")
        inv = 1.0 / vol
        return inv / inv.sum()


class MinVariance(Strategy):
    """Rolling minimum-variance portfolio, re-estimated at every rebalance."""

    def __init__(self, lookback: int = 252, shrinkage: float = 0.2) -> None:
        self.lookback = lookback
        self.shrinkage = shrinkage

    def target_weights(self, history: pd.DataFrame) -> pd.Series:
        _, cov = estimate_inputs(history.tail(self.lookback), shrinkage=self.shrinkage)
        return min_variance(cov)


class MaxSharpe(Strategy):
    """Rolling tangency portfolio. Very sensitive to noisy return estimates."""

    def __init__(self, lookback: int = 252, shrinkage: float = 0.2, risk_free: float = 0.0):
        self.lookback = lookback
        self.shrinkage = shrinkage
        self.risk_free = risk_free

    def target_weights(self, history: pd.DataFrame) -> pd.Series:
        mu, cov = estimate_inputs(history.tail(self.lookback), shrinkage=self.shrinkage)
        return max_sharpe(mu, cov, self.risk_free)


STRATEGIES: dict[str, type[Strategy]] = {
    "equal": EqualWeight,
    "inverse_vol": InverseVolatility,
    "min_variance": MinVariance,
    "max_sharpe": MaxSharpe,
}
