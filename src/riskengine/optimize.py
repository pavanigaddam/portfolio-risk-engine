"""Mean-variance optimization (Markowitz) with long-only, fully-invested constraints.

All inputs are annualized: `mu` is a vector of expected annual returns and
`cov` is the annual covariance matrix. Use `estimate_inputs` to get them from
a panel of daily returns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from riskengine.metrics import TRADING_DAYS


def estimate_inputs(
    returns: pd.DataFrame, periods_per_year: int = TRADING_DAYS, shrinkage: float = 0.0
) -> tuple[pd.Series, pd.DataFrame]:
    """Annualized mean returns and covariance from periodic returns.

    `shrinkage` in [0, 1] pulls the sample covariance toward its diagonal.
    Sample covariances are noisy, and the optimizer tends to exploit that
    noise; a little shrinkage gives more stable weights.
    """
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage must be between 0 and 1")
    clean = returns.dropna()
    mu = clean.mean() * periods_per_year
    sample = clean.cov() * periods_per_year
    target = pd.DataFrame(np.diag(np.diag(sample)), index=sample.index, columns=sample.columns)
    cov = (1.0 - shrinkage) * sample + shrinkage * target
    return mu, cov


def portfolio_return(weights: np.ndarray, mu: np.ndarray) -> float:
    return float(np.asarray(weights) @ np.asarray(mu))


def portfolio_volatility(weights: np.ndarray, cov: np.ndarray) -> float:
    w = np.asarray(weights)
    return float(np.sqrt(w @ np.asarray(cov) @ w))


def _solve(objective, n: int, extra_constraints=(), bounds=(0.0, 1.0)) -> np.ndarray:
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}, *extra_constraints]
    x0 = np.full(n, 1.0 / n)
    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=[bounds] * n,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1_000},
    )
    if not result.success:
        raise RuntimeError(f"Optimizer did not converge: {result.message}")
    w = np.clip(result.x, bounds[0], bounds[1])
    return w / w.sum()


def _as_series(weights: np.ndarray, like: pd.Series | pd.DataFrame | np.ndarray) -> pd.Series:
    index = like.index if hasattr(like, "index") else range(len(weights))
    return pd.Series(weights, index=index, name="weight")


def min_variance(cov: pd.DataFrame | np.ndarray, bounds=(0.0, 1.0)) -> pd.Series:
    """Weights with the lowest possible volatility."""
    c = np.asarray(cov)
    w = _solve(lambda w: w @ c @ w, len(c), bounds=bounds)
    return _as_series(w, cov)


def max_sharpe(
    mu: pd.Series | np.ndarray,
    cov: pd.DataFrame | np.ndarray,
    risk_free: float = 0.0,
    bounds=(0.0, 1.0),
) -> pd.Series:
    """Tangency portfolio: weights with the highest (return - rf) / volatility."""
    m, c = np.asarray(mu), np.asarray(cov)

    def negative_sharpe(w):
        vol = np.sqrt(w @ c @ w)
        return -(w @ m - risk_free) / vol if vol > 0 else 0.0

    w = _solve(negative_sharpe, len(m), bounds=bounds)
    return _as_series(w, mu)


def efficient_frontier(
    mu: pd.Series | np.ndarray,
    cov: pd.DataFrame | np.ndarray,
    n_points: int = 40,
    bounds=(0.0, 1.0),
) -> pd.DataFrame:
    """Minimum volatility achievable at each target return, from the min-variance point upward.

    Returns one row per point with `return`, `volatility` and one column per asset weight.
    """
    m, c = np.asarray(mu), np.asarray(cov)
    w_min = min_variance(c, bounds).to_numpy()
    low = portfolio_return(w_min, m)
    # Highest return reachable under the weight bounds.
    w_max = _solve(lambda w: -(w @ m), len(m), bounds=bounds)
    high = portfolio_return(w_max, m)

    names = list(mu.index) if hasattr(mu, "index") else [f"asset_{i}" for i in range(len(m))]
    rows = []
    for target in np.linspace(low, high, n_points):
        cons = ({"type": "eq", "fun": lambda w, t=target: w @ m - t},)
        try:
            w = _solve(lambda w: w @ c @ w, len(m), cons, bounds)
        except RuntimeError:
            continue  # an unreachable target near the edge; skip it rather than fail the frontier
        rows.append(
            {"return": portfolio_return(w, m), "volatility": portfolio_volatility(w, c)}
            | dict(zip(names, w, strict=True))
        )
    return pd.DataFrame(rows)
