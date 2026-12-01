"""Return and risk metrics for a series of periodic (usually daily) returns.

Conventions used throughout:
- Inputs are *simple* returns (r_t = P_t / P_{t-1} - 1), not log returns.
- `periods_per_year` defaults to 252 trading days.
- The risk-free rate is an annual rate and is converted to a per-period rate
  geometrically: (1 + rf) ** (1 / periods_per_year) - 1.
- VaR and CVaR are reported as positive numbers meaning "loss".
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252


def _clean(returns: pd.Series) -> pd.Series:
    r = pd.Series(returns, dtype="float64").dropna()
    if r.empty:
        raise ValueError("Return series is empty")
    return r


def per_period_rate(annual_rate: float, periods_per_year: int = TRADING_DAYS) -> float:
    return (1.0 + annual_rate) ** (1.0 / periods_per_year) - 1.0


def cumulative_returns(returns: pd.Series) -> pd.Series:
    """Growth of $1: (1 + r_1)(1 + r_2)...(1 + r_t)."""
    return (1.0 + _clean(returns)).cumprod()


def annualized_return(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Compound annual growth rate (CAGR)."""
    r = _clean(returns)
    growth = float((1.0 + r).prod())
    years = len(r) / periods_per_year
    return growth ** (1.0 / years) - 1.0


def annualized_volatility(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    return float(_clean(returns).std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(
    returns: pd.Series, risk_free: float = 0.0, periods_per_year: int = TRADING_DAYS
) -> float:
    """Annualized mean excess return divided by annualized volatility of excess returns."""
    excess = _clean(returns) - per_period_rate(risk_free, periods_per_year)
    sd = excess.std(ddof=1)
    if sd < 1e-12:  # constant returns: ratio is undefined, not infinite
        return float("nan")
    return float(excess.mean() / sd * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series, risk_free: float = 0.0, periods_per_year: int = TRADING_DAYS
) -> float:
    """Like Sharpe, but only penalizes downside deviation below the risk-free rate."""
    excess = _clean(returns) - per_period_rate(risk_free, periods_per_year)
    downside = np.minimum(excess, 0.0)
    downside_dev = np.sqrt((downside**2).mean())
    if downside_dev == 0:
        return float("nan")
    return float(excess.mean() / downside_dev * np.sqrt(periods_per_year))


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Percent below the running peak of the wealth curve (0 at new highs, else negative)."""
    wealth = cumulative_returns(returns)
    # Include the starting $1 so a loss on day one counts as a drawdown.
    peak = np.maximum(wealth.cummax(), 1.0)
    return wealth / peak - 1.0


@dataclass(frozen=True)
class Drawdown:
    depth: float  # e.g. -0.34 means a 34% fall from peak
    peak: pd.Timestamp | None
    trough: pd.Timestamp | None
    recovery: pd.Timestamp | None  # None if the peak was never regained
    duration_periods: int  # peak -> recovery (or -> end of data)


def max_drawdown(returns: pd.Series) -> Drawdown:
    """Deepest peak-to-trough fall and how long it took to recover."""
    dd = drawdown_series(returns)
    trough = dd.idxmin()
    depth = float(dd.loc[trough])
    if depth == 0:
        return Drawdown(0.0, None, None, None, 0)

    before = dd.loc[:trough]
    at_peak = before[before == 0]
    peak = at_peak.index[-1] if len(at_peak) else None  # None: fell from the starting value

    after = dd.loc[trough:]
    recovered = after[after >= 0]
    recovery = recovered.index[0] if len(recovered) else None

    start_pos = dd.index.get_loc(peak) if peak is not None else 0
    end_pos = dd.index.get_loc(recovery) if recovery is not None else len(dd) - 1
    return Drawdown(depth, peak, trough, recovery, int(end_pos - start_pos))


def calmar_ratio(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    depth = max_drawdown(returns).depth
    if depth == 0:
        return float("nan")
    return annualized_return(returns, periods_per_year) / abs(depth)


def historical_var(returns: pd.Series, level: float = 0.95) -> float:
    """Loss not exceeded on `level` of periods, read straight off the empirical distribution."""
    return float(-np.quantile(_clean(returns), 1.0 - level))


def parametric_var(returns: pd.Series, level: float = 0.95) -> float:
    """Gaussian VaR: assumes returns are normal (understates fat-tailed risk)."""
    r = _clean(returns)
    z = stats.norm.ppf(1.0 - level)
    return float(-(r.mean() + z * r.std(ddof=1)))


def conditional_var(returns: pd.Series, level: float = 0.95) -> float:
    """Expected shortfall: the average loss on the days that breach historical VaR."""
    r = _clean(returns)
    cutoff = np.quantile(r, 1.0 - level)
    tail = r[r <= cutoff]
    return float(-tail.mean())


def beta_alpha(
    returns: pd.Series,
    benchmark: pd.Series,
    risk_free: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> tuple[float, float]:
    """CAPM beta and annualized alpha from an OLS regression of excess returns."""
    rf = per_period_rate(risk_free, periods_per_year)
    joined = pd.concat([_clean(returns), _clean(benchmark)], axis=1, join="inner").dropna()
    if len(joined) < 3:
        raise ValueError("Need at least 3 overlapping periods to estimate beta")
    y = joined.iloc[:, 0] - rf
    x = joined.iloc[:, 1] - rf
    beta = float(np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1))
    alpha_per_period = float(y.mean() - beta * x.mean())
    return beta, alpha_per_period * periods_per_year


@dataclass(frozen=True)
class Summary:
    annual_return: float
    annual_volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    var_95: float
    cvar_95: float
    best_period: float
    worst_period: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def summary(
    returns: pd.Series, risk_free: float = 0.0, periods_per_year: int = TRADING_DAYS
) -> Summary:
    r = _clean(returns)
    return Summary(
        annual_return=annualized_return(r, periods_per_year),
        annual_volatility=annualized_volatility(r, periods_per_year),
        sharpe=sharpe_ratio(r, risk_free, periods_per_year),
        sortino=sortino_ratio(r, risk_free, periods_per_year),
        max_drawdown=max_drawdown(r).depth,
        calmar=calmar_ratio(r, periods_per_year),
        var_95=historical_var(r, 0.95),
        cvar_95=conditional_var(r, 0.95),
        best_period=float(r.max()),
        worst_period=float(r.min()),
    )
