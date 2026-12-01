import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from riskengine import metrics


def series(values, start="2020-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype="float64")


def test_cagr_of_constant_return_matches_closed_form():
    daily = 0.0004
    r = series([daily] * 504)  # exactly two "years"
    assert metrics.annualized_return(r) == pytest.approx((1 + daily) ** 252 - 1)


def test_volatility_is_scaled_by_sqrt_time():
    r = series([0.01, -0.01] * 50)
    expected = np.std([0.01, -0.01] * 50, ddof=1) * np.sqrt(252)
    assert metrics.annualized_volatility(r) == pytest.approx(expected)


def test_sharpe_is_nan_for_zero_volatility():
    assert np.isnan(metrics.sharpe_ratio(series([0.001] * 10)))


def test_sortino_ignores_upside_volatility():
    calm_downside = series([0.03, -0.01, 0.04, -0.01, 0.05, -0.01])
    wild_downside = series([0.03, -0.05, 0.04, -0.05, 0.05, -0.05])
    assert metrics.sortino_ratio(calm_downside) > metrics.sortino_ratio(wild_downside)


def test_max_drawdown_on_known_path():
    # Wealth: 1.0 -> 1.10 -> 0.88 -> 0.99 -> 1.21 ; peak 1.10, trough 0.88 => -20%
    r = series([0.10, -0.20, 0.125, 2 / 9])
    dd = metrics.max_drawdown(r)
    assert dd.depth == pytest.approx(-0.20)
    assert dd.peak == r.index[0]
    assert dd.trough == r.index[1]
    assert dd.recovery == r.index[3]
    assert dd.duration_periods == 3


def test_drawdown_that_never_recovers():
    r = series([0.05, -0.30, 0.01])
    dd = metrics.max_drawdown(r)
    assert dd.recovery is None
    assert dd.depth < 0


def test_loss_on_first_day_is_a_drawdown():
    r = series([-0.10, 0.02])
    assert metrics.max_drawdown(r).depth == pytest.approx(-0.10)


def test_historical_var_and_cvar_on_uniform_losses():
    # 100 returns from -0.50 to +0.49. The 5% quantile interpolates between the 5th and
    # 6th smallest values (-0.46, -0.45) at position 0.05 * 99 = 4.95 -> -0.4505.
    r = series(np.arange(-50, 50) / 100)
    assert metrics.historical_var(r, 0.95) == pytest.approx(0.4505)
    assert metrics.conditional_var(r, 0.95) == pytest.approx(0.48, abs=1e-9)


def test_cvar_is_at_least_var(prices):
    r = prices["STOCKS"].pct_change().dropna()
    assert metrics.conditional_var(r) >= metrics.historical_var(r)


def test_beta_and_alpha_recover_known_values():
    rng = np.random.default_rng(0)
    bench = series(rng.normal(0.0003, 0.01, 500))
    skill = 0.0001  # a constant daily edge the benchmark can't explain
    levered = 1.5 * bench + skill
    beta, alpha = metrics.beta_alpha(levered, bench)
    assert beta == pytest.approx(1.5)
    assert alpha == pytest.approx(skill * 252)


def test_empty_series_raises():
    with pytest.raises(ValueError):
        metrics.annualized_return(pd.Series([], dtype="float64"))


@given(st.lists(st.floats(min_value=-0.2, max_value=0.2), min_size=5, max_size=200))
def test_drawdown_is_never_positive(values):
    dd = metrics.drawdown_series(series(values))
    assert (dd <= 1e-12).all()
