import numpy as np
import pandas as pd
import pytest

from riskengine.backtest import Backtester, rebalance_dates
from riskengine.data import clean_prices
from riskengine.strategies import EqualWeight, FixedWeights, InverseVolatility, MinVariance


def test_rebalance_dates_are_last_trading_day_of_month():
    idx = pd.bdate_range("2024-01-01", "2024-03-31")
    got = rebalance_dates(idx, "M")
    assert list(got) == [
        pd.Timestamp("2024-01-31"),
        pd.Timestamp("2024-02-29"),
        pd.Timestamp("2024-03-29"),
    ]


def test_buy_and_hold_single_asset_matches_the_asset(prices):
    res = Backtester(
        prices, FixedWeights({"STOCKS": 1.0, "BONDS": 0.0, "GOLD": 0.0}), cost_bps=0
    ).run()
    asset = prices["STOCKS"].pct_change().loc[res.returns.index[1:]]
    np.testing.assert_allclose(res.returns.iloc[1:], asset, atol=1e-12)


def test_weights_always_sum_to_one(prices):
    res = Backtester(prices, InverseVolatility(63), rebalance="M").run()
    np.testing.assert_allclose(res.weights.sum(axis=1), 1.0, atol=1e-9)


def test_weights_drift_between_rebalances(prices):
    res = Backtester(prices, EqualWeight(), rebalance="Q", cost_bps=0).run()
    mid_quarter = res.weights.iloc[30]
    assert not np.allclose(mid_quarter, 1 / 3)


def test_costs_reduce_returns(prices):
    free = Backtester(prices, EqualWeight(), rebalance="W", cost_bps=0).run()
    costly = Backtester(prices, EqualWeight(), rebalance="W", cost_bps=50).run()
    assert costly.wealth.iloc[-1] < free.wealth.iloc[-1]
    assert costly.costs.sum() > 0


def test_more_frequent_rebalancing_means_more_turnover(prices):
    monthly = Backtester(prices, EqualWeight(), rebalance="M").run()
    yearly = Backtester(prices, EqualWeight(), rebalance="Y").run()
    assert monthly.annual_turnover > yearly.annual_turnover


@pytest.mark.parametrize("strategy", [InverseVolatility(63), MinVariance(252)])
def test_no_lookahead_bias(prices, strategy):
    """Changing prices *after* a date must not change any weight chosen on or before it."""
    cutoff = prices.index[700]
    shocked = prices.copy()
    shocked.loc[shocked.index > cutoff, "STOCKS"] *= 3.0  # a jump the strategy can't know about

    base = Backtester(prices, strategy).run()
    alt = Backtester(shocked, strategy).run()

    before = base.weights.index <= cutoff
    pd.testing.assert_frame_equal(base.weights.loc[before], alt.weights.loc[before])
    pd.testing.assert_series_equal(base.returns.loc[before], alt.returns.loc[before])


def test_lookback_longer_than_history_raises(prices):
    with pytest.raises(ValueError, match="Not enough history"):
        Backtester(prices.iloc[:100], MinVariance(lookback=252)).run()


def test_fixed_weights_must_sum_to_one():
    with pytest.raises(ValueError):
        FixedWeights({"A": 0.7, "B": 0.2})


def test_clean_prices_fills_short_gaps_only():
    idx = pd.bdate_range("2024-01-01", periods=20)
    px = pd.DataFrame({"A": np.linspace(100, 120, 20), "B": np.linspace(50, 60, 20)}, index=idx)
    px.iloc[3:5, 0] = np.nan  # 2-day gap: filled
    px.iloc[10:18, 1] = np.nan  # 8-day gap: left alone
    out = clean_prices(px, max_gap=5)
    assert out["A"].notna().all()
    assert out["B"].isna().sum() == 3


def test_clean_prices_rejects_non_positive():
    idx = pd.bdate_range("2024-01-01", periods=3)
    with pytest.raises(ValueError):
        clean_prices(pd.DataFrame({"A": [1.0, 0.0, 2.0]}, index=idx))
