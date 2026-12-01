import numpy as np
import pandas as pd
import pytest

from riskengine import optimize

ASSETS = ["A", "B", "C"]
COV = pd.DataFrame(
    [[0.04, 0.006, 0.0], [0.006, 0.09, 0.01], [0.0, 0.01, 0.0225]], index=ASSETS, columns=ASSETS
)
MU = pd.Series([0.07, 0.10, 0.05], index=ASSETS)


def test_min_variance_matches_closed_form_when_unconstrained():
    # With weights allowed to go negative the answer is  w = Σ⁻¹1 / (1ᵀΣ⁻¹1).
    inv = np.linalg.inv(COV.to_numpy())
    expected = inv @ np.ones(3) / (np.ones(3) @ inv @ np.ones(3))
    w = optimize.min_variance(COV, bounds=(-5.0, 5.0))
    np.testing.assert_allclose(w.to_numpy(), expected, atol=1e-5)


def test_long_only_weights_are_valid():
    for w in (optimize.min_variance(COV), optimize.max_sharpe(MU, COV)):
        assert w.sum() == pytest.approx(1.0)
        assert (w >= 0).all()
        assert list(w.index) == ASSETS


def test_max_sharpe_beats_every_single_asset_and_equal_weight():
    def sharpe(w):
        return optimize.portfolio_return(w, MU) / optimize.portfolio_volatility(w, COV)

    best = sharpe(optimize.max_sharpe(MU, COV).to_numpy())
    candidates = [np.eye(3)[i] for i in range(3)] + [np.full(3, 1 / 3)]
    assert all(best >= sharpe(c) - 1e-9 for c in candidates)


def test_frontier_volatility_increases_with_return():
    frontier = optimize.efficient_frontier(MU, COV, n_points=15)
    assert len(frontier) >= 10
    assert frontier["return"].is_monotonic_increasing
    assert frontier["volatility"].diff().dropna().ge(-1e-7).all()
    np.testing.assert_allclose(frontier[ASSETS].sum(axis=1), 1.0, atol=1e-6)


def test_frontier_respects_weight_cap():
    frontier = optimize.efficient_frontier(MU, COV, n_points=10, bounds=(0.0, 0.5))
    assert frontier[ASSETS].max().max() <= 0.5 + 1e-6


def test_shrinkage_pulls_covariance_to_diagonal(prices):
    returns = prices.pct_change().dropna()
    _, sample = optimize.estimate_inputs(returns, shrinkage=0.0)
    _, diag = optimize.estimate_inputs(returns, shrinkage=1.0)
    off = ~np.eye(3, dtype=bool)
    assert np.allclose(diag.to_numpy()[off], 0.0)
    np.testing.assert_allclose(np.diag(diag), np.diag(sample))


def test_invalid_shrinkage_raises(prices):
    with pytest.raises(ValueError):
        optimize.estimate_inputs(prices.pct_change().dropna(), shrinkage=1.5)
