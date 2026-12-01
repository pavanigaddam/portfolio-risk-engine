import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def prices() -> pd.DataFrame:
    """Three correlated assets following geometric Brownian motion, 4 years of business days.

    Seeded so every test run sees the same numbers.
    """
    rng = np.random.default_rng(42)
    n = 252 * 4
    dates = pd.bdate_range("2018-01-01", periods=n)
    mu = np.array([0.08, 0.04, 0.06]) / 252
    vol = np.array([0.18, 0.07, 0.15]) / np.sqrt(252)
    corr = np.array([[1.0, -0.2, 0.3], [-0.2, 1.0, 0.1], [0.3, 0.1, 1.0]])
    cov = np.outer(vol, vol) * corr
    rets = rng.multivariate_normal(mu, cov, size=n)
    px = 100 * np.cumprod(1 + rets, axis=0)
    return pd.DataFrame(px, index=dates, columns=["STOCKS", "BONDS", "GOLD"])
