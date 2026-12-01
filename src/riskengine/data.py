"""Loading and cleaning price data.

Every source returns the same shape: a DataFrame of adjusted close prices,
indexed by a sorted, unique DatetimeIndex, one column per ticker. Keeping one
contract means the rest of the engine never cares where prices came from.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import pandas as pd


class PriceSource(Protocol):
    """Anything that can return a price panel for tickers over a date range."""

    def get_prices(
        self, tickers: list[str], start: str, end: str | None = None
    ) -> pd.DataFrame: ...


class CSVSource:
    """Reads a wide CSV: a date column followed by one price column per ticker."""

    def __init__(self, path: str | Path, date_column: str = "date") -> None:
        self.path = Path(path)
        self.date_column = date_column

    def get_prices(self, tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
        raw = pd.read_csv(self.path, parse_dates=[self.date_column], index_col=self.date_column)
        missing = sorted(set(tickers) - set(raw.columns))
        if missing:
            raise KeyError(f"Tickers not found in {self.path.name}: {missing}")
        return clean_prices(raw.loc[start:end, tickers])


class YahooSource:
    """Downloads adjusted closes from Yahoo Finance (needs the optional `yfinance` extra)."""

    def get_prices(self, tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
        try:
            import yfinance as yf
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError("Install the data extra: pip install -e '.[data]'") from exc

        raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
        if raw.empty:
            raise ValueError(f"No data returned for {tickers} from {start} to {end}")
        closes = raw["Close"]
        if isinstance(closes, pd.Series):  # a single ticker comes back as a Series
            closes = closes.to_frame(tickers[0])
        return clean_prices(closes[tickers])


def clean_prices(prices: pd.DataFrame, max_gap: int = 5) -> pd.DataFrame:
    """Sort, de-duplicate and fill short gaps in a price panel.

    - Duplicate dates keep the last observation.
    - Gaps of up to `max_gap` rows are forward-filled (holidays, halted days).
      Longer gaps are left as NaN on purpose: silently filling a month of
      missing data would invent a flat, zero-volatility stretch.
    - Leading rows before every ticker has a price are dropped, so returns are
      computed on a common start date.
    """
    if prices.empty:
        raise ValueError("Price panel is empty")

    out = prices.copy()
    out.index = pd.to_datetime(out.index)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.apply(pd.to_numeric, errors="coerce")

    if (out <= 0).any().any():
        raise ValueError("Prices must be strictly positive")

    out = out.ffill(limit=max_gap)
    first_complete = out.dropna().index.min()
    if first_complete is pd.NaT or pd.isna(first_complete):
        raise ValueError("No date where every ticker has a price")
    return out.loc[first_complete:]
