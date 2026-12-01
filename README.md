# Portfolio Risk Engine

A small Python library and CLI for backtesting multi-asset portfolios, measuring their risk,
and building mean-variance optimal portfolios. It is written from first principles with
NumPy, pandas and SciPy, with no backtesting framework, so every number can be traced to a formula.

```bash
riskengine backtest --tickers SPY TLT GLD VNQ --start 2010-01-01
```

<!-- `make demo` creates reports/wealth.png; commit it and the chart shows here. -->

![Growth of $1 and drawdowns](reports/wealth.png)

## What it does

| Area             | Details                                                                                                                                                                           |
| ---------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Data**         | Pluggable price sources (Yahoo Finance or a local CSV) behind one interface. Cleans duplicates, fills only short gaps and rejects bad prices.                                     |
| **Risk metrics** | CAGR, volatility, Sharpe, Sortino, max drawdown (depth, peak, trough, recovery, duration), Calmar, historical and parametric VaR, CVaR (expected shortfall), CAPM beta and alpha. |
| **Optimization** | Long-only, fully invested minimum variance, maximum Sharpe (tangency) and the full efficient frontier. Optional covariance shrinkage. Weight caps.                                |
| **Backtesting**  | Daily close-to-close simulation with weekly, monthly, quarterly or yearly rebalancing, weight drift between rebalances, turnover tracking and transaction costs in basis points.  |
| **Strategies**   | Equal weight, fixed weights (such as 60/40), inverse volatility, rolling minimum variance and rolling max Sharpe. Adding one means writing a single method.                       |
| **Reporting**    | Markdown and CSV comparison tables, a wealth and drawdown chart, and an efficient frontier chart.                                                                                 |

## Quick start

```bash
git clone https://github.com/<your-username>/portfolio-risk-engine.git
cd portfolio-risk-engine
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[data,dev]"

make test     # 32 tests
make demo     # downloads real ETF prices and writes reports/
```

Compare strategies on your own tickers:

```bash
riskengine backtest --tickers SPY TLT GLD VNQ --start 2012-01-01 \
    --strategies equal inverse_vol min_variance --rebalance Q --cost-bps 10
riskengine frontier --tickers SPY TLT GLD VNQ --start 2015-01-01
```

Or use it as a library:

```python
from riskengine import Backtester
from riskengine.data import YahooSource
from riskengine.strategies import InverseVolatility

prices = YahooSource().get_prices(["SPY", "TLT", "GLD"], start="2012-01-01")
result = Backtester(prices, InverseVolatility(lookback=63), rebalance="M", cost_bps=5).run()
print(result.summary(risk_free=0.02))
```

## Results

US stocks (SPY), long-term Treasuries (TLT), gold (GLD) and REITs (VNQ), rebalanced monthly,
5 bps costs, 2% risk-free rate. Period: January 2011 to December 2026.

| Metric            | Equal weight | Inverse vol | Min variance | Max Sharpe |
| ----------------- | -----------: | ----------: | -----------: | ---------: |
| Annual return     |        7.93% |       8.20% |        8.84% |      9.83% |
| Annual volatility |       10.32% |       9.66% |        9.02% |     12.44% |
| Sharpe            |         0.60 |        0.66 |     **0.76** |       0.66 |
| Max drawdown      |       -25.2% |      -24.5% |   **-24.0%** |     -34.5% |
| CVaR (95%, daily) |        1.54% |       1.43% |    **1.32%** |      1.93% |
| Annual turnover   |         0.15 |        0.46 |         0.47 |       2.03 |

**Minimum variance had the best risk-adjusted return**: the highest Sharpe, the lowest volatility
and the smallest drawdown, while still out-earning equal weight. **Max Sharpe earned the most but
was the worst risk-adjusted choice.** It traded about 4 times as often as the others, fell 34.5%
in 2022, and ended with a lower Sharpe than minimum variance, because its expected-return
estimates were too noisy to act on.

The efficient frontier below is fitted on the full 2015–2026 history, so it shows what was
optimal _in hindsight_ (57% SPY / 43% GLD). The rolling backtest, which only sees past data,
couldn't get close to that, which is why look-ahead bias is the first thing to rule out in
any backtest.

![Efficient frontier](reports/frontier.png)

## Design decisions

**No look-ahead bias.** On each rebalance date the strategy sees returns _up to and
including_ that day. It trades at the close, so the new weights affect only the next
day's return. `test_no_lookahead_bias` checks this directly: it triples one asset's
price after a cutoff date and asserts that every weight and return before the cutoff
is unchanged.

**Weights drift.** Between rebalances, winners grow into larger weights and losers shrink.
That is how a real portfolio behaves, and it is why rebalancing produces turnover and
costs in the first place. A backtest that keeps weights fixed every day hides that cost.

**Costs on one-way turnover.** Turnover is `sum(|target - current|) / 2` (the share of the
portfolio that changes hands). The cost is `turnover × bps`, taken out of that day's return.

**Gaps are filled only up to 5 days.** Forward-filling a long gap would invent a flat,
zero-volatility stretch and flatter the Sharpe ratio. Long gaps are left as missing,
and the backtester refuses to run on them.

**Covariance shrinkage.** Sample covariance matrices are noisy, and an optimizer
treats that noise as a real opportunity. That gives unstable, concentrated weights.
Shrinking toward the diagonal is a simple, explainable fix. The max-Sharpe strategy is
still the least stable in the comparison, because it also depends on expected-return
estimates, which are far noisier than volatilities. That is a known result, and the
backtest shows it.

**Simple returns throughout.** Portfolio returns are weighted sums of simple returns.
Log returns don't aggregate across assets, so they are not used here.

## Formulas

| Metric               | Definition                                       |
| -------------------- | ------------------------------------------------ | --------------------- |
| CAGR                 | `(∏(1 + r_t))^(252 / N) − 1`                     |
| Volatility           | `std(r) × √252`                                  |
| Sharpe               | `mean(r − r_f) / std(r − r_f) × √252`            |
| Sortino              | `mean(r − r_f) / √mean(min(r − r_f, 0)²) × √252` |
| Max drawdown         | `min_t (W_t / max_{s≤t} W_s − 1)`                |
| Historical VaR (95%) | `−quantile(r, 5%)`                               |
| CVaR (95%)           | `−mean(r                                         | r ≤ quantile(r, 5%))` |
| Beta                 | `cov(r − r_f, m − r_f) / var(m − r_f)`           |

## Project layout

```
src/riskengine/
  data.py        price sources and cleaning
  metrics.py     return and risk metrics
  optimize.py    mean-variance optimization
  strategies.py  allocation strategies
  backtest.py    the simulation loop
  report.py      tables and charts
  cli.py         command-line interface
tests/           pytest + hypothesis (property-based) tests
```

## Limitations

- Daily data and close-to-close execution, with no intraday fills or slippage model beyond a flat cost.
- Long-only. No leverage, shorting or cash yield.
- Past performance and estimated inputs say little about future returns. This is a learning
  and research tool, not investment advice.

## License

MIT
