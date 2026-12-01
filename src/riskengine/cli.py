"""Command-line entry point.

Examples
--------
    riskengine backtest --tickers SPY TLT GLD VNQ --start 2010-01-01
    riskengine backtest --csv data/prices.csv --tickers A B C --strategies equal min_variance
    riskengine frontier --tickers SPY TLT GLD VNQ --start 2015-01-01
"""

from __future__ import annotations

import argparse
from pathlib import Path

from riskengine import optimize, report
from riskengine.backtest import Backtester
from riskengine.data import CSVSource, YahooSource
from riskengine.strategies import STRATEGIES


def _source(args):
    return CSVSource(args.csv) if args.csv else YahooSource()


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--tickers", nargs="+", required=True)
    p.add_argument("--start", default="2010-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--csv", help="Read prices from a wide CSV instead of downloading")
    p.add_argument("--out", default="reports", help="Output folder")
    p.add_argument("--risk-free", type=float, default=0.02, help="Annual risk-free rate")


def cmd_backtest(args) -> None:
    prices = _source(args).get_prices(args.tickers, args.start, args.end)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results = []
    for name in args.strategies:
        strategy = STRATEGIES[name]()
        bt = Backtester(prices, strategy, rebalance=args.rebalance, cost_bps=args.cost_bps)
        results.append(bt.run())

    # Compare strategies over the same window (the one with the longest warm-up decides).
    common_start = max(r.returns.index[0] for r in results)
    results = [r.trim(common_start) for r in results]

    table = report.comparison_table(results, args.risk_free)
    md = report.to_markdown(table)
    (out / "summary.md").write_text(
        f"# Backtest: {', '.join(args.tickers)}\n\n"
        f"{common_start:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}, "
        f"rebalance {args.rebalance}, costs {args.cost_bps} bps, rf {args.risk_free:.1%}\n\n{md}\n"
    )
    table.to_csv(out / "summary.csv")
    report.plot_wealth(results, out / "wealth.png")
    print(md)
    print(f"\nSaved report to {out.resolve()}")


def cmd_frontier(args) -> None:
    prices = _source(args).get_prices(args.tickers, args.start, args.end)
    returns = prices.pct_change().dropna()
    mu, cov = optimize.estimate_inputs(returns, shrinkage=args.shrinkage)

    frontier = optimize.efficient_frontier(mu, cov)
    w_min = optimize.min_variance(cov)
    w_tan = optimize.max_sharpe(mu, cov, args.risk_free)

    def point(w):
        return optimize.portfolio_volatility(w, cov), optimize.portfolio_return(w, mu)

    points = {t: (float(cov.loc[t, t] ** 0.5), float(mu[t])) for t in args.tickers}
    points |= {"Min variance": point(w_min), "Max Sharpe": point(w_tan)}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frontier.to_csv(out / "frontier.csv", index=False)
    report.plot_frontier(frontier, points, out / "frontier.png")
    print("Min-variance weights:\n" + w_min.round(3).to_string())
    print("\nMax-Sharpe weights:\n" + w_tan.round(3).to_string())
    print(f"\nSaved frontier to {out.resolve()}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="riskengine", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    bt = sub.add_parser("backtest", help="Backtest and compare allocation strategies")
    _common(bt)
    bt.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    bt.add_argument("--rebalance", default="M", choices=["D", "W", "M", "Q", "Y"])
    bt.add_argument("--cost-bps", type=float, default=5.0)
    bt.set_defaults(func=cmd_backtest)

    fr = sub.add_parser("frontier", help="Plot the efficient frontier")
    _common(fr)
    fr.add_argument("--shrinkage", type=float, default=0.2)
    fr.set_defaults(func=cmd_frontier)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
