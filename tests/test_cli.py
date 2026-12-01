from riskengine.cli import main


def test_backtest_and_frontier_write_reports(prices, tmp_path):
    csv = tmp_path / "prices.csv"
    prices.rename_axis("date").to_csv(csv)
    out = tmp_path / "reports"
    common = ["--csv", str(csv), "--tickers", "STOCKS", "BONDS", "GOLD", "--out", str(out)]

    main(["backtest", *common, "--start", "2018-01-01"])
    main(["frontier", *common, "--start", "2018-01-01"])

    for name in ("summary.md", "summary.csv", "wealth.png", "frontier.csv", "frontier.png"):
        assert (out / name).stat().st_size > 0
    assert "sharpe" in (out / "summary.md").read_text()
