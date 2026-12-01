.PHONY: install test lint format demo clean

install:
	pip install -e ".[data,dev]"

test:
	pytest --cov=riskengine --cov-report=term-missing

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check --fix .

demo:
	riskengine backtest --tickers SPY TLT GLD VNQ --start 2010-01-01 --risk-free 0.02 --out reports
	riskengine frontier --tickers SPY TLT GLD VNQ --start 2015-01-01 --risk-free 0.02 --out reports

clean:
	rm -rf .pytest_cache .ruff_cache .coverage build dist *.egg-info src/*.egg-info
