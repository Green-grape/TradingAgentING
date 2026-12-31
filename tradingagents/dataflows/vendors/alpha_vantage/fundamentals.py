"""Alpha Vantage fundamentals with SEC filing-date checks for historical runs."""

from tradingagents.dataflows.date_window import withhold_live_profile
from tradingagents.dataflows.errors import NoMarketDataError
from tradingagents.dataflows.vendors.alpha_vantage.common import _make_api_request


def get_fundamentals(ticker: str, as_of_date: str = None) -> str:
    """Return the current overview; historical overview values are unavailable."""
    withheld = withhold_live_profile(as_of_date, ticker)
    if withheld:
        return withheld
    return _make_api_request("OVERVIEW", {"symbol": ticker})


def _statement(ticker: str, function: str, as_of_date: str | None):
    if as_of_date:
        raise NoMarketDataError(
            ticker, ticker,
            "Alpha Vantage statements have no as-filed accession or vintage; "
            f"cannot establish which values were public by {as_of_date}. Use SEC EDGAR where available",
        )
    return _make_api_request(function, {"symbol": ticker})


def get_balance_sheet(ticker: str, freq: str = "quarterly", as_of_date: str = None):
    return _statement(ticker, "BALANCE_SHEET", as_of_date)


def get_cashflow(ticker: str, freq: str = "quarterly", as_of_date: str = None):
    return _statement(ticker, "CASH_FLOW", as_of_date)


def get_income_statement(ticker: str, freq: str = "quarterly", as_of_date: str = None):
    return _statement(ticker, "INCOME_STATEMENT", as_of_date)


if __name__ == "__main__":
    import sys
    import pprint
    from dotenv import load_dotenv
    from pathlib import Path

    env_path = Path(__file__).resolve().parents[4] / ".env"
    load_dotenv(env_path)

    ticker = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    as_of = sys.argv[2] if len(sys.argv) > 2 else "2020-01-01"
    with open(f"{ticker}_balance_sheet.json", "w") as f:
        f.write(get_balance_sheet(ticker, as_of_date=as_of))
    with open(f"{ticker}_cashflow.json", "w") as f:
        f.write(get_cashflow(ticker, as_of_date=as_of))
    with open(f"{ticker}_income_statement.json", "w") as f:
        f.write(get_income_statement(ticker, as_of_date=as_of))
