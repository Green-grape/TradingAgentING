"""FMP insider transactions with a filing-date cutoff for historical runs."""

import json
import os
from datetime import date, timedelta

import exchange_calendars
import requests

from tradingagents.dataflows.date_window import is_historical
from tradingagents.dataflows.errors import VendorNotConfiguredError, VendorUnavailableError
from tradingagents.dataflows.net import get_scrubbed

_URL = "https://financialmodelingprep.com/stable/insider-trading/search"
_PAGE_SIZE = 100
_MAX_PAGES = 50
_REPORT_LIMIT = 30
_FIELDS = (
    "filingDate",
    "transactionDate",
    "transactionType",
    "reportingName",
    "securitiesTransacted",
    "price",
    "url",
)


def _fetch_page(symbol: str, page: int, api_key: str) -> list[dict]:
    try:
        response = get_scrubbed(
            _URL,
            params={"symbol": symbol, "page": page, "limit": _PAGE_SIZE, "apikey": api_key},
            timeout=15.0,
            secret=api_key,
        )
        rows = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise VendorUnavailableError(f"FMP insider search failed ({type(exc).__name__})") from None
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise VendorUnavailableError("FMP insider search returned an invalid or rejected response")
    return rows


def _filing_date(row: dict) -> date | None:
    try:
        return date.fromisoformat(row.get("filingDate"))
    except (TypeError, ValueError):
        return None


def get_insider_transactions(symbol: str, as_of_date: str | None = None) -> str:
    """Return recent US insider filings; historical runs use the next NYSE session."""
    api_key = os.getenv("FMP_API_KEY", "").strip()
    if not api_key:
        raise VendorNotConfiguredError("FMP_API_KEY is missing")

    symbol = symbol.strip().upper()
    cutoff = None
    if is_historical(as_of_date):
        analysis_date = date.fromisoformat(as_of_date)
        calendar = exchange_calendars.get_calendar(
            "XNYS",
            start=(analysis_date - timedelta(days=14)).isoformat(),
            end=(analysis_date + timedelta(days=14)).isoformat(),
        )
        # A filing is usable once a regular session strictly after it has started.
        # On a weekend or holiday, that is equivalent to cutting at the last open session.
        cutoff = calendar.date_to_session(as_of_date, direction="previous").date()

    eligible = []
    previous_rows = None
    for page in range(_MAX_PAGES):
        rows = _fetch_page(symbol, page, api_key)
        if rows and rows == previous_rows:
            raise VendorUnavailableError("FMP insider search repeated a page")
        for row in rows:
            filed = _filing_date(row)
            if filed is not None and (cutoff is None or filed < cutoff):
                eligible.append((filed, row))
        if len(eligible) >= _REPORT_LIMIT or len(rows) < _PAGE_SIZE:
            break
        previous_rows = rows
    else:
        raise VendorUnavailableError("FMP insider search reached its page limit for this date")

    header = f"# FMP Insider Transactions for {symbol}\n"
    if cutoff is not None:
        header += f"Analysis date: {as_of_date}. Includes filings before the {cutoff} US trading session.\n"
    if not eligible:
        return header + "FMP returned no eligible dated filings."

    eligible.sort(key=lambda item: item[0], reverse=True)
    report = [{field: row.get(field) for field in _FIELDS} for _, row in eligible[:_REPORT_LIMIT]]
    return header + "\n" + json.dumps(report, ensure_ascii=False, indent=2)
