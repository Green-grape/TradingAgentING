"""FMP insider transactions with a filing-date cutoff for historical runs."""

import json
import os
from datetime import date, datetime

import requests

from tradingagents.dataflows.date_window import ny_date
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
        value = row.get("filingDate")
        if len(value) == 10:
            return date.fromisoformat(value)
        stamp = datetime.fromisoformat(value)
        # FMP does not specify the timezone of naive filing timestamps.
        return ny_date(stamp) if stamp.tzinfo else stamp.date()
    except (TypeError, ValueError):
        return None


def get_insider_transactions(symbol: str, as_of_date: str | None = None) -> str:
    """Return recent US insider filings public by the inclusive New York date."""
    api_key = os.getenv("FMP_API_KEY", "").strip()
    if not api_key:
        raise VendorNotConfiguredError("FMP_API_KEY is missing")

    symbol = symbol.strip().upper()
    cutoff = date.fromisoformat(as_of_date) if as_of_date else None

    eligible = []
    previous_rows = None
    for page in range(_MAX_PAGES):
        rows = _fetch_page(symbol, page, api_key)
        if rows and rows == previous_rows:
            raise VendorUnavailableError("FMP insider search repeated a page")
        for row in rows:
            filed = _filing_date(row)
            if filed is not None and (cutoff is None or filed <= cutoff):
                eligible.append((filed, row))
        if len(eligible) >= _REPORT_LIMIT or len(rows) < _PAGE_SIZE:
            break
        previous_rows = rows
    else:
        raise VendorUnavailableError("FMP insider search reached its page limit for this date")

    header = f"# FMP Insider Transactions for {symbol}\n"
    if cutoff is not None:
        header += f"Information cutoff: {cutoff} inclusive (filing date; naive vendor timestamps have no verified timezone).\n"
    if not eligible:
        return header + "FMP returned no eligible dated filings."

    eligible.sort(key=lambda item: item[0], reverse=True)
    report = [{field: row.get(field) for field in _FIELDS} for _, row in eligible[:_REPORT_LIMIT]]
    return header + "\n" + json.dumps(report, ensure_ascii=False, indent=2)
