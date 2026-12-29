"""Sharadar additions to an existing overview, keyed by the requested as-of date."""

import json
import os
import re
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from math import isfinite
from numbers import Real
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import requests

from tradingagents.dataflows.fmp.overview import MarketOverview, _number
from tradingagents.dataflows.net import get_scrubbed
from tradingagents.dataflows.vendors.overview_validation import Evidence, classify
from tradingagents.dataflows.vendors.sharadar_overview import BASE, SharadarUnavailable

SECTORS = {
    name.casefold(): name
    for name in (
        "Technology",
        "Healthcare",
        "Financial Services",
        "Consumer Cyclical",
        "Consumer Defensive",
        "Industrials",
        "Energy",
        "Utilities",
        "Real Estate",
        "Basic Materials",
        "Communication Services",
    )
}
SECTORS.update(
    {
        "information technology": "Technology",
        "health care": "Healthcare",
        "financials": "Financial Services",
        "consumer discretionary": "Consumer Cyclical",
        "consumer staples": "Consumer Defensive",
        "materials": "Basic Materials",
        "communications": "Communication Services",
    }
)
COMMERCIAL_PAPER_REASON = (
    "Definition: debtc aggregates current debt and cannot identify commercial paper"
)
INCOME_FIELDS = {"GrossProfitTTM", "EBITDA"}
DAILY_FIELDS = {"PERatio", "TrailingPE", "EVToEBITDA", "EVToRevenue", "DividendYield"}
FIELDS = INCOME_FIELDS | DAILY_FIELDS | {"Sector", "ShortTermBorrowings", "CommercialPaper"}
EXCLUDED = {
    "AnalystTargetPrice",
    "ForwardPE",
    "PEGRatio",
    "ForwardEPS",
    "AnalystEarningsEstimates",
    "PercentInsiders",
    "PercentInstitutions",
    "SharesFloat",
}


def is_missing(value):
    return value is None or isinstance(value, Real) and not isfinite(value)


def _day(value):
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def _symbol(value):
    return re.sub(r"-([A-Z])$", r".\1", str(value).strip().upper())


def _cik(value):
    value = str(value or "")
    return int(value) if re.fullmatch(r"[0-9]{1,10}", value) else None


def _ticker_cik(row):
    url = urlparse(row.get("secfilings") or "")
    if url.hostname not in {"sec.gov", "www.sec.gov"}:
        return None
    return _cik(next(iter(parse_qs(url.query.lower()).get("cik", ())), None))


@lru_cache(maxsize=512)
def _read(api_key, table, ticker, *, start=None, end=None, dimension=None):
    params = {"api_key": api_key, "ticker": ticker, "format": "json"}
    if table == "tickers":
        params.update(table="stocks", limit=20)
    else:
        # Request the two newest observations so conflicting same-day rows
        # can be detected. SF1 calls use Sharadar's date alias for datekey.
        params.update({"from": start, "to": end, "sort": "date.desc", "limit": 2})
    if dimension:
        params["dimension"] = dimension
    try:
        response = get_scrubbed(
            BASE + table,
            params=params,
            secret=api_key,
            timeout=8,
            passthrough=(400, 401, 402, 403, 404, 422, 429, 500, 502, 503, 504),
        )
        if response.status_code != 200:
            raise SharadarUnavailable(f"HTTP {response.status_code}")
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise SharadarUnavailable(type(exc).__name__) from None
    rows = payload.get("data") if isinstance(payload, dict) else None
    if (
        not isinstance(rows, list)
        or payload.get("count") != len(rows)
        or len(rows) > params["limit"]
        or table == "tickers"
        and len(rows) == params["limit"]
        or any(not isinstance(row, dict) for row in rows)
    ):
        raise SharadarUnavailable("Invalid or incomplete response")
    return rows


@dataclass
class PITSnapshot:
    ticker: dict
    daily: dict
    art: dict
    arq: dict
    status: dict
    ticker_capture: str | None = None
    stocks: dict | None = None


def _datekey(row):
    return _day(row.get("datekey", row.get("date")))


@lru_cache(maxsize=4)
def _ticker_archive(path, mtime):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or any(
        _day(stamp) is None
        or not isinstance(rows, list)
        or any(not isinstance(row, dict) for row in rows)
        for stamp, rows in payload.items()
    ):
        raise ValueError("Invalid TICKERS archive")
    return payload


def _archived_tickers(symbol, as_of_date):
    path = os.getenv("SHARADAR_TICKERS_ARCHIVE", "").strip()
    if path:
        path = Path(path)
        captures = _ticker_archive(path, path.stat().st_mtime_ns)
        for stamp in sorted(captures, reverse=True):
            if stamp < as_of_date.isoformat():
                exact = [row for row in captures[stamp] if _symbol(row.get("ticker")) == symbol]
                if exact:
                    return exact, stamp
    return [], None


def load_pit_snapshot(api_key, symbol, as_of_date, cik, needed=FIELDS, *, audit=False):
    """Fetch latest eligible observations for the SEC-verified listing."""
    symbol = _symbol(symbol)
    snapshot = PITSnapshot({}, {}, {}, {}, {})
    last = as_of_date - timedelta(days=1)
    if _cik(cik) is None:
        snapshot.status["TICKERS"] = "Mapping: no SEC-verified listing CIK"
        return snapshot

    def read(label, table, **kwargs):
        try:
            return _read(api_key, table, symbol, **kwargs)
        except SharadarUnavailable as exc:
            snapshot.status[label] = str(exc)
            return []

    label = "TICKERS"
    try:
        rows, snapshot.ticker_capture = _archived_tickers(symbol, as_of_date)
    except (OSError, ValueError) as exc:
        snapshot.status[label] = f"Invalid TICKERS archive ({type(exc).__name__})"
        return snapshot
    if not rows:
        rows = read(label, "tickers")
    exact = [row for row in rows if _symbol(row.get("ticker")) == symbol]
    row = exact[0] if len(exact) == 1 else {}
    first_price = _day(row.get("firstpricedate"))
    first_added = _day(row.get("firstadded"))
    if not (
        _cik(cik) is not None
        and _ticker_cik(row) == _cik(cik)
        and row.get("table") in {"stocks", "SEP"}
        and "common stock" in str(row.get("category", "")).casefold()
        and _cik(row.get("permaticker"))
        and first_price
        and first_price < as_of_date
        and first_added
        and first_added < as_of_date
    ):
        snapshot.status.setdefault(
            label, "No unique common-stock ticker/permaticker matching SEC CIK at cutoff"
        )
        return snapshot

    snapshot.ticker = row
    snapshot.status[label] = "OK"

    def latest(label, table, day_of, dimension=None):
        start = (
            max(first_price, last - timedelta(days=10))
            if table in {"daily", "stocks"}
            else date(1997, 1, 1)
        )
        rows = read(label, table, start=start, end=last, dimension=dimension)
        if any(
            _symbol(r.get("ticker")) != symbol
            or not day_of(r)
            or dimension
            and r.get("dimension") != dimension
            for r in rows
        ):
            snapshot.status[label] = "Ticker, date or dimension mismatch"
            return {}
        eligible = [r for r in rows if start <= day_of(r) <= last]
        if dimension:
            eligible = [
                r
                for r in eligible
                if (period := _day(r.get("reportperiod"))) and period <= day_of(r)
            ]
        if not eligible:
            snapshot.status.setdefault(
                label, "PIT: no eligible dated row" if rows else "Empty: no observations returned"
            )
            return {}
        best_day = max(map(day_of, eligible))
        newest = [r for r in eligible if day_of(r) == best_day]
        if any(r != newest[0] for r in newest[1:]):
            snapshot.status[label] = "Conflicting observations on latest eligible date"
            return {}
        snapshot.status[label] = "OK"
        return newest[0]

    if needed & DAILY_FIELDS:
        snapshot.daily = latest("DAILY", "daily", lambda r: _day(r.get("date")))
    if needed & (INCOME_FIELDS | {"EVToEBITDA", "EVToRevenue", "DividendYield"}):
        snapshot.art = latest("SF1 ART", "fundamentals", _datekey, "ART")
    if "ShortTermBorrowings" in needed:
        snapshot.arq = latest("SF1 ARQ", "fundamentals", _datekey, "ARQ")
    if audit:
        snapshot.stocks = latest("STOCKS", "stocks", lambda r: _day(r.get("date")))
    return snapshot


def _source(snapshot, table, row, columns):
    stamp = row.get("datekey") or row.get("date") or row.get("lastupdated")
    ticker = snapshot.ticker
    return (
        f"Sharadar {BASE}{table}?ticker={ticker['ticker']} "
        f"({columns}; {stamp}; permaticker {ticker['permaticker']}"
        + (
            f"; archived TICKERS captured {snapshot.ticker_capture}"
            if table == "tickers" and snapshot.ticker_capture
            else ""
        )
        + ")"
    )


def _set(result, field, value, source, calculation):
    result.values[field] = value
    result.sources[field] = source
    result.calculations[field] = calculation


def fill_sector(result, snapshot, cutoff):
    row = snapshot.ticker
    updated = _day(row.get("lastupdated"))
    capture = _day(snapshot.ticker_capture)
    sector = SECTORS.get(" ".join(str(row.get("sector") or "").casefold().split()))
    if sector and updated and updated < cutoff and (capture is None or updated <= capture):
        _set(
            result,
            "Sector",
            sector,
            _source(snapshot, "tickers", row, "sector"),
            "Normalize Sharadar TICKERS sector",
        )
        return ""
    if not row:
        return snapshot.status["TICKERS"]
    if not updated or updated >= cutoff or capture and updated > capture:
        return f"PIT: no eligible TICKERS vintage (lastupdated {updated})"
    return "Empty: no supported sector label"


# SF1 uses reporting currency. DAILY.ev and marketcap use USD millions.
# A candidate is retained for comparison even when its definition prevents use.
CANDIDATES = {
    "RevenueTTM": ("SF1 ART", "revenue", 1, ""),
    "NetIncomeTTM": ("SF1 ART", "netinc", 1, ""),
    "GrossProfitTTM": ("SF1 ART", "gp", 1, "cost-of-revenue scope must be confirmed"),
    "EBITDA": (
        "SF1 ART",
        "ebitda",
        1,
        "vendor EBIT and depreciation scope may differ from SEC operating income plus pure D&A",
    ),
    "TotalAssets": ("SF1 ARQ", "assets", 1, ""),
    "StockholdersEquity": ("SF1 ARQ", "equity", 1, ""),
    "TotalDebt": (
        "SF1 ARQ",
        "debt",
        1,
        "vendor debt can include lease obligations outside SEC borrowings scope",
    ),
    "CashAndCashEquivalents": (
        "SF1 ARQ",
        "cashneq",
        1,
        "unrestricted-cash scope must be confirmed",
    ),
    "ShortTermBorrowings": (
        "SF1 ARQ",
        "debtc",
        1,
        "includes current portion of long-term debt; zero may be a default",
    ),
    "DividendYield": (
        "SF1 ART",
        "divyield",
        1,
        "filing-date adjusted close/ex-dividend window differs from strategy session yield; zero may be a default",
    ),
    "PERatio": (
        "DAILY",
        "pe",
        1,
        "market cap / common net income differs from listed close / diluted TTM EPS",
    ),
    "TrailingPE": (
        "DAILY",
        "pe",
        1,
        "market cap / common net income differs from listed close / diluted TTM EPS",
    ),
    "EVToEBITDA": (
        "DAILY",
        "evebitda",
        1,
        "vendor EV and EBITDA operands must be verified independently",
    ),
    "EnterpriseValue": (
        "DAILY",
        "ev",
        1_000_000,
        "vendor shares, debt and cash may differ from SEC-based inputs",
    ),
    "MarketCapitalization": (
        "DAILY",
        "marketcap",
        1_000_000,
        "vendor filing-based shares × adjusted close differs from FMP market-cap basis",
    ),
    "PreviousClose": ("STOCKS", "closeunadj", 1, ""),
}


def observations(snapshot, cutoff, filing, currency):
    rows = {
        "SF1 ART": snapshot.art,
        "SF1 ARQ": snapshot.arq,
        "DAILY": snapshot.daily,
        "STOCKS": snapshot.stocks or {},
    }

    def dated(label, column, scale, difference):
        row = rows[label]
        sf1 = label.startswith("SF1")
        observed = _datekey(row) if sf1 else _day(row.get("date"))
        period = _day(row.get("reportperiod")) if sf1 else None
        updated = _day(row.get("lastupdated"))
        amount = _number(row.get(column))
        status = snapshot.status.get(label, snapshot.status["TICKERS"])
        if not row:
            reason = status
        elif amount is None:
            reason = f"Empty: no value for {column}"
        elif not updated or updated >= cutoff:
            reason = f"PIT: original vendor observation vintage unverified (lastupdated {updated})"
        elif sf1 and (
            not filing
            or not filing.accepted
            or observed != filing.filed
            or period != filing.period
            or filing.available >= cutoff
            or filing.form not in {"10-K", "10-Q"}
        ):
            reason = (
                "PIT: SF1 datekey/reportperiod does not match a verified eligible SEC acceptance"
            )
        elif currency != "USD" or snapshot.ticker.get("currency") != "USD":
            reason = "Definition: USD reporting/trading basis not established"
        elif difference:
            reason = f"Definition: {difference}"
        else:
            reason = ""
        return (amount * scale if amount is not None else None), Evidence(
            source=_source(snapshot, "fundamentals" if sf1 else label.lower(), row, column)
            if row
            else "Sharadar",
            source_field=label + "." + column,
            filing_date=observed.isoformat() if sf1 and observed else None,
            period_end=period.isoformat() if period else None,
            observation_date=observed.isoformat() if observed else None,
            available_at=max(filing.available, updated).isoformat()
            if sf1 and filing and updated and observed == filing.filed
            else updated.isoformat()
            if updated and not sf1
            else None,
            transformation="USD millions × 1,000,000" if scale != 1 else "",
            validation_status=classify(reason) if reason else "eligible",
            missing_reason=reason,
        )

    entries = {field: dated(*spec) for field, spec in CANDIDATES.items()}
    ev, ev_meta = entries["EnterpriseValue"]
    revenue, rev_meta = entries["RevenueTTM"]
    valid_operands = ev is not None and revenue is not None and revenue > 0
    failed = next(
        (
            meta
            for meta in (ev_meta, rev_meta)
            if meta.validation_status not in {"eligible", "definition_mismatch"}
        ),
        None,
    )
    reason = (
        failed.missing_reason
        if failed
        else (
            "Definition: Sharadar EV numerator has not been reconciled to the SEC/FMP EV"
            if valid_operands
            else "Empty: missing EV or positive consolidated TTM revenue"
        )
    )
    entries["EVToRevenue"] = (
        ev / revenue if valid_operands else None,
        Evidence(
            source=f"{ev_meta.source} | {rev_meta.source}",
            source_field="DAILY.ev / SF1 ART.revenue",
            filing_date=rev_meta.filing_date,
            period_end=rev_meta.period_end,
            observation_date=ev_meta.observation_date,
            available_at=max(ev_meta.available_at, rev_meta.available_at)
            if ev_meta.available_at and rev_meta.available_at
            else None,
            transformation="DAILY.ev × 1,000,000 / positive SF1 ART.revenue",
            validation_status=classify(reason),
            missing_reason=reason,
        ),
    )
    return entries


def overview(api_key, symbol, cutoff, existing, *, listing=None, filing=None, audit=False):
    """Admit verified sector metadata and retain incompatible numeric fields as evidence."""
    todo = {field for field in FIELDS if is_missing(existing.get(field))}
    result = MarketOverview()
    if not todo and not audit:
        return result
    listing = existing if listing is None else listing
    needed = FIELDS if audit else todo
    if (
        _symbol(listing.get("Symbol")) == _symbol(symbol)
        and listing.get("Exchange")
        and listing.get("CIK")
    ):
        snapshot = load_pit_snapshot(api_key, symbol, cutoff, listing["CIK"], needed, audit=audit)
    else:
        snapshot = PITSnapshot({}, {}, {}, {}, {"TICKERS": "Mapping: no SEC-verified listing"})
    result.diagnostics = {
        f"Sharadar {table} backfill": status for table, status in snapshot.status.items()
    }

    if "Sector" in needed:
        reason = fill_sector(result, snapshot, cutoff)
        capture = snapshot.ticker_capture or snapshot.ticker.get("lastupdated")
        result.evidence["Sector"] = (
            result.values.get("Sector"),
            Evidence(
                result.sources.get("Sector", "Sharadar"),
                "TICKERS.sector",
                observation_date=capture,
                available_at=capture,
                transformation="Normalize Sharadar TICKERS sector",
                validation_status=classify(reason) if reason else "validated",
                missing_reason=reason,
            ),
        )
        if "Sector" in todo and reason:
            result.missing["Sector"] = reason
        if "Sector" not in todo:
            result.values.pop("Sector", None)

    entries = observations(snapshot, cutoff, filing, existing.get("Currency"))
    if audit:
        result.audit_inputs.update({"ART": snapshot.art, "ARQ": snapshot.arq})
    result.evidence.update(
        {name: record for name, record in entries.items() if audit or name in todo}
    )
    for name in (todo - {"Sector", "CommercialPaper"}) & entries.keys():
        _, metadata = entries[name]
        if metadata.missing_reason:
            result.missing[name] = metadata.missing_reason
    if "CommercialPaper" in todo:
        result.missing["CommercialPaper"] = COMMERCIAL_PAPER_REASON
    return result


def merge(existing, missing, sources, calculations, diagnostics, result, *, replace_reasons=False):
    """Merge only missing values; preserve existing applicability decisions."""
    diagnostics.update(result.diagnostics)
    for name, value in result.values.items():
        if is_missing(existing.get(name)) and classify(missing.get(name, "")) != "not_applicable":
            existing[name] = value
            sources[name] = result.sources[name]
            calculations.pop(name, None)
            if name in result.calculations:
                calculations[name] = result.calculations[name]
            missing.pop(name, None)
    for name, reason in result.missing.items():
        if (
            not is_missing(existing.get(name))
            or classify(missing.get(name, "")) == "not_applicable"
        ):
            continue
        if replace_reasons or name not in missing:
            missing[name] = reason
        else:
            missing[name] += " | " + reason
