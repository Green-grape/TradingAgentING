"""Date-filtered market and analyst inputs for the SEC company overview."""

from collections import Counter, OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass, field as dataclass_field
from datetime import datetime, timedelta
from math import isfinite, prod
from statistics import mean
from threading import Lock
from time import monotonic, sleep
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from tradingagents.dataflows.net import get_scrubbed

_PRICES = "historical-price-eod/non-split-adjusted"
_RETURNS = "historical-price-eod/dividend-adjusted"
_INDEX = "historical-price-eod/full"
_CAP = "historical-market-capitalization"
_PIT = "tipranks-pit-symbol"
_GRADES = "grades-historical"
_TARGET_NEWS = "price-target-news"
_DIVIDENDS = "dividends"
_SPLITS = "splits"
_ENDPOINTS = {_PRICES, _RETURNS, _INDEX, _CAP, _PIT, _TARGET_NEWS, _GRADES, _DIVIDENDS, _SPLITS}
_BASE_URL = "https://financialmodelingprep.com/stable/"
_RATINGS = ("StrongBuy", "Buy", "Hold", "Sell", "StrongSell")
RATING_FIELDS = tuple("AnalystRating" + grade for grade in _RATINGS)
_PACE = Lock()
_next_request = 0.0
_NEW_YORK = ZoneInfo("America/New_York")


@dataclass
class MarketOverview:
    values: dict = dataclass_field(default_factory=dict)
    sources: dict = dataclass_field(default_factory=dict)
    diagnostics: dict = dataclass_field(default_factory=dict)
    calculations: dict = dataclass_field(default_factory=dict)
    missing: dict = dataclass_field(default_factory=dict)
    dividend_events: list | None = None
    evidence: dict = dataclass_field(default_factory=dict)
    audit_inputs: dict = dataclass_field(default_factory=dict)


def _number(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if isfinite(value) else None


def _positive(value):
    value = _number(value)
    return value if value is not None and value > 0 else None


def _day(value):
    try:
        stamp = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return stamp.astimezone(_NEW_YORK).date() if stamp.tzinfo else stamp.date()


def _dated(rows, cutoff):
    return {
        stamp: row
        for row in rows or ()
        if (stamp := _day(row.get("date"))) is not None and stamp < cutoff
    }


class MarketClient:
    def __init__(self, api_key):
        self.api_key = api_key
        self._cache = OrderedDict()
        self._inflight = {}
        self._lock = Lock()

    def fetch(self, endpoint, symbol, **params):
        if endpoint not in _ENDPOINTS:
            raise ValueError("This endpoint has no historical overview contract")
        if not self.api_key:
            return None, "missing FMP_API_KEY"
        key = (endpoint, symbol, tuple(sorted(params.items())))
        denial_key = (endpoint,)
        with self._lock:
            for candidate in (key, denial_key):
                cached = self._cache.get(candidate)
                if cached and cached[0] > monotonic():
                    self._cache.move_to_end(candidate)
                    return cached[1]
            pending = self._inflight.get(key)
            if pending is None:
                self._inflight[key] = future = Future()
        if pending is not None:
            return pending.result()

        try:
            result = self._fetch(endpoint, symbol, **params)
            _, status = result
            denied = endpoint == _PIT and status in {"HTTP 401", "HTTP 402", "HTTP 403"}
            if denied or status in {"OK", "empty"}:
                with self._lock:
                    cache_key = denial_key if denied else key
                    self._cache[cache_key] = (monotonic() + 300, result)
                    self._cache.move_to_end(cache_key)
                    if len(self._cache) > 128:
                        self._cache.popitem(last=False)
            future.set_result(result)
            return result
        except BaseException as exc:
            future.set_exception(exc)
            raise
        finally:
            with self._lock:
                self._inflight.pop(key)

    def _fetch(self, endpoint, symbol, **params):
        global _next_request
        for attempt in range(2):
            with _PACE:
                sleep(max(0, _next_request - monotonic()))
                _next_request = monotonic() + 0.32
            try:
                response = get_scrubbed(
                    _BASE_URL + endpoint,
                    params={"symbol": symbol, **params, "apikey": self.api_key},
                    secret=self.api_key,
                    timeout=12,
                    passthrough=tuple(range(300, 600)),
                )
                if response.status_code in {429, 500, 502, 503, 504} and not attempt:
                    try:
                        pause = float(response.headers.get("Retry-After", "1"))
                    except ValueError:
                        pause = 1
                    if not 0 <= pause <= 3:
                        return None, f"HTTP {response.status_code}"
                    sleep(pause)
                    continue
                if response.status_code != 200:
                    return None, f"HTTP {response.status_code}"
                rows = response.json()
                if isinstance(rows, list) and all(isinstance(row, dict) for row in rows):
                    return rows, "OK" if rows else "empty"
                return None, "unexpected FMP response"
            except (ValueError, requests.RequestException) as exc:
                if attempt:
                    return None, type(exc).__name__
        return None, "FMP temporarily unavailable"


def _beta(stock, market, cutoff):
    # Use identical last benchmark sessions and 60 complete monthly returns.
    last_month = pd.Period(cutoff - timedelta(days=1), freq="M")
    if last_month.end_time.date() >= cutoff:
        last_month -= 1
    months = pd.period_range(end=last_month, periods=61, freq="M")
    sessions = {pd.Period(day, freq="M"): day for day in sorted(market)}
    pairs = [
        (
            _positive(stock.get(sessions.get(month), {}).get("adjClose")),
            _positive(market.get(sessions.get(month), {}).get("close")),
        )
        for month in months
    ]
    if any(None in pair for pair in pairs):
        return None
    changes = pd.DataFrame(pairs, columns=["stock", "market"]).pct_change().iloc[1:]
    variance = changes["market"].var()
    return changes["stock"].cov(changes["market"]) / variance if variance > 0 else None


def _analyst_panel(rows, cutoff, currency, last_split):
    latest = {}
    for row in rows or ():
        observed = _day(row.get("date"))
        recommendation = _day(row.get("lastRecommendationDate", row.get("date")))
        analyst = row.get("expertUID")
        if (
            observed
            and recommendation
            and max(observed, recommendation) < cutoff
            and isinstance(analyst, str)
            and analyst
            and (analyst not in latest or (recommendation, observed) > latest[analyst][:2])
        ):
            latest[analyst] = (recommendation, observed, row)
    ratings = Counter()
    targets = []
    for recommendation, _, row in latest.values():
        label = str(row.get("lastRecommendation", "")).replace(" ", "").casefold()
        if label in {r.lower() for r in _RATINGS}:
            ratings[label] += 1
        if (
            row.get("priceTargetCurrency") == currency
            and currency
            and (last_split is None or recommendation > last_split)
            and (target := _positive(row.get("priceTarget")))
        ):
            targets.append(target)
    return ratings, targets


def _target_updates(read, cutoff):
    """Published news events. The endpoint supplies raw targets without a currency."""
    page_size = 100
    earliest = cutoff - timedelta(days=365)
    updates = {}
    for page in range(3):
        rows = read(_TARGET_NEWS, page=page, limit=page_size)
        if not rows:
            break
        dates = []
        for row in rows:
            when = _day(row.get("publishedDate"))
            if when is None:
                continue
            dates.append(when)
            if not earliest <= when < cutoff:
                continue
            url, analyst = row.get("newsURL"), row.get("analystName")
            target = _positive(row.get("priceTarget"))
            if isinstance(url, str) and url and target:
                published = row["publishedDate"]
                analyst = analyst if isinstance(analyst, str) else None
                updates[(published, url, analyst, target)] = {
                    "PublishedAt": published,
                    "Analyst": analyst,
                    "Firm": row.get("analystCompany"),
                    "ReportedPriceTarget": target,
                    "SourceURL": url,
                }
        if len(updates) >= 5 or len(rows) < page_size or (dates and min(dates) < earliest):
            break
    return sorted(updates.values(), key=lambda row: row["PublishedAt"], reverse=True)[:5]


_DIVIDEND_FREQUENCY = {
    "Monthly": (12, 45),
    "Quarterly": (4, 110),
    "Semi-Annual": (2, 210),
    "Annual": (1, 390),
}


def cash_dividend_window(rows, symbol, cutoff, start, end, splits, *, by_declaration):
    """Validate one full regular cash dividend cycle on a stable share basis."""
    if rows is None or splits is None or any(start <= day <= end for day in splits):
        return None
    events = {}
    for row in rows:
        ex = _day(row.get("date"))
        declared = _day(row.get("declarationDate"))
        if ex is None or (declared is None and start <= ex <= end):
            return None
        if declared is None or declared >= cutoff:
            continue
        day = declared if by_declaration else ex
        if day > end:
            continue
        if day < start - timedelta(days=390):
            continue
        value = _positive(row.get("dividend"))
        frequency = row.get("frequency")
        freq = frequency if isinstance(frequency, str) else None
        valid = (
            str(row.get("symbol", "")).upper().replace(".", "-") == symbol
            and row.get("currency", "USD") == "USD"
            and value is not None
            and declared <= ex < cutoff
            and ex not in splits
        )
        event = (declared, value, freq, valid)
        if ex in events and events[ex] != event:
            if day >= start or (events[ex][0] if by_declaration else ex) >= start:
                return None
            continue
        events[ex] = event
    ordered = sorted(
        (
            (declared if by_declaration else ex, ex, declared, value, freq, valid)
            for ex, (declared, value, freq, valid) in events.items()
        ),
    )
    current = [event for event in ordered if event[0] >= start]
    frequencies = {event[4] for event in current}
    if not current or len(frequencies) != 1 or not all(event[5] for event in current):
        return None
    frequency = next(iter(frequencies))
    if frequency not in _DIVIDEND_FREQUENCY:
        return None
    count, max_gap = _DIVIDEND_FREQUENCY[frequency]
    history = [
        event[0] for event in ordered if event[0] < start and event[4] == frequency and event[5]
    ]
    if not history or len(current) != count:
        return None
    days = [max(history), *(event[0] for event in current), end]
    if by_declaration:
        max_gap += 25  # Board meeting and ex-date cadences can differ.
    if any((b - a).days > max_gap for a, b in zip(days, days[1:], strict=False)):
        return None
    if any(start <= day <= max(event[1] for event in current) for day in splits):
        return None
    evidence = ", ".join(
        f"decl {declared}/ex {ex}={value:g} USD" for _, ex, declared, value, _, _ in current
    )
    return sum(event[3] for event in current), evidence


def market_overview(client, symbol, cutoff, sec, *, price_day=None):
    """Use the last completed day strictly before the shared SEC cutoff."""
    symbol = symbol.strip().upper().replace(".", "-")
    last_day = cutoff - timedelta(days=1)
    result = MarketOverview()

    def read(endpoint, ticker=symbol, **params):
        rows, status = client.fetch(endpoint, ticker, **params)
        if endpoint not in result.diagnostics or status not in {"OK", "empty"}:
            result.diagnostics[endpoint] = status
        if rows is not None:
            return [
                row
                for row in rows
                if row.get("symbol", ticker) == ticker
                or (
                    isinstance(row.get("symbol"), str)
                    and row["symbol"].upper().replace(".", "-") == ticker
                )
            ]
        return None

    def add(field, value, source, calculation=None):
        if value is not None:
            result.values[field] = value
            result.sources[field] = source
            if calculation:
                result.calculations[field] = calculation

    def divide(field, n, d, source, calculation):
        if n is not None and (d := _positive(d)) is not None:
            add(field, n / d, source, calculation)

    def source(endpoint, detail):
        return f"FMP {_BASE_URL}{endpoint} ({detail})"

    def sec_input(field):
        return sec.sources.get(field, f"SEC {field}")

    def window(days):
        return {"from": (cutoff - timedelta(days=days)).isoformat(), "to": last_day.isoformat()}

    require_price_day = price_day is not None
    price_day = min(last_day, price_day) if require_price_day else last_day
    price_cutoff = price_day + timedelta(days=1)

    def price_window(days):
        return {**window(days), "to": price_day.isoformat()}

    prices = _dated(read(_PRICES, **price_window(390)), price_cutoff)
    caps = _dated(read(_CAP, **price_window(14)), price_cutoff)
    split_rows = read(_SPLITS)
    splits = _dated(split_rows, cutoff)
    ratios = {
        d: (_positive(r.get("numerator")), _positive(r.get("denominator")))
        for d, r in splits.items()
    }
    split_basis_known = split_rows is not None and (
        all(_day(row.get("date")) for row in split_rows)
        and all(None not in pair for pair in ratios.values())
    )

    def split_factor(when):
        return prod(n / d for day, (n, d) in ratios.items() if day > when)

    def financial_per_share(metric, amount, session):
        if amount is None or not split_basis_known:
            return None
        basis = sec.per_share_basis.get(metric)
        if basis is None:
            # Older SEC records without underlying periods require the
            # conservative lookback used before per-share basis was tracked.
            return amount if not any(d >= cutoff - timedelta(days=730) for d in splits) else None
        first_period, last_filing = basis
        if any(first_period <= d <= last_filing for d in splits):
            return None
        return amount / prod(
            n / d for day, (n, d) in ratios.items() if last_filing < day <= session
        )

    def company_equity_value(session, close, source_ref):
        if sec.single_common_class is None:
            # No explicit class verification or filed share count is available.
            return None, ""
        if (
            not sec.common_share_counts
            or not sec.share_count_date
            or not 0 <= (session - sec.share_count_date).days <= 180
        ):
            return None, ""
        inputs = []
        for ticker, shares in sec.common_share_counts.items():
            ticker = ticker.upper().replace(".", "-")
            if ticker == symbol:
                raw_price, history = close, split_rows
            else:
                row = _dated(read(_PRICES, ticker, **price_window(7)), price_cutoff).get(session, {})
                raw_price = _positive(row.get("adjClose"))
                history = read(_SPLITS, ticker)
            if (
                raw_price is None
                or history is None
                or any(_day(row.get("date")) is None for row in history)
            ):
                return None, ""
            recent_splits = [
                (_positive(row.get("numerator")), _positive(row.get("denominator")))
                for row in history
                if sec.share_count_date < _day(row.get("date")) <= session
            ]
            if any(None in pair for pair in recent_splits):
                return None, ""
            adjustment = prod(n / d for n, d in recent_splits)
            inputs.append((ticker, shares * adjustment * raw_price))
        return sum(value for _, value in inputs), (
            sec_input("SharesOutstanding")
            + " | "
            + source_ref
            + " | "
            + source(
                _SPLITS, f"share counts as of {sec.share_count_date} adjusted through {session}"
            )
            + " | "
            + ", ".join(ticker for ticker, _ in inputs)
        )

    close = None
    session = max(prices, default=None)
    if session and (session == price_day if require_price_day else (cutoff - session).days <= 7):
        close = _positive(prices[session].get("adjClose"))
        cap = _positive(caps.get(session, {}).get("marketCap"))
        cap_source = source(_CAP, session)
        add("MarketCapitalization", cap, cap_source)
        price_source = source(_PRICES, session)
        if close is not None:
            add("PreviousClose", close, price_source)
            add("PriceDate", session.isoformat(), price_source)
        if split_basis_known:
            split_source = price_source + " | " + source(_SPLITS, f"before {cutoff}")
            recent = sorted(prices, reverse=True)
            for length in (50, 200):
                sample = [_positive(prices[day].get("adjClose")) for day in recent[:length]]
                if len(sample) == length and all(sample):
                    add(
                        f"{length}DayMovingAverage",
                        mean(
                            price / split_factor(day)
                            for day, price in zip(recent[:length], sample, strict=True)
                        ),
                        split_source,
                        f"Mean closing price over {length} trading sessions, adjusted for splits before cutoff",
                    )
            days = [day for day in recent if day >= cutoff - timedelta(weeks=52)]
            if len(days) >= 245:
                for field, column, aggregate, calculation in (
                    ("52WeekHigh", "adjHigh", max, "Maximum intraday high"),
                    ("52WeekLow", "adjLow", min, "Minimum intraday low"),
                ):
                    sample = [_positive(prices[day].get(column)) for day in days]
                    if all(sample):
                        add(
                            field,
                            aggregate(
                                price / split_factor(day)
                                for day, price in zip(days, sample, strict=True)
                            ),
                            split_source,
                            calculation + " in 52 weeks, adjusted for splits before cutoff",
                        )
        listed_eps, eps_source = sec.class_eps
        single_class = sec.single_common_class is True or (
            sec.single_common_class is None and not sec.share_class
        )
        if single_class:
            listed_eps, eps_source = sec.values.get("DilutedEPSTTM"), sec_input("DilutedEPSTTM")
        currency = sec.values.get("Currency")
        usd_basis = currency == "USD" or sec.single_common_class is None and currency is None
        if usd_basis and close is not None and split_basis_known:
            eps = financial_per_share("diluted", listed_eps, session)
            if _positive(eps) is not None:
                dated_count = sum((_day(row.get("date")) or cutoff) < cutoff for row in split_rows)
                result.audit_inputs["TrailingPE"] = {
                    "session": session,
                    "diluted_eps": eps,
                    "splits": ratios if len(splits) == dated_count else None,
                }
            for field in ("PERatio", "TrailingPE"):
                divide(
                    field,
                    close,
                    eps,
                    price_source + " | " + source(_SPLITS, session) + " | " + eps_source,
                    "PreviousClose / positive DilutedEPSTTM in the same listed-share split units",
                )
            if single_class:
                declared = financial_per_share(
                    "dividend", sec.values.get("DividendPerShare"), session
                )
                divide(
                    "DividendYield",
                    declared,
                    close,
                    sec_input("DividendPerShare")
                    + " | "
                    + price_source
                    + " | "
                    + source(_SPLITS, session),
                    "SEC TTM dividends declared per share / PreviousClose on a common split basis",
                )

        if usd_basis:
            if single_class and sec.single_common_class is None:
                company_cap, company_source = cap, cap_source
                cap_formula = "MarketCapitalization"
            else:
                company_cap, company_source = company_equity_value(session, close, price_source)
                cap_formula = "Sum of session close × latest available split-aligned SEC shares by common class"
            divide(
                "PriceToSalesRatioTTM",
                company_cap,
                sec.values.get("RevenueTTM"),
                company_source + " | " + sec_input("RevenueTTM"),
                f"({cap_formula}) / positive RevenueTTM",
            )
            book = sec.values.get("StockholdersEquity")
            balance = getattr(sec, "balance_check", {})
            if (
                balance.get("components_reconciled") is False
                or balance.get("reported_totals_reconciled") is False
            ):
                book = None
            book_source = sec_input("StockholdersEquity")
            book_formula = "StockholdersEquity"
            preferred, preferred_source = sec.preferred_equity
            if book is not None and preferred is not None and preferred > 0:
                book -= preferred
                book_source += " | " + preferred_source
                book_formula += " less filed PreferredStockValue"
            divide(
                "PriceToBookRatio",
                company_cap,
                book,
                company_source + " | " + book_source,
                f"({cap_formula}) / positive ({book_formula})",
            )
            net_debt, net_debt_source = sec.net_debt
            financial = sec.sic is not None and (
                "6000" <= sec.sic <= "6299" or "6300" <= sec.sic <= "6399"
            )
            if (
                company_cap is not None
                and net_debt is not None
                and company_cap + net_debt > 0
                and not financial
            ):
                ev_source = company_source + " | " + net_debt_source
                add(
                    "EnterpriseValue",
                    company_cap + net_debt,
                    ev_source,
                    f"({cap_formula}) + NetDebt",
                )
                for field, denominator in (("EVToRevenue", "RevenueTTM"), ("EVToEBITDA", "EBITDA")):
                    divide(
                        field,
                        company_cap + net_debt,
                        sec.values.get(denominator),
                        ev_source + " | " + sec_input(denominator),
                        f"EnterpriseValue / positive {denominator}",
                    )
    price_fields = ("PreviousClose", "PriceDate", "MarketCapitalization")
    for field in price_fields:
        result.missing[field] = "No recent eligible FMP closing price or market cap on that session"
    for field in ("52WeekHigh", "52WeekLow", "50DayMovingAverage", "200DayMovingAverage"):
        result.missing[field] = "Insufficient eligible price history or unverified split history"

    def missing_input(field):
        value = sec.values.get(field)
        if value is None:
            return sec.missing.get(field, f"Calculation inputs: {field} unavailable")
        return f"Not applicable: nonpositive {field}"

    for field in ("PERatio", "TrailingPE"):
        result.missing[field] = (
            "PIT basis: listed share class and class-specific EPS could not be matched"
            if not (
                sec.single_common_class or sec.single_common_class is None and not sec.share_class
            )
            and sec.class_eps[0] is None
            else missing_input("DilutedEPSTTM")
            if not _positive(sec.values.get("DilutedEPSTTM"))
            else "PIT basis: recent close, reporting currency or EPS split basis unverified"
        )
    for field, denominator in (
        ("PriceToSalesRatioTTM", "RevenueTTM"),
        ("PriceToBookRatio", "StockholdersEquity"),
    ):
        result.missing[field] = (
            missing_input(denominator)
            if not _positive(sec.values.get(denominator))
            else "PIT basis: complete company share class counts, same-session closes or reporting currency unverified"
        )
    if any(
        getattr(sec, "balance_check", {}).get(key) is False
        for key in ("components_reconciled", "reported_totals_reconciled")
    ):
        result.missing["PriceToBookRatio"] = (
            "Balance sheet detail or reported total reconciliation failed"
        )
    ev_missing = (
        "Not applicable: deposits or investment balances are part of financial operations"
        if sec.sic and "6000" <= sec.sic <= "6399"
        else missing_input("NetDebt")
        if sec.net_debt[0] is None
        else "PIT basis: compatible company-wide share class valuation unavailable"
    )
    for field, denominator in (
        ("EnterpriseValue", None),
        ("EVToRevenue", "RevenueTTM"),
        ("EVToEBITDA", "EBITDA"),
    ):
        result.missing[field] = (
            missing_input(denominator)
            if denominator and not _positive(sec.values.get(denominator))
            else ev_missing
        )
    result.missing["DividendYield"] = (
        "No eligible close, class-compatible declared dividend, or verified split basis"
    )
    stock = _dated(read(_RETURNS, **price_window(5 * 366 + 65)), price_cutoff)
    market = _dated(read(_INDEX, "^GSPC", **price_window(5 * 366 + 65)), price_cutoff)
    add(
        "Beta",
        _beta(stock, market, price_cutoff),
        source(_RETURNS, f"{symbol} before {cutoff}")
        + " | "
        + source(_INDEX, f"^GSPC before {cutoff}"),
        "Covariance of 60 complete monthly stock and S&P 500 returns / variance of the benchmark returns",
    )
    result.missing["Beta"] = "60 matched complete monthly returns or benchmark variance unavailable"

    dividend_rows = read(_DIVIDENDS, limit=100)
    result.dividend_events = dividend_rows
    dividends = _dated(dividend_rows, cutoff)
    if sec.values.get("Currency") == "USD" and sec.single_common_class is not None:
        # The exact symbol is validated against the SEC listed security by the
        # hybrid vendor. Never use an issuer aggregate for a different class.
        action_days = (
            splits
            if split_basis_known
            and len(splits) == sum((_day(row.get("date")) or cutoff) < cutoff for row in split_rows)
            else None
        )
        dividend_reason = "Dated cash dividends: incomplete regular cycle, unverified amount or corporate-action basis"
        if "DividendPerShare" not in sec.values:
            result.missing["DividendPerShare"] = dividend_reason
            if sec.fiscal_ttm and (
                cash := cash_dividend_window(
                    dividend_rows, symbol, cutoff, *sec.fiscal_ttm, action_days, by_declaration=True
                )
            ):
                amount, evidence = cash
                start, end = sec.fiscal_ttm
                add(
                    "DividendPerShare",
                    amount,
                    source(_DIVIDENDS, f"{symbol}; {start} to {end}; {evidence}")
                    + " | "
                    + sec_input("RevenueTTM")
                    + " | "
                    + sec_input("Exchange")
                    + " | "
                    + source(_SPLITS, f"before {cutoff}"),
                    "Sum of regular raw cash dividends per listed share declared in SEC trailing fiscal periods",
                )
        if "DividendYield" not in result.values and close is not None and sec.fiscal_ttm:
            result.missing["DividendYield"] = dividend_reason
            start = (pd.Timestamp(session) - pd.DateOffset(years=1)).date() + timedelta(days=1)
            if cash := cash_dividend_window(
                dividend_rows, symbol, cutoff, start, session, action_days, by_declaration=False
            ):
                amount, evidence = cash
                add(
                    "DividendYield",
                    amount / close,
                    source(_DIVIDENDS, f"{symbol}; {start} to {session}; {evidence}")
                    + " | "
                    + sec_input("Exchange")
                    + " | "
                    + price_source
                    + " | "
                    + source(_SPLITS, session),
                    "Sum of regular raw cash dividends per listed share by ex-date over one year / PreviousClose",
                )
    declared = {
        d: r
        for d, r in dividends.items()
        if (announced := _day(r.get("declarationDate"))) is not None and announced < cutoff
    }
    if declared:
        ex_day = max(declared)
        add("ExDividendDate", ex_day.isoformat(), source(_DIVIDENDS, f"declared before {cutoff}"))
        payments = [
            d for row in declared.values() if (d := _day(row.get("paymentDate"))) and d < cutoff
        ]
        if payments:
            add(
                "DividendDate",
                max(payments).isoformat(),
                source(_DIVIDENDS, f"paid before {cutoff}"),
            )
    for field in ("DividendDate", "ExDividendDate"):
        result.missing[field] = "No eligible dividend date with a declaration before cutoff"

    rows = read(_PIT, date=last_day.isoformat(), limit=5000, nonadjusted="true")
    ratings, targets = _analyst_panel(
        rows, cutoff, sec.values.get("Currency"), max(splits, default=None)
    )
    pit_source = source(_PIT, f"panel as of {last_day}")
    if targets and split_basis_known and len(rows) < 5000:
        add(
            "AnalystTargetPrice",
            mean(targets),
            pit_source + " | " + source(_SPLITS, f"before {cutoff}"),
            f"Mean of {len(targets)} latest analyst targets in the reporting currency and cutoff share units",
        )
    else:
        result.missing["AnalystTargetPrice"] = (
            f"TipRanks PIT {result.diagnostics[_PIT]}"
            if result.diagnostics[_PIT] != "OK"
            else "No complete panel of eligible targets with verified currency and split basis"
        )
    updates = _target_updates(read, cutoff)
    if updates:
        add(
            "AnalystPriceTargetUpdates",
            updates,
            source(
                _TARGET_NEWS,
                f"published before {cutoff}; raw targets without currency or a common split basis",
            ),
        )
    result.missing["AnalystPriceTargetUpdates"] = (
        "No eligible published target news in the requested window and accessible history"
    )

    historical = _dated(read(_GRADES, limit=1000), cutoff)
    # The dated monthly series does not expose its publication vintage. A row
    # labelled the first of a month is only eligible after that month ends.
    observed = max(
        (d for d in historical if (d.year, d.month) < (cutoff.year, cutoff.month)), default=None
    )
    if observed and (cutoff - observed).days <= 62:
        counts = [_number(historical[observed].get("analystRatings" + grade)) for grade in _RATINGS]
        if all(count is not None and count >= 0 and count.is_integer() for count in counts):
            for field, count in zip(RATING_FIELDS, counts, strict=True):
                add(
                    field,
                    int(count),
                    source(_GRADES, f"{observed:%Y-%m} completed month"),
                )
    if ratings and len(rows) < 5000 and "AnalystRatingBuy" not in result.values:
        for grade in ("Buy", "Hold", "Sell"):
            add(
                "AnalystRating" + grade,
                ratings[grade.lower()],
                pit_source,
                "Count of latest eligible ratings, one per analyst",
            )
    for field in RATING_FIELDS:
        result.missing[field] = (
            "No recent completed-month grade counts or corresponding dated TipRanks rating"
        )
    return result
