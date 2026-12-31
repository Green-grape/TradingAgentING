"""Sharadar fallback for verified SEC listings and dated overview inputs."""

from datetime import date, timedelta
from functools import lru_cache
from math import prod
from urllib.parse import urlencode

import requests

from tradingagents.dataflows.fmp.overview import (
    MarketOverview,
    _number,
    _positive,
    cash_dividend_window,
)
from tradingagents.dataflows.net import get_scrubbed

BASE = "https://api.sharadar.com/v1.0/data/"
DIVIDENDS = {"DividendPerShare", "DividendYield", "DividendDate", "ExDividendDate"}
VALUATIONS = {
    "PERatio",
    "TrailingPE",
    "PriceToSalesRatioTTM",
    "PriceToBookRatio",
    "EnterpriseValue",
    "EVToRevenue",
    "EVToEBITDA",
}
# The SEC operands establish the meaning and scope. SF1 must independently
# corroborate each operand and the result on the same Form 10 observation.
FINANCIAL = {
    "EBITDA": (
        "ebitda",
        "OperatingIncomeTTM",
        "opinc",
        "DepreciationAndAmortizationTTM",
        "depamor",
        1,
    ),
    "OperatingIncomeTTM": (
        "opinc",
        "EBITDA",
        "ebitda",
        "DepreciationAndAmortizationTTM",
        "depamor",
        -1,
    ),
    "DepreciationAndAmortizationTTM": (
        "depamor",
        "EBITDA",
        "ebitda",
        "OperatingIncomeTTM",
        "opinc",
        -1,
    ),
    "TotalDebt": ("debt", "NetDebt", "netdebt", "CashAndCashEquivalents", "cashneq", 1),
    "CashAndCashEquivalents": ("cashneq", "TotalDebt", "debt", "NetDebt", "netdebt", -1),
    "NetDebt": ("netdebt", "TotalDebt", "debt", "CashAndCashEquivalents", "cashneq", -1),
}
FIELDS = DIVIDENDS | VALUATIONS | FINANCIAL.keys()


class SharadarUnavailable(Exception):
    """A failed or incomplete endpoint response."""


@lru_cache(maxsize=128)
def _request(api_key, table, ticker, start, end, fields, dimension):
    params = {
        "api_key": api_key,
        "ticker": ticker,
        "from": start,
        "to": end,
        "fields": fields,
        "format": "json",
        "limit": 2000,
    }
    if dimension:
        params["dimension"] = dimension
    try:
        response = get_scrubbed(
            BASE + table,
            params=params,
            secret=api_key,
            timeout=8,
            passthrough=tuple(range(300, 600)),
        )
        if response.status_code != 200:
            raise SharadarUnavailable(f"HTTP {response.status_code}")
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise SharadarUnavailable(type(exc).__name__) from None
    rows = payload.get("data") if isinstance(payload, dict) else None
    if (
        not isinstance(rows, list)
        or len(rows) >= params["limit"]
        or payload.get("count") != len(rows)
    ):
        raise SharadarUnavailable("Invalid or incomplete response")
    return rows


def _date(value):
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def _ticker(value):
    return value.strip().upper().replace("-", ".")


def _source(table, ticker, start, end, detail):
    query = urlencode({"ticker": ticker, "from": start, "to": end})
    return f"Sharadar {BASE}{table}?{query} ({detail})"


def _split_basis(start, end, actions):
    # Unknown class/currency changes can invalidate both price and share units.
    changes = {
        "adrratiosplit",
        "spinoff",
        "spinoffdividend",
        "tickerchangefrom",
        "tickerchangeto",
        "listed",
        "delisted",
        "acquisitionby",
        "mergerfrom",
        "mergerto",
    }
    if actions is None or any(
        start <= day <= end
        and (event in changes or event == "split" and (day == start or not _positive(value)))
        for (day, event), value in actions.items()
    ):
        return None
    return prod(
        _positive(value)
        for (day, event), value in actions.items()
        if event == "split" and start < day <= end
    )


def _cash_cycle(actions, prices, start, session):
    if _split_basis(start, session, actions) != 1:
        return None
    days = sorted(day for day, event in actions if event == "dividend")
    current = [day for day in days if start <= day <= session]
    preceding = max((day for day in days if day < start), default=None)
    cadence = {4: (42, 145), 2: (140, 210), 1: (300, 390)}.get(len(current))
    if cadence is None or preceding is None:
        return None
    shortest, longest = cadence
    if (session - current[-1]).days > longest or any(
        not shortest <= (b - a).days <= longest
        for a, b in zip([preceding, *current[:-1]], current, strict=True)
    ):
        return None
    if len(current) == 4:
        quarters = [day.year * 4 + (day.month - 1) // 3 for day in [preceding, *current]]
        if quarters != list(range(quarters[0], quarters[0] + 5)):
            return None
    amounts = []
    for day in current:
        amount = _positive(actions[day, "dividend"])
        price = prices.get(day, {})
        raw = _positive(price.get("closeunadj"))
        # Dividend amounts and adjusted closes are normalized by the vendor.
        # Prove there is no normalization at each event used in the sum.
        if amount is None or raw is None or raw != _positive(price.get("close")):
            return None
        amounts.append(amount)
    # The action feed has one cash-dividend type. Keep irregular distributions
    # and cuts outside this regular-cycle estimate.
    previous = _positive(actions[preceding, "dividend"])
    if not previous or any(
        not 1 <= b / a <= 1.25 for a, b in zip([previous, *amounts[:-1]], amounts, strict=True)
    ):
        return None
    return list(zip(current, amounts, strict=True))


def overview(
    api_key, symbol, cutoff, sec, existing, sources, *, dividend_events=None, require_vintage=False, price_day=None
):
    """Return additions and reasons for eligible fields still missing."""
    result = MarketOverview()
    todo = {field for field in FIELDS if existing.get(field) is None}
    if not todo:
        return result

    ticker = _ticker(symbol)
    last = cutoff - timedelta(days=1)
    price_end = min(last, price_day) if price_day else last
    sec_values = sec.values
    result.missing = dict.fromkeys(
        todo, "Sharadar: no independently verified SEC input on the same definition and period"
    )

    def read(table, start, end, fields, *, target=ticker, dimension=None, key=()):
        status_key = f"Sharadar {table}"
        try:
            rows = _request(api_key, table, target, start, end, fields, dimension)
            if any(not isinstance(row, dict) or row.get("ticker") != target for row in rows):
                raise SharadarUnavailable("Ticker or response shape mismatch")
            if any(_date(row.get("date")) is None for row in rows):
                raise SharadarUnavailable("Invalid date")
            eligible = {}
            for row in rows:
                day = _date(row["date"])
                if not start <= day <= end < cutoff:
                    continue
                row_id = (day, *(row.get(field) for field in key)) if key else day
                if row_id in eligible and eligible[row_id] != row:
                    raise SharadarUnavailable("Conflicting same-date rows")
                eligible[row_id] = row
            if result.diagnostics.get(status_key) in (None, "OK", "empty"):
                result.diagnostics[status_key] = "OK" if eligible else "empty"
            return eligible
        except SharadarUnavailable as exc:
            result.diagnostics[status_key] = str(exc)
            return None

    def add(field, amount, refs, calculation=None):
        if field in todo and amount is not None:
            result.values[field] = amount
            result.sources[field] = refs
            if calculation:
                result.calculations[field] = calculation

    filing = sec.latest_filing
    eligible_financial = {}
    if (
        filing
        and filing.available < cutoff
        and filing.form in {"10-K", "10-Q"}
        and sec.single_common_class is True
        and sec_values.get("Currency") == "USD"
        and sec_values.get("LatestQuarter") == filing.period.isoformat()
        and not any(
            sec.balance_check.get(flag) is False
            for flag in ("components_reconciled", "reported_totals_reconciled")
        )
    ):
        for field in todo & FINANCIAL.keys():
            _, left, _, right, _, _ = FINANCIAL[field]
            if all(
                _number(sec_values.get(name)) is not None and sec.sources.get(name)
                for name in (left, right)
            ):
                eligible_financial[field] = FINANCIAL[field]
    if eligible_financial:
        cols = "ticker,date,dimension,reportperiod,revenue,assets,equity,ebitda,opinc,depamor,debt,cashneq"
        rows = read("fundamentals", filing.filed, filing.filed, cols, dimension="ART")
        row = dict((rows or {}).get(filing.filed, {}))
        if (
            row.get("dimension") == "ART"
            and _date(row.get("reportperiod")) == filing.period
            and all(
                _number(row.get(key)) is not None
                and _number(row[key]) == _number(sec_values.get(name))
                for key, name in (
                    ("assets", "TotalAssets"),
                    ("equity", "StockholdersEquity"),
                    ("revenue", "RevenueTTM"),
                )
            )
        ):
            debt, cash = (_number(row.get(key)) for key in ("debt", "cashneq"))
            row["netdebt"] = debt - cash if debt is not None and cash is not None else None
            for field, (column, left, lcol, right, rcol, sign) in eligible_financial.items():
                a, b = (_number(sec_values[name]) for name in (left, right))
                expected = a + sign * b
                # SF1 can encode unavailable observations as zero. The
                # independently verified SEC operands may still include zero.
                if _number(row.get(column)) == expected != 0 and (
                    _number(row.get(lcol)) == a and _number(row.get(rcol)) == b
                ):
                    add(
                        field,
                        expected,
                        " | ".join(
                            (
                                sec.sources[left],
                                sec.sources[right],
                                _source(
                                    "fundamentals",
                                    ticker,
                                    filing.filed,
                                    filing.filed,
                                    f"ART {column}; period {filing.period}",
                                ),
                            )
                        ),
                        f"{left} {'+' if sign == 1 else '−'} {right} from SEC; exact Sharadar agreement",
                    )

    if "DividendPerShare" in todo:
        result.missing["DividendPerShare"] = (
            "Sharadar actions provide ex-dates; SEC fiscal declaration dates are required"
        )
    if "DividendDate" in todo:
        result.missing["DividendDate"] = (
            "Sharadar actions provide ex-dates; verified dividend payment date unavailable"
        )
    if require_vintage:
        # The historical actions endpoint has occurrence dates but no published
        # or corrected-at vintage. The SEC operand checks above can still
        # independently reconstruct the exact results without those actions.
        for field in todo & (DIVIDENDS | VALUATIONS) - {"DividendDate"}:
            result.missing[field] = "PIT: Sharadar corporate-action publication vintage unavailable"
        return result

    usd = sec_values.get("Currency") == "USD"
    if not usd or sec.single_common_class is None:
        for field in todo & ({"DividendYield", "ExDividendDate"} | VALUATIONS):
            result.missing[field] = (
                "Sharadar: SEC did not verify the share class and USD reporting basis"
            )
        return result

    fiscal_cash = "DividendPerShare" in todo and sec.fiscal_ttm and dividend_events
    if not fiscal_cash and not todo & ({"DividendYield", "ExDividendDate"} | VALUATIONS):
        return result

    dates = [basis[0] for basis in sec.per_share_basis.values() if basis]
    action_start = min(cutoff - timedelta(days=765), sec.share_count_date or cutoff, *dates)
    price_start = (
        cutoff - timedelta(days=380) if "DividendYield" in todo else cutoff - timedelta(days=7)
    )
    if fiscal_cash:
        price_start = min(price_start, sec.fiscal_ttm[0])

    def read_actions(target):
        rows = read(
            "actions",
            action_start,
            last,
            "ticker,date,action,value,contraticker",
            target=target,
            key=("action", "contraticker"),
        )
        if rows is None:
            return None
        actions = {}
        for (day, event, _), row in rows.items():
            if (day, event) in actions:
                return None
            actions[day, event] = row.get("value")
        return actions

    def read_prices(target, start):
        return read("stocks", start, price_end, "ticker,date,close,closeunadj", target=target)

    actions = read_actions(ticker)
    action_ref = _source("actions", ticker, action_start, last, "completed corporate actions")
    listing = sec.sources.get("Exchange", "")
    if "ExDividendDate" in todo:
        last_ex = max(
            (
                day
                for (day, event), v in (actions or {}).items()
                if event == "dividend" and _positive(v)
            ),
            default=None,
        )
        if last_ex:
            add("ExDividendDate", last_ex.isoformat(), action_ref + f" ex {last_ex} | " + listing)
        result.missing["ExDividendDate"] = (
            "Sharadar: no completed cash ex-dividend event verified before cutoff"
        )

    if not fiscal_cash and not todo & ({"DividendYield"} | VALUATIONS):
        return result
    prices = read_prices(ticker, price_start) or {}
    if fiscal_cash and actions is not None:
        start, end = sec.fiscal_ttm
        bridged = {}
        joined = []
        for row in dividend_events:
            ex, announced = _date(row.get("date")), _date(row.get("declarationDate"))
            quote = prices.get(ex, {})
            raw = _positive(quote.get("closeunadj"))
            cash = _positive(actions.get((ex, "dividend")))
            if (
                announced
                and start <= announced <= end
                and ex
                and announced <= ex < cutoff
                and raw
                and raw == _positive(quote.get("close"))
                and cash
                and row.get("dividend") is None
            ):
                row = {**row, "dividend": cash}
                bridged[ex] = cash
            joined.append(row)
        split_days = {day for day, event in actions if event in {"split", "adrratiosplit"}}
        if (
            bridged
            and _split_basis(start, max(bridged), actions) == 1
            and (
                window := cash_dividend_window(
                    joined,
                    ticker.replace(".", "-"),
                    cutoff,
                    start,
                    end,
                    split_days,
                    by_declaration=True,
                )
            )
        ):
            amount, evidence = window
            add(
                "DividendPerShare",
                amount,
                f"{listing} | {action_ref} | "
                + _source(
                    "stocks", ticker, price_start, last, "confirmed unadjusted dividend units"
                )
                + f" | FMP https://financialmodelingprep.com/stable/dividends ({evidence})",
                "Sum of regular cash dividends declared within the SEC fiscal TTM; "
                "fill missing FMP amounts from matching Sharadar cash ex-dates",
            )
    session = max(prices, default=None)
    close = _positive(prices.get(session, {}).get("closeunadj"))
    if session and ((price_day and session != price_end) or (cutoff - session).days > 7):
        close = None
    if existing.get("PreviousClose") is not None and (
        existing.get("PriceDate") != (session.isoformat() if session else None)
        or _number(existing["PreviousClose"]) != close
    ):
        close = None
    result.missing.update(
        dict.fromkeys(
            todo & ({"DividendYield"} | VALUATIONS),
            "Sharadar: no eligible same-session close and SEC-compatible calculation inputs",
        )
    )
    if close is None or actions is None:
        return result
    quote_ref = _source("stocks", ticker, price_start, price_end, f"unadjusted close {session}")
    quote_ref += " | " + action_ref

    def per_share(field, amount):
        basis = sec.per_share_basis.get(field)
        if (
            basis
            and amount is not None
            and basis[0] <= basis[1] <= session
            and _split_basis(basis[0], basis[1], actions) == 1
            and (factor := _split_basis(basis[1], session, actions))
        ):
            return amount / factor
        return None

    if "DividendYield" in todo:
        if sec.single_common_class is True and (
            declared := per_share("dividend", _positive(sec_values.get("DividendPerShare")))
        ):
            add(
                "DividendYield",
                declared / close,
                quote_ref + " | " + sec.sources["DividendPerShare"],
                "SEC TTM dividends declared per share / split-aligned session close",
            )
        else:
            try:
                start = session.replace(year=session.year - 1) + timedelta(days=1)
            except ValueError:
                start = session.replace(year=session.year - 1, day=28) + timedelta(days=1)
            if cycle := _cash_cycle(actions, prices, start, session):
                evidence = ", ".join(f"{day}={value:g} USD" for day, value in cycle)
                add(
                    "DividendYield",
                    sum(v for _, v in cycle) / close,
                    f"{quote_ref} | {listing} | ex-dates {evidence}",
                    "Regular cash dividends by ex-date over one year / same-basis unadjusted close",
                )
            result.missing["DividendYield"] = (
                "Sharadar: complete regular cash cycle or compatible declared-dividend basis unavailable"
            )

    if not todo & VALUATIONS:
        return result
    eps, eps_ref = sec.class_eps
    if sec.single_common_class is True:
        eps, eps_ref = sec_values.get("DilutedEPSTTM"), sec.sources.get("DilutedEPSTTM")
    if (aligned := per_share("diluted", _positive(eps))) and eps_ref:
        for field in ("PERatio", "TrailingPE"):
            add(
                field,
                close / aligned,
                f"{quote_ref} | {eps_ref}",
                "Unadjusted close / positive SEC diluted TTM EPS on the same listed-share basis",
            )

    # Preserve the SEC company-level accounting basis. A vendor issuer-level
    # market cap alone cannot verify the value of all listed classes.
    cap = None
    cap_refs = [sec.sources.get("SharesOutstanding", "")]
    if (
        sec.common_share_counts
        and sec.share_count_date
        and cap_refs[0]
        and (0 <= (session - sec.share_count_date).days <= 180)
    ):
        cap = 0
        for share_symbol, count in sec.common_share_counts.items():
            target = _ticker(share_symbol)
            if target == ticker:
                same_close, same_actions = close, actions
                ref = quote_ref
            else:
                start = cutoff - timedelta(days=7)
                peer_prices = read_prices(target, start)
                same_close = _positive((peer_prices or {}).get(session, {}).get("closeunadj"))
                same_actions = read_actions(target)
                ref = _source("stocks", target, start, last, f"unadjusted close {session}") + " | "
                ref += _source("actions", target, action_start, last, "completed corporate actions")
            factor = _split_basis(sec.share_count_date, session, same_actions)
            if same_close is None or factor is None or not _positive(count):
                cap = None
                break
            cap += count * factor * same_close
            cap_refs.append(ref)

    merged_values = {**sec_values, **result.values}
    merged_sources = {**sec.sources, **result.sources}
    if cap:
        cap_ref = " | ".join(cap_refs)
        if revenue := _positive(merged_values.get("RevenueTTM")):
            add(
                "PriceToSalesRatioTTM",
                cap / revenue,
                cap_ref + " | " + merged_sources["RevenueTTM"],
                "Split-aligned SEC class shares × same-session closes / SEC TTM revenue",
            )
        book = _number(merged_values.get("StockholdersEquity"))
        preferred, preferred_ref = sec.preferred_equity
        if book and not any(
            sec.balance_check.get(flag) is False
            for flag in ("components_reconciled", "reported_totals_reconciled")
        ):
            adjusted = book - max(preferred or 0, 0)
            if adjusted > 0:
                refs = [cap_ref, merged_sources["StockholdersEquity"]]
                if preferred and preferred > 0:
                    refs.append(preferred_ref)
                add(
                    "PriceToBookRatio",
                    cap / adjusted,
                    " | ".join(refs),
                    "Split-aligned company equity value / SEC common book equity",
                )
        net, net_ref = sec.net_debt
        if net is None and "NetDebt" in result.values:
            net, net_ref = result.values["NetDebt"], result.sources["NetDebt"]
        if net is not None and cap + net > 0 and sec.sic and not "6000" <= sec.sic <= "6399":
            add(
                "EnterpriseValue",
                cap + net,
                cap_ref + " | " + net_ref,
                "Split-aligned company equity value + SEC net debt",
            )

    ev = _positive(existing.get("EnterpriseValue") or result.values.get("EnterpriseValue"))
    ev_ref = sources.get("EnterpriseValue") or result.sources.get("EnterpriseValue")
    if ev and ev_ref:
        for field, base in (("EVToRevenue", "RevenueTTM"), ("EVToEBITDA", "EBITDA")):
            if denominator := _positive(merged_values.get(base)):
                add(
                    field,
                    ev / denominator,
                    ev_ref + " | " + merged_sources[base],
                    f"EnterpriseValue / positive SEC-compatible {base}",
                )
    return result
