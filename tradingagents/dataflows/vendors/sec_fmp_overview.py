"""Alpha Vantage-compatible overview using SEC filings and dated FMP data."""

import json
import os
from datetime import date, timedelta
from functools import lru_cache

from tradingagents.dataflows.fmp.overview import MarketClient, MarketOverview, market_overview
from tradingagents.dataflows.vendors import sharadar_backfill, sharadar_overview
from tradingagents.dataflows.vendors.overview_validation import not_applicable
from tradingagents.dataflows.vendors.sec_overview import (
    FIELDS,
    MARKET_FIELDS,
    load_overview,
    overview_cutoff,
)

_SEC_FIELDS = {
    "NetIncomeTTM",
    "OperatingIncomeTTM",
    "DepreciationAndAmortizationTTM",
    "WeightedAverageSharesTTM",
    "TotalAssets",
    "StockholdersEquity",
    "TotalDebt",
    "LongTermDebt",
    "ShortTermBorrowings",
    "CommercialPaper",
    "CashAndCashEquivalents",
    "NetDebt",
}
_FMP_FIELDS = (MARKET_FIELDS - {"SharesFloat", "ForwardPE", "PEGRatio"}) | {
    "DividendPerShare",
    "PreviousClose",
    "PriceDate",
    "EnterpriseValue",
    "AnalystPriceTargetUpdates",
}
_NO_DATED_SOURCE = {
    **dict.fromkeys(
        ("Sector",),
        "No verified PIT crosswalk from the SEC filing classification to Alpha Vantage sector",
    ),
    "SharesFloat": "FMP shares-float provides a current snapshot without historical vintages",
    **dict.fromkeys(
        ("PercentInsiders", "PercentInstitutions"),
        "No compatible dated ownership percentage verified",
    ),
    **dict.fromkeys(
        ("AnalystEarningsEstimates", "ForwardEPS", "ForwardPE"),
        "FMP analyst-estimates dates identify fiscal periods and do not establish when forecasts were available",
    ),
    "PEGRatio": "Alpha Vantage EPS growth horizon and basis are unverified; trailing PEG is audit-only",
}


@lru_cache(maxsize=4)
def _market_client(api_key: str) -> MarketClient:
    return MarketClient(api_key)


def get_fundamentals(
    ticker: str, as_of_date: str | None = None, *, price_date: str | None = None,
) -> str:
    """Return the overview public through the requested New York date."""
    as_of = overview_cutoff(as_of_date)
    cutoff = as_of + timedelta(days=1)
    price_day = min(date.fromisoformat(price_date), as_of) if price_date else None
    sec = load_overview(ticker, cutoff)
    fmp_key = os.getenv("FMP_API_KEY", "").strip()
    sharadar_key = os.getenv("SHARADAR_API_KEY", "").strip()
    payload, _, _ = build_overview(
        sec, cutoff, _market_client(fmp_key) if fmp_key else None, sharadar_key, price_day=price_day
    )
    return json.dumps({**payload, "AsOf": as_of.isoformat()}, ensure_ascii=False, allow_nan=False)


def build_overview(sec, cutoff, market_client=None, sharadar_key="", *, audit=False, price_day=None):
    """Assemble the public payload and keep provider evidence internal."""
    market = MarketOverview()
    additions = MarketOverview()
    if not sec.values.get("Symbol") or not sec.values.get("Exchange"):
        market.diagnostics["FMP"] = "SEC filing did not verify the requested listing"
    elif market_client is None:
        market.diagnostics["FMP"] = "missing FMP_API_KEY"
    else:
        market = market_overview(
            market_client, sec.values["Symbol"], cutoff, sec, price_day=price_day,
        )
    inapplicable = not_applicable(sec)
    market_values = {
        name: value
        for name, value in market.values.items()
        if name in _FMP_FIELDS
        and name not in inapplicable
        and sharadar_backfill.is_missing(sec.values.get(name))
        and not sharadar_backfill.is_missing(value)
    }
    values = {
        **{
            name: value
            for name, value in sec.values.items()
            if not sharadar_backfill.is_missing(value)
        },
        **market_values,
    }
    sources = {**sec.sources, **{name: market.sources[name] for name in market_values}}
    calculations = {
        **sec.calculations,
        **{
            name: market.calculations[name] for name in market_values if name in market.calculations
        },
    }
    missing = {}
    for name in sorted(
        (set(FIELDS) | _SEC_FIELDS | _FMP_FIELDS | _NO_DATED_SOURCE.keys()) - values.keys()
    ):
        if name in _NO_DATED_SOURCE:
            missing[name] = _NO_DATED_SOURCE[name]
        elif name in _FMP_FIELDS:
            missing[name] = market.missing.get(
                name,
                sec.missing.get(
                    name, market.diagnostics.get("FMP", "No eligible dated market data")
                ),
            )
        else:
            missing[name] = sec.missing.get(
                name, "Required SEC filing data or comparable calculation inputs were unavailable"
            )
    missing.update({name: reason for name, reason in inapplicable.items() if name not in values})
    if sharadar_key and sec.values.get("Symbol") and sec.values.get("Exchange"):
        identity = sharadar_backfill.load_pit_snapshot(
            sharadar_key, sec.values["Symbol"], cutoff, sec.values.get("CIK"), needed=set()
        )
        if identity.ticker:
            fallback = sharadar_overview.overview(
                sharadar_key,
                sec.values["Symbol"],
                cutoff,
                sec,
                values,
                sources,
                dividend_events=market.dividend_events,
                require_vintage=True,
                price_day=price_day,
            )
            sharadar_backfill.merge(
                values, missing, sources, calculations, market.diagnostics, fallback
            )
        else:
            market.diagnostics["Sharadar listing"] = identity.status["TICKERS"]
        additions = sharadar_backfill.overview(
            sharadar_key,
            sec.values["Symbol"],
            cutoff,
            values,
            listing=sec.values,
            filing=sec.latest_filing,
            audit=audit,
        )
        sharadar_backfill.merge(
            values,
            missing,
            sources,
            calculations,
            market.diagnostics,
            additions,
            replace_reasons=True,
        )
    elif not sharadar_key:
        market.diagnostics["Sharadar"] = "missing SHARADAR_API_KEY"
    return (
        {
            "AsOf": cutoff.isoformat(),
            **values,
            "Sources": sources,
            "Calculations": calculations,
            "MissingFields": missing,
            "MarketDataStatus": market.diagnostics,
        },
        market,
        additions,
    )
