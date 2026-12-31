"""Point-in-time company overview from EdgarTools' SEC filings and CompanyFacts."""

from __future__ import annotations

import contextlib
import json
import re
from calendar import month_name
from collections import defaultdict
from dataclasses import dataclass, field as dataclass_field
from datetime import date, datetime, timedelta
from functools import lru_cache
from math import isfinite
from typing import NamedTuple
from zoneinfo import ZoneInfo

from tradingagents.dataflows.errors import NoMarketDataError, VendorUnavailableError
from tradingagents.dataflows.vendors.sec_edgar import _TICKERS_URL, _user_agent
from tradingagents.dataflows.vendors.sec_filing_exceptions import (
    correct_weighted_share_scale,
    issuer_history,
    issuer_transition,
)

NEW_YORK = ZoneInfo("America/New_York")
FORMS = ("10-K", "10-Q", "10-K/A", "10-Q/A")
FIELDS = tuple(
    sorted(
        [
            "Symbol",
            "AssetType",
            "Name",
            "Description",
            "CIK",
            "Exchange",
            "Currency",
            "Country",
            "Sector",
            "Industry",
            "Address",
            "OfficialSite",
            "FiscalYearEnd",
            "LatestQuarter",
            "MarketCapitalization",
            "EBITDA",
            "PERatio",
            "PEGRatio",
            "BookValue",
            "DividendPerShare",
            "DividendYield",
            "EPS",
            "RevenuePerShareTTM",
            "ProfitMargin",
            "OperatingMarginTTM",
            "ReturnOnAssetsTTM",
            "ReturnOnEquityTTM",
            "RevenueTTM",
            "GrossProfitTTM",
            "DilutedEPSTTM",
            "QuarterlyEarningsGrowthYOY",
            "QuarterlyRevenueGrowthYOY",
            "AnalystTargetPrice",
            "AnalystRatingStrongBuy",
            "AnalystRatingBuy",
            "AnalystRatingHold",
            "AnalystRatingSell",
            "AnalystRatingStrongSell",
            "TrailingPE",
            "ForwardPE",
            "PriceToSalesRatioTTM",
            "PriceToBookRatio",
            "EVToRevenue",
            "EVToEBITDA",
            "Beta",
            "52WeekHigh",
            "52WeekLow",
            "50DayMovingAverage",
            "200DayMovingAverage",
            "SharesOutstanding",
            "SharesFloat",
            "PercentInsiders",
            "PercentInstitutions",
            "DividendDate",
            "ExDividendDate",
        ]
    )
)
MARKET_FIELDS = frozenset(
    [
        "MarketCapitalization",
        "PERatio",
        "PEGRatio",
        "DividendYield",
        "AnalystTargetPrice",
        "AnalystRatingStrongBuy",
        "AnalystRatingBuy",
        "AnalystRatingHold",
        "AnalystRatingSell",
        "AnalystRatingStrongSell",
        "TrailingPE",
        "ForwardPE",
        "PriceToSalesRatioTTM",
        "PriceToBookRatio",
        "EVToRevenue",
        "EVToEBITDA",
        "Beta",
        "52WeekHigh",
        "52WeekLow",
        "50DayMovingAverage",
        "200DayMovingAverage",
        "SharesFloat",
        "ExDividendDate",
        "DividendDate",
    ]
)
CONCEPTS = {
    "revenue": (
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
        "RegulatedAndUnregulatedOperatingRevenue",
        "RevenuesNetOfInterestExpense",
    ),
    "gross": ("GrossProfit",),
    "cost": ("CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"),
    "cash": ("CashAndCashEquivalentsAtCarryingValue", "Cash"),
    "cash_restricted": ("CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",),
    "restricted": ("RestrictedCashAndCashEquivalents",),
    "balance_total": ("LiabilitiesAndStockholdersEquity",),
    "noncontrolling": ("MinorityInterest",),
    "preferred_equity": ("PreferredStockValue",),
    "temporary_equity": (
        "TemporaryEquityCarryingAmount",
        "RedeemableNoncontrollingInterestEquityCarryingAmount",
        "RedeemableNoncontrollingInterestEquityCommonCarryingAmount",
        "RedeemableNoncontrollingInterestEquityOtherFairValue",
    ),
    "total_debt": ("DebtAndCapitalLeaseObligations",),
    "all_current_debt": ("DebtCurrent",),
    "debt": ("LongTermDebtAndFinanceLeaseObligations", "LongTermDebt"),
    "ge_noncurrent_debt": ("LongTermDebtAndCapitalLeaseObligations",),
    "debt_current": ("LongTermDebtAndFinanceLeaseObligationsCurrent", "LongTermDebtCurrent"),
    "debt_noncurrent": (
        "LongTermDebtAndFinanceLeaseObligationsNoncurrent",
        "LongTermDebtNoncurrent",
    ),
    "short_debt": ("ShortTermBorrowings", "ShortTermDebtCurrent"),
    "commercial_paper": ("CommercialPaper",),
    "operating": ("OperatingIncomeLoss",),
    "net": ("NetIncomeLoss", "ProfitLoss"),
    "da": (
        "DepreciationDepletionAndAmortization",
        "DepreciationAndAmortization",
        "DepreciationDepletionAndAmortizationPropertyPlantAndEquipment",
        "DepreciationAmortizationAndAccretionNet",
    ),
    "eps": ("EarningsPerShareBasic",),
    "diluted": ("EarningsPerShareDiluted",),
    "dividend": ("CommonStockDividendsPerShareDeclared",),
    "weighted": ("WeightedAverageNumberOfSharesOutstandingBasic",),
    "weighted_diluted": ("WeightedAverageNumberOfDilutedSharesOutstanding",),
    "assets": ("Assets",),
    "liabilities": ("Liabilities",),
    "equity": ("StockholdersEquity",),
    "total_equity": ("StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",),
}
CONCEPT_TAGS = frozenset("us-gaap:" + tag for tags in CONCEPTS.values() for tag in tags)
SHARE_METRICS = {"weighted", "weighted_diluted"}
PER_SHARE = frozenset({"eps", "diluted", "dividend"})
US_STATES = frozenset(
    [
        "AL",
        "AK",
        "AZ",
        "AR",
        "CA",
        "CO",
        "CT",
        "DE",
        "DC",
        "FL",
        "GA",
        "HI",
        "ID",
        "IL",
        "IN",
        "IA",
        "KS",
        "KY",
        "LA",
        "ME",
        "MD",
        "MA",
        "MI",
        "MN",
        "MS",
        "MO",
        "MT",
        "NE",
        "NV",
        "NH",
        "NJ",
        "NM",
        "NY",
        "NC",
        "ND",
        "OH",
        "OK",
        "OR",
        "PA",
        "RI",
        "SC",
        "SD",
        "TN",
        "TX",
        "UT",
        "VT",
        "VA",
        "WA",
        "WV",
        "WI",
        "WY",
    ]
)
COVER_TAGS = frozenset(
    [
        "DocumentPeriodEndDate",
        "EntityRegistrantName",
        "EntityCentralIndexKey",
        "Security12bTitle",
        "TradingSymbol",
        "SecurityExchangeName",
        "EntityAddressAddressLine1",
        "EntityAddressCityOrTown",
        "EntityAddressStateOrProvince",
        "EntityAddressPostalZipCode",
        "EntityCommonStockSharesOutstanding",
    ]
)


def ticker_key(symbol):
    return symbol.strip().strip("\"'“”‘’").upper().replace(".", "-")


def as_date(value):
    if isinstance(value, datetime):
        return value.astimezone(NEW_YORK).date() if value.tzinfo else value.date()
    if isinstance(value, date):
        return value
    if value:
        return as_date(datetime.fromisoformat(value))
    return None


class Filing(NamedTuple):
    accession: str
    period: date
    filed: date
    accepted: datetime | None
    form: str
    url: str

    @property
    def available(self):
        return max(self.filed, as_date(self.accepted) or self.filed)


class Fact(NamedTuple):
    concept: str
    unit: str
    start: date | None
    end: date
    filed: date
    accession: str
    value: int | float
    member: str | None = None
    reported_concept: str | None = None
    scope: str | None = None
    calculation: str | None = None
    decimals: str | int | None = None
    strategy: str | None = None


class CoverFact(NamedTuple):
    tag: str
    value: str | int
    context: str
    member: str | None
    instant: date | None


class DilutedEPSWindow(NamedTuple):
    start: date
    end: date
    member: str | None
    available: date
    inputs: tuple[Fact, ...]


@dataclass
class Overview:
    values: dict
    sources: dict
    net_debt: tuple[float | None, str] = (None, "")
    share_class: str | None = None
    calculations: dict = dataclass_field(default_factory=dict)
    missing: dict = dataclass_field(default_factory=dict)
    single_common_class: bool | None = None
    per_share_basis: dict = dataclass_field(default_factory=dict)
    class_eps: tuple = (None, "")
    sic: str | None = None
    balance_check: dict = dataclass_field(default_factory=dict)
    preferred_equity: tuple = (None, "")
    common_share_counts: dict = dataclass_field(default_factory=dict)
    share_count_date: date | None = None
    fiscal_ttm: tuple[date, date] | None = None
    backfill: dict = dataclass_field(default_factory=dict)
    latest_filing: Filing | None = None
    succession: dict = dataclass_field(default_factory=dict)
    diluted_eps_window: DilutedEPSWindow | None = None


class OverviewRun(NamedTuple):
    cik: int
    filings: list[Filing]
    facts: list[Fact]
    result: Overview


@lru_cache(maxsize=1)
def edgartools_tickers():
    from edgar import set_identity
    from edgar.httprequests import download_json

    set_identity(_user_agent())
    payload = download_json(_TICKERS_URL)
    return {ticker_key(row["ticker"]): int(row["cik_str"]) for row in payload.values()}


def filing_record(cik, accession, period, filed, accepted, form, primary):
    if not period or not primary:
        return None
    if isinstance(accepted, str):
        accepted = datetime.fromisoformat(accepted) if accepted else None
    archive = accession.replace("-", "")
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{archive}/{primary}"
    return Filing(accession, as_date(period), as_date(filed), accepted, form, url)


def filing_choices(filings, cutoff):
    eligible = sorted(
        (
            filing
            for filing in filings
            if filing.form in {"10-K", "10-Q"} and filing.period <= filing.available < cutoff
        ),
        key=lambda filing: (filing.period, filing.available, filing.accession),
        reverse=True,
    )
    latest = next(iter(eligible), None)
    annual = next((filing for filing in eligible if filing.form == "10-K"), None)
    return latest, annual


def normalize_unit(unit):
    return {"USD per share": "USD/shares", "usd": "USD"}.get(unit, unit)


def class_member(dimensions, *, listing=False):
    """Retain only stock class; strip the exchange axis for listed-security metadata."""
    if listing:
        dimensions = {
            axis: member
            for axis, member in dimensions.items()
            if axis != "dei:EntityListingsExchangeAxis"
        }
    if not dimensions:
        return None
    if len(dimensions) == 1:
        axis, member = next(iter(dimensions.items()))
        if axis.split(":")[-1].casefold().replace("_", "") == "statementclassofstockaxis":
            return member.replace("_", ":").split(":")[-1].casefold()
    return ""


def cover_values(facts, ticker, cik, filing):
    by_tag = defaultdict(list)
    for fact in facts:
        by_tag[fact.tag].append(fact)

    def unique(tag, context=None):
        values = {
            fact.value
            for fact in by_tag[tag]
            if (fact.member is None if context is None else fact.context == context)
        }
        return next(iter(values)) if len(values) == 1 else None

    if unique("DocumentPeriodEndDate") != filing.period.isoformat():
        return {}
    cik_value = unique("EntityCentralIndexKey")
    if not str(cik_value).isdigit() or int(cik_value) != int(cik):
        return {}

    result = {"CIK": f"{int(cik):010d}", "LatestQuarter": filing.period.isoformat()}
    if name := unique("EntityRegistrantName"):
        result["Name"] = name
    street, city, state, postal = (
        unique("EntityAddress" + tag)
        for tag in ("AddressLine1", "CityOrTown", "StateOrProvince", "PostalZipCode")
    )
    if street and city and state in US_STATES and re.fullmatch(r"\d{5}(-\d{4})?", str(postal)):
        result["Address"] = ", ".join((street, city, state, "UNITED STATES", postal)).upper()
        result["Country"] = "USA"
    common_stock = r"\b(common (stock|shares)|capital stock|ordinary shares)\b"
    requested = ticker_key(ticker)

    def filed_symbol(fact):
        recorded = ticker_key(str(fact.value))
        match = re.fullmatch(r"(.+)-([A-Z0-9]+)", requested)
        title = unique("Security12bTitle", fact.context) or ""
        named = re.search(r"\bclass\s+([a-z0-9]+)\b", title, re.I)
        if match and named and re.search(common_stock, title, re.I):
            stem = match[1]
            suffix = named[1].upper()
            if recorded == stem + suffix:
                # Some SEC cover symbols concatenate an explicitly named
                # class suffix (e.g. BFB). The requested class must match.
                return stem + "-" + suffix
        return recorded

    listings = [fact for fact in by_tag["TradingSymbol"] if filed_symbol(fact) == requested]
    if len({fact.context for fact in listings}) > 1:
        # The same security may be traded on several exchanges. Filter out
        # notes and only merge contexts naming the same common-stock class.
        listings = [
            fact
            for fact in listings
            if re.search(common_stock, unique("Security12bTitle", fact.context) or "", re.I)
        ]
    if not listings:
        return result
    contexts = {fact.context for fact in listings}
    exchanges = {unique("SecurityExchangeName", context) for context in contexts}
    if len(contexts) != 1:
        identities = {(fact.member, unique("Security12bTitle", fact.context)) for fact in listings}
        if (
            len(identities) != 1
            or any(member == "" for member, _ in identities)
            or None in exchanges
        ):
            return result
    listing = listings[0]
    result["Symbol"] = ticker
    if known_exchanges := sorted(exchange for exchange in exchanges if exchange):
        result["Exchange"] = ", ".join(known_exchanges)
    title = unique("Security12bTitle", listing.context)
    if not title or not re.search(common_stock, title, re.I):
        return result
    result["AssetType"] = "Common Stock"
    named_class = re.search(r"\bclass\s+([a-z0-9]+)\b", title, re.I)
    member = listing.member if listing.member != "commonstockmember" else None
    result["_share_class"] = named_class[1].upper() if named_class else member
    share_facts = [
        fact
        for fact in by_tag["EntityCommonStockSharesOutstanding"]
        if fact.member != ""
        and fact.instant
        and fact.instant <= filing.available
        and isinstance(fact.value, int)
        and fact.value >= 0
    ]
    cover_day = max((fact.instant for fact in share_facts), default=None)
    counts = defaultdict(set)
    for fact in share_facts:
        if fact.instant == cover_day:
            counts[fact.member].add(fact.value)
    common_listings = {
        filed_symbol(fact)
        for fact in by_tag["TradingSymbol"]
        if re.search(common_stock, unique("Security12bTitle", fact.context) or "", re.I)
    }
    # A common-stock axis on the listing can distinguish it from listed notes.
    # A lone undimensioned count, or one matching common member, verifies the
    # common share basis only when the cover lists no other common security.
    valid_counts = {key: next(iter(values)) for key, values in counts.items() if len(values) == 1}
    if cover_day and len(valid_counts) == len(counts) and len(common_listings) == 1:
        positive_members = {key for key, value in valid_counts.items() if key and value > 0}
        result["_single_common_class"] = (
            not positive_members
            and valid_counts.get(None, 0) > 0
            or positive_members == {listing.member}
            and valid_counts.get(None, 0) in {0, valid_counts[listing.member]}
        )
    else:
        result["_single_common_class"] = False
    if cover_day and len(valid_counts) == len(counts):
        if result["_single_common_class"]:
            result["_common_share_counts"] = {
                ticker: next(value for value in valid_counts.values() if value > 0)
            }
        else:
            common_by_member = defaultdict(set)
            for fact in by_tag["TradingSymbol"]:
                if fact.member and re.search(
                    common_stock, unique("Security12bTitle", fact.context) or "", re.I
                ):
                    name = filed_symbol(fact)
                    common_by_member[fact.member].add(
                        str(fact.value) if name == ticker_key(str(fact.value)) else name
                    )
            share_members = {key: value for key, value in valid_counts.items() if key and value > 0}
            if (
                len(share_members) > 1
                and share_members.keys() == common_by_member.keys()
                and all(len(names) == 1 for names in common_by_member.values())
            ):
                symbols = {
                    next(iter(common_by_member[member])): value
                    for member, value in share_members.items()
                }
                if len(symbols) == len(share_members):
                    result["_common_share_counts"] = symbols
                    result["_common_share_members"] = frozenset(share_members)
        if "_common_share_counts" in result:
            result["_share_count_date"] = cover_day
    result["_listing_member"] = listing.member or (
        next(
            (
                key
                for key in counts
                if key
                and named_class
                and re.fullmatch(
                    rf"(?:common)?class{named_class[1].casefold()}(?:commonstock|stock)?member", key
                )
            ),
            None,
        )
    )
    matching = defaultdict(set)
    for fact in by_tag["EntityCommonStockSharesOutstanding"]:
        if (
            fact.member == ""
            or listing.member == ""
            or not fact.instant
            or fact.instant > filing.available
        ):
            continue
        if named_class:
            # Prefer the exact dimensional member. A class can be named on a
            # dimensionless listing, but its share count still needs that class.
            label = named_class[1].casefold()
            eligible = (
                fact.member == listing.member
                if listing.member
                else re.fullmatch(
                    rf"(?:common)?class{label}(?:commonstock|stock)?member", fact.member or ""
                )
            )
        else:
            eligible = fact.member == listing.member or (
                listing.member == "commonstockmember" and fact.member is None
            )
        if result["_single_common_class"] and fact.member is None:
            eligible = True
        if eligible and isinstance(fact.value, int) and fact.value > 0:
            matching[fact.instant].add(fact.value)
    if matching:
        observed = max(matching)
        if len(matching[observed]) == 1:
            result["SharesOutstanding"] = next(iter(matching[observed]))
            result["_share_date"] = observed.isoformat()
    return result


def edgar_cover(filing, cik, xbrl=None):
    if xbrl is None:
        xbrl = filing.xbrl()
    if xbrl is None:
        raise VendorUnavailableError(f"EdgarTools could not read XBRL for {filing.accession_no}")
    pattern = "^dei:(" + "|".join(sorted(COVER_TAGS)) + ")$"
    for item in xbrl.facts.query().by_concept(pattern).execute():
        context = xbrl.contexts[item["context_ref"]]
        if str(context.entity.get("identifier", "")).lstrip("0") != str(cik).lstrip("0"):
            continue
        tag = item["concept"].split(":")[-1]
        value = item["value"]
        if tag == "EntityCommonStockSharesOutstanding":
            value = item.get("numeric_value")
            unit = xbrl.units.get(item.get("unit_ref"), {})
            if (
                unit.get("measure", "").rsplit(":", 1)[-1] != "shares"
                or value is None
                or int(value) != value
            ):
                continue
            value = int(value)
        elif value is None:
            continue
        else:
            value = " ".join(str(value).split())
        yield CoverFact(
            tag,
            value,
            item["context_ref"],
            class_member(
                context.dimensions,
                listing=tag in {"TradingSymbol", "Security12bTitle", "SecurityExchangeName"},
            ),
            as_date(context.period.get("instant")),
        )


def original_facts(xbrl, filing, cik, *, statements=None):
    """Read original numeric facts with the reporting entity, period, unit and class intact."""
    from edgar.xbrl.core import unit_currency_measure

    pattern = "^(?:" + "|".join(sorted(CONCEPT_TAGS)) + ")$"
    share_tags = {tag for metric in PER_SHARE | SHARE_METRICS for tag in CONCEPTS[metric]}
    # Preserve the generic raw fact path for share classes and direct facts.
    # The statement resolver separately matches related-party components and
    # audited totals; callers without an enriched filing can use raw facts.
    from tradingagents.dataflows.vendors.sec_statement_resolver import FilingStatements

    statements = statements or FilingStatements(xbrl, filing, cik)
    for item in xbrl.facts.query().by_concept(pattern).execute():
        context = xbrl.contexts[item["context_ref"]]
        if str(context.entity.get("identifier", "")).lstrip("0") != str(cik):
            continue
        concept = item["concept"]
        member = class_member(context.dimensions)
        if member is not None and (not member or concept.split(":")[-1] not in share_tags):
            continue
        value = item.get("numeric_value")
        if not isinstance(value, (int, float)) or not isfinite(value):
            continue
        end = as_date(context.period.get("endDate") or context.period.get("instant"))
        if end is None or end > filing.period:
            continue
        unit_def = xbrl.units.get(item.get("unit_ref"), {})
        measure = unit_currency_measure(unit_def)
        if measure and unit_def.get("denominator"):
            denominator = unit_def["denominator"]
            if len(denominator) != 1 or denominator[0].rsplit(":", 1)[-1] != "shares":
                continue
            unit = measure.rsplit(":", 1)[-1] + "/shares"
        elif measure:
            unit = measure.rsplit(":", 1)[-1]
        elif unit_def.get("measure", "").rsplit(":", 1)[-1] == "shares":
            unit = "shares"
        else:
            continue
        yield Fact(
            concept,
            unit,
            as_date(context.period.get("startDate")),
            end,
            filing.filed,
            filing.accession,
            int(value) if int(value) == value else value,
            member,
            decimals=item.get("decimals"),
        )

    def resolved(metric, amount):
        calculation = None
        if len(amount.contexts) > 1 or amount.scope == "note-reconciled debt":
            calculation = (
                "Sum of filed mutually exclusive dimension members matching statement subtotal"
                if amount.concept.startswith("us-gaap:")
                else amount.concept
            )
        return Fact(
            "overview:" + metric,
            amount.unit,
            amount.start,
            amount.end,
            filing.filed,
            filing.accession,
            amount.value,
            reported_concept=amount.source,
            scope=amount.scope or metric,
            calculation=calculation,
        )

    for period in statements.periods("BalanceSheet"):
        if period[0] is not None:
            continue
        if cash := statements.cash(period):
            yield resolved("cash", cash)
        for metric, amount in statements.debt(period).items():
            yield resolved(metric, amount)
        # Preserve the existing exact related/nonrelated subtotal contract for
        # non-enriched callers and the existing raw audit tests.
        for row in statements.rows["BalanceSheet"]:
            if row.tag == "LongTermDebtNoncurrent":
                amount = statements.match(row, period)
                if amount and len(amount.contexts) > 1:
                    yield Fact(
                        "us-gaap:LongTermDebtNoncurrent",
                        amount.unit,
                        None,
                        amount.end,
                        filing.filed,
                        filing.accession,
                        amount.value,
                        reported_concept=amount.source,
                    )
    for period in statements.periods("IncomeStatement"):
        if period[0] is not None:
            if revenue := statements.revenue(period):
                yield resolved("revenue", revenue)
            if operating := statements.operating_income(period):
                yield resolved("operating", operating)
            if gross := statements.gross(period):
                yield resolved("gross", gross)
    for period in statements.periods("CashFlowStatement"):
        if period[0] is not None and (da := statements.da(period)):
            yield resolved("da", da)


def backfill_facts(xbrl, statements, filing, cik, missing, *, instant, listing_member=None):
    """Resolve only missing fields from an already parsed accession."""
    from lxml import html

    def resolved(metric, amount):
        return Fact(
            "overview_backfill:" + metric,
            amount.unit,
            amount.start,
            amount.end,
            filing.filed,
            filing.accession,
            amount.value,
            reported_concept=amount.source,
            scope=amount.scope or metric,
            calculation=amount.concept if len(amount.terms) > 1 else None,
            strategy=amount.strategy,
        )

    debt_fields = {
        "LongTermDebt": "debt",
        "ShortTermBorrowings": "short_debt",
        "CommercialPaper": "commercial_paper",
    }
    if instant:
        period = None, filing.period
        if "CashAndCashEquivalents" in missing and (cash := statements.backfill_cash(period)):
            yield resolved("cash", cash)
        if requested := {metric for field, metric in debt_fields.items() if field in missing}:
            for metric, amount in statements.backfill_debt(period, statements.debt(period)).items():
                if metric in requested:
                    yield resolved(metric, amount)
    duration_fields = {
        "GrossProfitTTM": "gross",
        "OperatingIncomeTTM": "operating",
        "DepreciationAndAmortizationTTM": "da",
    }
    periods = set(statements.periods("IncomeStatement")) | set(
        statements.periods("CashFlowStatement")
    )
    for field, metric in duration_fields.items():
        if field in missing:
            for period in sorted(p for p in periods if p[0] is not None):
                if amount := statements.backfill_income(metric, period):
                    yield resolved(metric, amount)
    if instant and listing_member and "BookValue" in missing:
        from edgar.xbrl.core import unit_currency_measure

        equity_tags = ("us-gaap:StockholdersEquity", "us-gaap:CommonStockSharesOutstanding")
        for item in xbrl.facts.query().by_concept("^(?:" + "|".join(equity_tags) + ")$").execute():
            context = xbrl.contexts[item["context_ref"]]
            member = class_member(context.dimensions)
            if (
                not member
                or as_date(context.period.get("instant")) != filing.period
                or str(context.entity.get("identifier", "")).lstrip("0") != str(cik)
            ):
                continue
            unit_def = xbrl.units.get(item.get("unit_ref"), {})
            value = item.get("numeric_value")
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not isfinite(value)
                or unit_def.get("denominator")
            ):
                continue
            if item["concept"] == equity_tags[0]:
                measure = unit_currency_measure(unit_def)
                if not measure:
                    continue
                metric, unit = "class_equity", measure.rsplit(":", 1)[-1]
            else:
                if (
                    member != listing_member
                    or unit_def.get("measure", "").rsplit(":", 1)[-1] != "shares"
                    or value <= 0
                ):
                    continue
                metric, unit = "class_shares", "shares"
            yield Fact(
                "overview_backfill:" + metric,
                unit,
                None,
                filing.period,
                filing.filed,
                filing.accession,
                value,
                member=member,
                reported_concept=f"{item['concept']}@{item['context_ref']}:{unit}={value}",
                decimals=item.get("decimals"),
                strategy="note_dimension",
            )

    if not missing & {"WeightedAverageSharesTTM", "DilutedEPSTTM"}:
        return

    tags = (
        "us-gaap:ScheduleOfEarningsPerShareBasicAndDilutedTableTextBlock",
        "us-gaap:EarningsPerSharePolicyTextBlock",
        "us-gaap:WeightedAverageNumberOfSharesIssuedBasic",
    )
    matches = defaultdict(list)
    for item in xbrl.facts.query().by_concept("^(?:" + "|".join(tags) + ")$").execute():
        context = xbrl.contexts[item["context_ref"]]
        if context.dimensions or str(context.entity.get("identifier", "")).lstrip("0") != str(cik):
            continue
        start = as_date(context.period.get("startDate"))
        end = as_date(context.period.get("endDate"))
        if not start or not end or end > filing.period:
            continue
        matches[item["concept"]].append((item, start, end))

    def note(tag, pattern):
        for item, _, end in matches[tag]:
            value = item.get("value")
            if end == filing.period and isinstance(value, str) and value:
                content = " ".join(
                    html.fragment_fromstring(value, create_parent=True).text_content().split()
                )
                if re.search(pattern, content, re.I):
                    return f"{tag}@{item['context_ref']}"
        return None

    table = note(
        tags[0],
        r"weighted[- ]average (?:number of (?:common )?)?shares(?: outstanding)?\s*[–-]?\s*(?:basic|\(millions of shares\))",
    )
    if not table:
        return
    scope = note(
        tags[1],
        r"dividing[^.]{0,230}weighted[- ]average[^.]{0,90}(?:outstanding shares of|shares of (?:common stock )?outstanding|(?:common )?shares outstanding|number of shares of common stock outstanding)",
    )
    if scope and "WeightedAverageSharesTTM" in missing:
        tag = tags[2]
        for item, start, end in matches[tag]:
            unit = xbrl.units.get(item.get("unit_ref"), {})
            value = item.get("numeric_value")
            if (
                unit.get("measure", "").rsplit(":", 1)[-1] == "shares"
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
                and isfinite(value)
                and value > 0
            ):
                yield Fact(
                    "overview_backfill:weighted",
                    "shares",
                    start,
                    end,
                    filing.filed,
                    filing.accession,
                    value,
                    reported_concept=(
                        f"{tag}@{item['context_ref']}:shares={value}; EPS table {table}; policy {scope}"
                    ),
                    scope="weighted",
                    decimals=item.get("decimals"),
                    strategy="alias",
                )
    if "DilutedEPSTTM" in missing and (
        shared := note(
            tags[0],
            r"earnings (?:\(loss\) )?per common share and earnings (?:\(loss\) )?per common share\s*[-–—]\s*assuming dilution are the same in each period shown",
        )
    ):
        yield Fact(
            "overview_backfill:shared_eps_denominator",
            "shares",
            None,
            filing.period,
            filing.filed,
            filing.accession,
            1,
            reported_concept=shared,
            strategy="note_scope",
        )


def filing_industry(report, filing, cik):
    filers = {
        str(info.sic)
        for filer in (report.header.filers or ())
        if (info := filer.company_information)
        and str(info.cik).lstrip("0") == str(cik)
        and info.sic
    }
    if len(filers) == 1 and (match := re.fullmatch(r"(.+?)\s*\[(\d{4})\]", next(iter(filers)))):
        name, sic = match.groups()
        header = filing.url.rsplit("/", 1)[0] + "/" + filing.accession + ".txt"
        return {"_sic": (sic, header), "Industry": (f"SEC SIC {sic} — {name}", header)}
    return {}


_FILING_URL = (
    r"(?P<url>(?:https?://)?(?:[a-z0-9-]+\.)+(?:aero|com|net|org|gov|io|co)"
    r"\b(?:/[^\s,;()<>“”]*)?)(?![a-z0-9-]|\.[a-z0-9])"
)
_SITE_LABEL = (
    r"(?P<kind>investor(?: relations)? |corporate |internet |u\.s\. )?"
    r"(?:web\s*site(?: address)?|internet address)\b"
    r"[\s,:=(]*(?:(?:is|at|located)[\s,:]+)*" + _FILING_URL
)
_SITE_ALTERNATES = (
    (r"\bthe (?:company|firm|corporation) (?:also )?maintains a web\s*site at\s+", False),
    (r"\bthe (?:company|firm|corporation) (?:also )?uses its investor web\s*site at\s+", True),
    (
        r"\bour (?:recent )?(?:annual|periodic) reports (?:on form 10-k|filed with the securities and exchange commission)"
        r"[^.]{0,320}?\bavailable (?:free of charge )?at\s+(?=https?://)",
        True,
    ),
)


def disclosed_site(text, issuer_name, listed_symbol=None):
    from urllib.parse import urlsplit

    name = re.sub(r"[^a-z0-9]+", " ", issuer_name.lower()).strip()
    names = {name, re.split(r" (?:inc|corp|corporation|company|llc|ltd|plc|co)\b", name)[0]}
    names.discard("")
    issuer_patterns = [r"[,. ]+".join(re.escape(word) for word in n.split()) for n in names]
    if issuer_patterns:
        operating_name = re.search(
            r"(?i)\b(?:" + "|".join(issuer_patterns) + r")\.? operates as ([A-Za-z0-9 &.-]+?)\s*\(",
            text,
        )
        if operating_name:
            issuer_patterns.append(re.escape(operating_name[1]))
        # A ticker verified from the SEC cover can be reused only if the
        # filing itself joins that abbreviation to the full issuer name.
        if (
            listed_symbol
            and name
            and re.search(
                r"\b"
                + re.escape(listed_symbol)
                + r"\s+"
                + r"[,. ]+".join(map(re.escape, name.split())),
                text,
                re.I,
            )
        ):
            issuer_patterns.append(re.escape(listed_symbol))
    possessives = [r"the (?:company|firm|corporation)", *issuer_patterns]
    direct = re.compile(r"\b(?:our|(?:" + "|".join(possessives) + r")[’']s)\s+" + _SITE_LABEL, re.I)
    candidates = defaultdict(set)

    def save(match, investor=False):
        url = match["url"].rstrip("./")
        parts = urlsplit(url if "://" in url else "https://" + url)
        host = parts.hostname
        if not host or host.endswith((".gov", ".edu")):
            return
        path = parts.path.rstrip("/")
        investor |= bool(
            re.search(
                r"(?i)^(?:www\.)?(?:ir[.-]|investors?[.-]|shareholders?[.-])|investors?\.", host
            )
            or re.search(r"(?i)(?:^|/)ir(?:/|$)|investor|shareholder", path)
        )
        candidates[(investor, bool(path))].add("https://" + host + path)

    for match in direct.finditer(text):
        save(match, bool(match["kind"] and match["kind"].lower().startswith("investor")))
    for prefix, investor in _SITE_ALTERNATES:
        for match in re.finditer(prefix + _FILING_URL, text, re.I):
            save(match, investor=investor)
    if issuer_patterns:
        for match in re.finditer(
            r"\b(?:"
            + "|".join(issuer_patterns)
            + r") encourages investors and others to (?:frequently )?visit its web\s*site\s*[(: ]*"
            + _FILING_URL,
            text,
            re.I,
        ):
            save(match)
    if candidates:
        best = candidates[min(candidates)]
        unique = {url.removeprefix("https://www.").removeprefix("https://") for url in best}
        if len(unique) == 1:
            return min(best, key=lambda url: not url.startswith("https://www.")), min(candidates)[0]
    return None


def cross_referenced_business(document):
    """Follow a printed Item 1 cross-reference within the same filing."""
    for row in document.xpath("//tr"):
        table = row.xpath("ancestor::table[1]")
        row_text = " ".join(" ".join(row.itertext()).split())
        ref = re.fullmatch(
            r"Item\s+1\.\s*Business\s+(\d+)(?:[-–]\d+)?(?:\s*,\s*\d+(?:[-–]\d+)?)*", row_text, re.I
        )
        if (
            not ref
            or not table
            or not re.search(
                r"(?i)10-k cross.reference index", " ".join(" ".join(table[0].itertext()).split())
            )
        ):
            continue
        page = int(ref[1])
        for marker in document.xpath("//hr[contains(@style, 'page-break')]"):
            footer = next(
                (
                    text
                    for node in marker.itersiblings(preceding=True)
                    if (text := " ".join(node.text_content().split()))
                ),
                "",
            )
            if not re.fullmatch(rf"(?:\d{{4}}\s+FORM 10-K\s+)?{page - 1}", footer, re.I):
                continue
            for block in marker.itersiblings():
                if block.tag == "hr":
                    break
                if block.tag not in {"p", "div"} or block.xpath(".//table"):
                    continue
                first = " ".join(
                    (block[0].text_content() if len(block) else block.text or "").split()
                )
                line = " ".join(" ".join(block.itertext()).split())
                if (
                    re.match(
                        r"(?i)^(?:about (?!this\b)|business overview\b|company overview\b)", first
                    )
                    and len(line) >= 140
                ):
                    return line, page
    return None


def incorporated_annual_website(report, filing, document):
    """Read an issuer website expressly incorporated from the same 10-K submission."""
    from lxml import etree, html

    text = " ".join(" ".join(document.itertext()).split())
    if not re.search(r"(?i)website information and company reporting\s*[—–-]\s*page\s+\d+", text):
        return None
    links = {
        link.get("href")
        for link in document.xpath("//a[@href]")
        if re.fullmatch(
            r"(?i)annual report to (?:security|stock)\s*holders",
            " ".join(link.text_content().split()),
        )
        and re.fullmatch(r"[a-zA-Z0-9_.-]+\.html?", link.get("href"))
    }
    if len(links) != 1:
        return None
    name = next(iter(links))
    exhibits = [
        exhibit
        for exhibit in report.sgml().attachments
        if exhibit.document_type == "EX-13" and exhibit.document == name
    ]
    if len(exhibits) != 1 or not (content := exhibits[0].content):
        return None
    try:
        exhibit = html.fromstring(content.encode("utf-8") if isinstance(content, str) else content)
    except (etree.ParserError, etree.XMLSyntaxError):
        return None
    for hidden in exhibit.xpath("//*[name()='ix:header' or name()='ix:hidden']"):
        hidden.drop_tree()
    text = " ".join(" ".join(exhibit.itertext()).split())
    sites = {
        match["url"].rstrip("./").lower().removeprefix("https://").removeprefix("http://")
        for match in re.finditer(
            r"(?i)\bon the internet\s+topics featured in this annual report can be found online at\s+"
            + _FILING_URL,
            text,
        )
    }
    if len(sites) == 1:
        site = next(iter(sites))
        if "/" not in site and not site.endswith((".gov", ".edu")):
            return "https://" + site, filing.url.rsplit("/", 1)[
                0
            ] + f"/{name} (EX-13, on the Internet)"
    return None


def filing_business(report, filing, listed_symbol=None):
    obj = report.obj()
    business = getattr(obj, "business", None) or ""
    source = filing.url + " (Part I, Item 1)"
    paragraphs = [
        " ".join(line.split())
        for line in business.splitlines()
        if not re.match(r"^\s*item\s+1\b", line, re.I)
    ]
    if re.match(r"^\s*(?:note\s+\d+\.|form\s+10-k\s+cross.reference index)", business, re.I):
        paragraphs = []
    result = {}
    boilerplate = re.compile(
        r"^(?:note\s+\d+\.|\([a-z]\)\s+incorporated|this annual report|"
        r"forward.looking statements|the following table|in this report|"
        r"in the (?:first|second|third|fourth) quarter)",
        re.I,
    )
    business_language = re.compile(
        r"\b(?:business|products|services|operates?|provides?|markets?|designs?|"
        r"manufactur\w+|customers?|retail|platform|incorporated|founded|technology)\b",
        re.I,
    )
    introductory = next(
        (
            line
            for line in paragraphs[:35]
            if len(line) >= 140 and not boilerplate.search(line) and business_language.search(line)
        ),
        "",
    )
    if introductory:
        excerpt = (
            introductory[:520].rsplit(" ", 1)[0] + "…" if len(introductory) > 520 else introductory
        )
        result["Description"] = (excerpt, source)
    site_pattern = re.compile(
        r"\b(?P<kind>corporate website|company website|our website|maintains a website|"
        r"website at the following address)\b[\s,:=(]*(?:(?:is|at|located)[\s,:]+)*"
        r"(?P<url>(?:https?://)?(?:[a-z0-9-]+\.)+[a-z]{2,})(?![a-z0-9-])",
        re.I,
    )
    site_matches = defaultdict(set)
    for match in site_pattern.finditer(" ".join(business.split())):
        host = re.sub(r"^https?://", "", match["url"], flags=re.I).lower()
        if not host.endswith((".gov", ".org")):
            site_matches[
                "corporate"
                if match["kind"].lower().startswith(("corporate", "company"))
                else "other"
            ].add(host)
    hosts = site_matches["corporate"] or site_matches["other"]
    if len(hosts) == 1:
        result["OfficialSite"] = ("https://" + next(iter(hosts)), source)
    if len(result) < 2 and (document_html := report.html()):
        from lxml import etree, html

        try:
            document = html.fromstring(document_html.encode("utf-8"))
        except (etree.ParserError, etree.XMLSyntaxError):
            return result
        for hidden in document.xpath("//*[name()='ix:header' or name()='ix:hidden']"):
            hidden.drop_tree()
        if "Description" not in result and (match := cross_referenced_business(document)):
            line, page = match
            excerpt = line[:520].rsplit(" ", 1)[0] + "…" if len(line) > 520 else line
            result["Description"] = (excerpt, filing.url + f" (Item 1 cross-reference, p. {page})")
        if "OfficialSite" not in result:
            text = " ".join(" ".join(document.itertext()).split())
            issuer = getattr(report, "company", "") or ""
            if match := disclosed_site(text, issuer, listed_symbol):
                url, investor = match
                label = (
                    "issuer investor relations disclosure"
                    if investor
                    else "issuer website disclosure"
                )
                result["OfficialSite"] = (url, f"{filing.url} ({label})")
            elif site := incorporated_annual_website(report, filing, document):
                result["OfficialSite"] = site
    return result


def edgartools_data(symbol, cik):
    # Delayed import keeps EdgarTools' disk cache and HTTP client out of unrelated tools.
    from edgar import Company, set_identity
    from edgar.exceptions import CompanyFactsNotFoundError, CompanyNotFoundError, EdgarError

    set_identity(_user_agent())
    try:
        company = Company(cik)
        reports = company.get_filings(form=list(FORMS), amendments=True)
        filings = []
        for item in reports.data.select(
            [
                "accession_number",
                "reportDate",
                "filing_date",
                "acceptanceDateTime",
                "form",
                "primaryDocument",
            ]
        ).to_pylist():
            filing = filing_record(company.cik, *item.values())
            if filing:
                filings.append(filing)
        try:
            entity_facts = company.get_facts()
        except CompanyFactsNotFoundError:
            entity_facts = ()
        if entity_facts is None:
            raise VendorUnavailableError(
                f"EdgarTools returned no readable CompanyFacts for {symbol}"
            )
        facts = [
            Fact(
                f.concept,
                normalize_unit(f.unit),
                f.period_start,
                f.period_end,
                f.filing_date,
                f.accession,
                f.value,
            )
            for f in entity_facts
            if f.concept in CONCEPT_TAGS
            and f.period_end
            and f.filing_date
            and isinstance(f.value, (int, float))
        ]
        return filings, facts, reports
    except CompanyNotFoundError as exc:
        raise NoMarketDataError(symbol, symbol, "SEC ticker lookup returned no filer") from exc
    except EdgarError as exc:
        raise VendorUnavailableError(
            f"EdgarTools request failed for {symbol} ({type(exc).__name__})"
        ) from exc


def q4_diluted_eps(content, current_end, prior_end, annual_eps):
    """Return the two explicitly reported GAAP Q4 EPS cells from a comparative exhibit."""
    from lxml import etree, html

    try:
        document = html.fromstring(content.encode("utf-8") if isinstance(content, str) else content)
    except (etree.ParserError, etree.XMLSyntaxError):
        return None
    for hidden in document.xpath("//*[name()='ix:header' or name()='ix:hidden']"):
        hidden.drop_tree()
    dates = [d.strftime("%B %d, %Y").replace(" 0", " ") for d in (current_end, prior_end)]
    matches = set()
    for table in document.xpath("//table[.//tr[contains(., 'Three Months Ended')]]"):
        if table.xpath(".//table"):
            continue
        rows = [
            [
                text
                for cell in row.xpath("./td|./th")
                if (text := " ".join(cell.text_content().split()))
            ]
            for row in table.xpath(".//tr")
        ]
        rows = [row for row in rows if row]
        if len(rows) < 5 or rows[0] != ["Three Months Ended", "Twelve Months Ended"]:
            continue
        if [re.sub(r",\s*", ", ", cell) for cell in rows[1]] != dates * 2:
            continue
        for heading, basic, diluted in zip(rows, rows[1:], rows[2:], strict=False):
            if heading != ["Earnings per share:"] or basic[0] != "Basic" or diluted[0] != "Diluted":
                continue
            values = [cell for cell in diluted[1:] if cell != "$"]
            if len(values) != 4 or any(not re.fullmatch(r"-?\d+\.\d{2}", v) for v in values):
                continue
            values = tuple(map(float, values))
            if values[2] == annual_eps and values[1] != 0:
                matches.add(values[:2])
    return next(iter(matches)) if len(matches) == 1 else None


def q4_earnings_release(cik, annual, cutoff, prior_end, annual_eps):
    from edgar import Company
    from edgar.exceptions import EdgarError

    reports = Company(cik).get_filings(form="8-K", amendments=False)
    found = []
    for row in reports.data.to_pylist():
        if "2.02" not in (row.get("items") or "").split(","):
            continue
        if abs((row["filing_date"] - annual.filed).days) > 7:
            continue
        filing = filing_record(
            cik,
            row["accession_number"],
            row["reportDate"],
            row["filing_date"],
            row["acceptanceDateTime"],
            row["form"],
            row["primaryDocument"],
        )
        if not filing or not filing.accepted or not annual.period <= filing.available < cutoff:
            continue
        try:
            (report,) = reports.filter(accession_number=filing.accession)
            for exhibit in report.sgml().attachments:
                if exhibit.document_type not in {"EX-99", "EX-99.1"} or not exhibit.content:
                    continue
                if values := q4_diluted_eps(exhibit.content, annual.period, prior_end, annual_eps):
                    url = filing.url.rsplit("/", 1)[0] + "/" + exhibit.document
                    found.append((filing, url, *values))
        except (EdgarError, FileNotFoundError):
            continue
    if len({entry[2:] for entry in found}) == 1:
        return min(found)
    return None


def overview(
    symbol,
    cutoff,
    filings,
    facts,
    cover,
    *,
    primary=(),
    profile=None,
    semantic=False,
    backfill=(),
    succession=None,
):
    """Compute overview values from eligible original facts and periodic reports."""
    latest, annual = filing_choices(filings, cutoff)
    result = Overview(
        {},
        {},
        share_class=cover.get("_share_class"),
        single_common_class=cover.get("_single_common_class"),
        common_share_counts=cover.get("_common_share_counts", {}),
        share_count_date=cover.get("_share_count_date"),
        latest_filing=latest,
        succession=succession or {},
    )
    if latest is None:
        return result

    def add(field, value, source, calculation=None):
        if value is not None:
            result.values[field] = value
            result.sources[field] = source
            if calculation:
                result.calculations[field] = calculation

    for field, value in cover.items():
        if field in FIELDS:
            source = latest.url
            if field == "SharesOutstanding":
                source += f" (observed {cover['_share_date']})"
            add(field, value, source)
    for field, (value, source) in (profile or {}).items():
        if field == "_sic":
            result.sic = value
        else:
            add(field, value, source)
    add("LatestQuarter", latest.period.isoformat(), latest.url)
    if annual:
        add(
            "FiscalYearEnd",
            month_name[annual.period.month],
            annual.url + (" | " + succession["source"] if succession else ""),
        )
    eligible = {f.accession: f for f in filings if f.period <= f.available < cutoff}
    contexts = defaultdict(set)
    # Source XBRL can disambiguate a joint filing and supply facts omitted by
    # CompanyFacts. Only replace the exact accession, dates, concept and unit.
    verified = defaultdict(set)
    for fact in (*primary, *backfill):
        verified[(fact.accession, fact.concept, fact.unit, fact.start, fact.end, fact.member)].add(
            fact
        )
    for fact in (*facts, *(f for group in verified.values() for f in group)):
        key = (fact.accession, fact.concept, fact.unit, fact.start, fact.end, fact.member)
        if key in verified and (
            fact not in verified[key]
            or not fact.reported_concept
            and any(f.reported_concept for f in verified[key])
        ):
            continue
        filing = eligible.get(fact.accession)
        if filing and fact.filed == filing.filed and fact.end <= filing.period:
            contexts[(fact.concept, fact.unit, fact.end, fact.start, fact.member)].add(fact)
    by_end = defaultdict(list)
    from tradingagents.dataflows.vendors.sec_statement_resolver import rounding_interval

    for (concept, unit, end, _start, member), versions in contexts.items():
        newest = max(versions, key=lambda f: (eligible[f.accession].available, f.accession))
        same_filing = [f for f in versions if f.accession == newest.accession]
        if len(same_filing) == 1:
            by_end[(concept, unit, end, member)].append(newest)
        elif all(f.decimals is not None for f in same_filing):
            precise = min(
                same_filing,
                key=lambda f: (
                    rounding_interval(f.value, f.decimals)[1]
                    - rounding_interval(f.value, f.decimals)[0]
                ),
            )
            if all(
                rounding_interval(f.value, f.decimals)[0]
                <= precise.value
                <= rounding_interval(f.value, f.decimals)[1]
                for f in same_filing
            ):
                by_end[(concept, unit, end, member)].append(precise)

    currencies = {
        fact.unit: fact
        for fact in primary
        if fact.concept in {"us-gaap:Assets", "us-gaap:StockholdersEquity"}
        and fact.accession == latest.accession
        and fact.end == latest.period
        and fact.start is None
        and re.fullmatch(r"[A-Z]{3}", fact.unit)
    }
    currency = next(iter(currencies)) if len(currencies) == 1 else None

    def metric_unit(metric):
        return (
            f"{currency or 'USD'}/shares"
            if metric in PER_SHARE
            else ("shares" if metric in SHARE_METRICS else currency or "USD")
        )

    semantic_metrics = {"revenue", "gross", "da", "cash", "total_debt", "debt", "short_debt"}

    def pick(metric, end, span, tag=None, member=None, *, recover=False):
        unit = metric_unit(metric)
        canonical = "overview:" + metric
        if (semantic and metric in semantic_metrics) or tag == canonical:
            candidates = (canonical,)
        else:
            candidates = tuple(
                "us-gaap:" + candidate for candidate in ((tag,) if tag else CONCEPTS[metric])
            )
        if recover:
            candidates += ("overview_backfill:" + metric,)
        for candidate in candidates:
            if candidate == "us-gaap:DepreciationAmortizationAndAccretionNet":
                continue
            matches = [
                f
                for f in by_end[(candidate, unit, end, member)]
                if (
                    f.start is None
                    if span is None
                    else f.start is not None and span[0] <= (f.end - f.start).days <= span[1]
                )
            ]
            if len(matches) == 1:
                return matches[0]
        return None

    def sources(*inputs):
        return " | ".join(
            dict.fromkeys(
                f"{f.reported_concept or f.concept} {f.start or ''}/{f.end} {eligible[f.accession].url}"
                for f in inputs
            )
        )

    def recovery(field, inputs, strategy=None):
        if not strategy and not any(f.strategy for f in inputs):
            return
        result.backfill[field] = {
            "strategy": strategy
            or ("temporal_aggregation" if len(inputs) == 3 else inputs[0].strategy),
            "inputs": [
                {
                    "strategy": f.strategy
                    or ("direct" if not f.calculation else "accounting_identity"),
                    "tag": f.concept,
                    "reported": f.reported_concept or f.concept,
                    "value": f.value,
                    "unit": f.unit,
                    "start": str(f.start) if f.start else None,
                    "end": str(f.end),
                    "member": f.member,
                    "accession": f.accession,
                    "filing_date": str(f.filed),
                    "accepted_at": eligible[f.accession].accepted.isoformat()
                    if eligible[f.accession].accepted
                    else None,
                    "filing_form": eligible[f.accession].form,
                }
                for f in dict.fromkeys(inputs)
            ],
        }

    def fiscal_to_date(metric, end, fy_end, tag=None, member=None, *, recover=False):
        start = fy_end + timedelta(days=1)
        days = (end - start).days
        return (
            pick(metric, end, (days, days), tag, member, recover=recover)
            if 60 <= days <= 295
            else None
        )

    def ttm_inputs(metric, member=None, *, derived=False, recover=False):
        direct = pick(
            metric,
            latest.period,
            (350, 380),
            "overview:" + metric if derived else None,
            member,
            recover=recover,
        )
        if direct:
            return (direct,)
        if annual is None or latest.period == annual.period:
            return ()
        if succession and metric not in succession["metrics"]:
            return ()
        tags = (
            ("overview:" + metric,)
            if derived or semantic and metric in semantic_metrics
            else (*CONCEPTS[metric], None)
        )
        for tag in tags:
            # Only total-revenue restagging between two verified primary
            # statements may mix aliases. Preserve common scope within the Q.
            if tag is None and metric != "revenue":
                continue
            year = pick(metric, annual.period, (350, 380), tag, member, recover=recover)
            if not year:
                continue
            new = fiscal_to_date(metric, latest.period, annual.period, tag, member, recover=recover)
            target = latest.period - timedelta(days=365)
            prior = [
                fact
                for offset in range(-7, 8)
                if (
                    fact := fiscal_to_date(
                        metric,
                        target + timedelta(days=offset),
                        year.start - timedelta(days=1),
                        tag,
                        member,
                        recover=recover,
                    )
                )
            ]
            if tag is None and (
                not new
                or len(prior) != 1
                or new.concept != prior[0].concept
                or any(
                    f not in verified[(f.accession, f.concept, f.unit, f.start, f.end, f.member)]
                    for f in (year, new, *prior)
                )
                or not {year.concept, new.concept}
                <= {
                    "us-gaap:Revenues",
                    "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
                }
            ):
                continue
            if (
                new
                and len(prior) == 1
                and abs((new.end - new.start).days - (prior[0].end - prior[0].start).days) <= 7
                and (year.scope or metric) == (new.scope or metric) == (prior[0].scope or metric)
                and (
                    not any(f.strategy for f in (year, new, prior[0]))
                    or year.accession == annual.accession
                    and new.accession == prior[0].accession == latest.accession
                )
            ):
                return year, new, prior[0]
        return ()

    def fact_value(fact):
        if correct_weighted_share_scale(fact):
            return fact.value * 1_000_000
        return fact.value

    def combine(inputs, values):
        if len(inputs) == 1:
            return values[0]
        return values[0] + values[1] - values[2]

    def ttm(metric, member=None, *, derived=False, recover=False):
        inputs = ttm_inputs(metric, member, derived=derived, recover=recover)
        if not inputs:
            return None, "", None
        source = sources(*inputs)
        if succession and len(inputs) == 3:
            source += " | " + succession["source"] + " | " + succession["comparison_filing"]
        method = (
            "Latest FY + current YTD − comparable prior YTD"
            if len(inputs) == 3
            else inputs[0].calculation
        )
        amounts = [fact_value(f) for f in inputs]
        if metric in SHARE_METRICS:
            days = [(f.end - f.start).days + 1 for f in inputs]
            value = combine(inputs, [a * d for a, d in zip(amounts, days, strict=True)]) / combine(
                inputs, days
            )
            cover_shares = (
                cover.get("SharesOutstanding")
                if member or result.single_common_class is True or not result.share_class
                else None
            )
            if value <= 0 or (
                cover_shares and not cover_shares / 100 <= value <= cover_shares * 100
            ):
                return None, "", None
            if any(correct_weighted_share_scale(f) for f in inputs):
                source += " | filing presentation: shares in millions"
            if method:
                method = "(FY − prior YTD + current YTD) weighted by period days"
            if any(correct_weighted_share_scale(f) for f in inputs):
                method = (method + "; " if method else "") + "convert displayed millions to shares"
            return value, source, method
        return combine(inputs, amounts), source, method

    def same_report(metric, anchor):
        for tag in CONCEPTS[metric]:
            matches = [
                f
                for f in contexts[
                    ("us-gaap:" + tag, metric_unit(metric), anchor.end, anchor.start, anchor.member)
                ]
                if f.accession == anchor.accession
            ]
            if matches and len({f.value for f in matches}) == 1:
                return matches[0]
        return None

    def share_basis(field, inputs):
        result.per_share_basis[field] = (
            min(f.start for f in inputs),
            max(eligible[f.accession].available for f in inputs),
        )

    def comparable_eps(earnings, shares, eps, count):
        low, high = rounding_interval(earnings.value, earnings.decimals)
        min_shares, max_shares = rounding_interval(count, shares.decimals)
        if min_shares <= 0:
            return False
        limits = [n / d for n in (low, high) for d in (min_shares, max_shares)]
        minimum, maximum = rounding_interval(eps.value, eps.decimals)
        return min(limits) <= maximum and minimum <= max(limits)

    diluted_windows = {}

    def eps_window(member, periods, inputs):
        start = periods[0].start if len(periods) == 1 else periods[2].end + timedelta(days=1)
        diluted_windows[member] = DilutedEPSWindow(
            start, latest.period, member, max(eligible[f.accession].available for f in inputs), inputs
        )

    def ttm_eps(metric, weighted_metric, member=None):
        direct = pick(metric, latest.period, (350, 380), member=member)
        if direct:
            share_basis((metric, member) if member else metric, (direct,))
            if metric == "diluted":
                eps_window(member, (direct,), (direct,))
            return direct.value, sources(direct), None
        shares = ttm_inputs(weighted_metric, member)
        if len(shares) != 3:
            return None, "", None
        eps = [same_report(metric, share) for share in shares]
        if not all(eps):
            return None, "", None
        share_counts = [fact_value(f) for f in shares]
        if min(share_counts) <= 0 or max(share_counts) > 2 * min(share_counts):
            return None, "", None
        denominator, share_source, _ = ttm(weighted_metric, member)
        if not denominator:
            return None, "", None
        share_basis((metric, member) if member else metric, shares)
        if metric == "diluted":
            eps_window(member, shares, (*eps, *shares))
        earnings = [e.value * fact_value(f) for e, f in zip(eps, shares, strict=True)]
        return (
            combine(shares, earnings) / denominator,
            sources(*eps) + " | " + share_source,
            "Combine earnings implied by filed EPS × matched weighted shares, then divide by TTM weighted shares",
        )

    metrics = {
        metric: ttm(metric)
        for metric in ("revenue", "gross", "operating", "net", "da", "dividend", "weighted")
    }
    if semantic and metrics["operating"][0] is None:
        metrics["operating"] = ttm("operating", derived=True)
    if revenue_inputs := ttm_inputs("revenue"):
        start = (
            revenue_inputs[0].start
            if len(revenue_inputs) == 1
            else revenue_inputs[2].end + timedelta(days=1)
        )
        if 350 <= (latest.period - start).days <= 380:
            result.fiscal_ttm = (start, latest.period)
    metrics["eps"] = ttm_eps("eps", "weighted")
    metrics["diluted"] = ttm_eps("diluted", "weighted_diluted")
    result.diluted_eps_window = diluted_windows.get(None)
    if result.single_common_class is False and (member := cover.get("_listing_member")):
        for metric, weighted_metric in (("eps", "weighted"), ("diluted", "weighted_diluted")):
            value, source, method = ttm_eps(metric, weighted_metric, member)
            if value is not None:
                source += f" | SEC listed common stock member {member}"
                metrics[metric] = (value, source, method)
                result.per_share_basis[metric] = result.per_share_basis[(metric, member)]
                if metric == "diluted":
                    result.class_eps = (value, source)
                    result.diluted_eps_window = diluted_windows[member]
    if semantic and backfill:
        for field, metric in (
            ("GrossProfitTTM", "gross"),
            ("OperatingIncomeTTM", "operating"),
            ("DepreciationAndAmortizationTTM", "da"),
            ("WeightedAverageSharesTTM", "weighted"),
        ):
            if metrics[metric][0] is None:
                derived = metric == "operating"
                metrics[metric] = ttm(metric, derived=derived, recover=True)
                if metrics[metric][0] is not None:
                    recovery(field, ttm_inputs(metric, derived=derived, recover=True))

        if metrics["diluted"][0] is None and result.single_common_class is True:
            # Some filings explicitly present one EPS denominator for both
            # bases. Require the EPS table at each accession and the filed
            # earnings numerator to reproduce both EPS values to rounding.
            shares = ttm_inputs("weighted")
            if (
                len(shares) == 3
                and shares[0].accession == annual.accession
                and (shares[1].accession == shares[2].accession == latest.accession)
            ):
                proofs = [
                    f
                    for report in (annual, latest)
                    for f in by_end[
                        ("overview_backfill:shared_eps_denominator", "shares", report.period, None)
                    ]
                    if f.accession == report.accession
                ]
                diluted = [same_report("diluted", share) for share in shares]
                basic = [same_report("eps", share) for share in shares]
                earnings = [same_report("net", share) for share in shares]
                counts = [fact_value(share) for share in shares]
                if (
                    len({f.accession for f in proofs}) == 2
                    and all(diluted + basic + earnings)
                    and all(f.concept == "us-gaap:NetIncomeLoss" for f in earnings)
                    and min(counts) > 0
                    and max(counts) <= 2 * min(counts)
                    and all(
                        d.value == b.value
                        and d.decimals is not None
                        and comparable_eps(n, s, d, count)
                        for d, b, n, s, count in zip(
                            diluted, basic, earnings, shares, counts, strict=True
                        )
                    )
                    and (denominator := metrics["weighted"][0])
                    and denominator > 0
                ):
                    share_basis("diluted", shares)
                    inputs = (*earnings, *shares, *diluted, *basic, *proofs)
                    eps_window(None, shares, inputs)
                    result.diluted_eps_window = diluted_windows[None]
                    metrics["diluted"] = (
                        combine(shares, [f.value for f in earnings]) / denominator,
                        sources(*inputs),
                        "Approximate TTM diluted EPS: filed earnings (FY + current YTD − prior YTD) "
                        "divided by period-day-weighted shares; EPS note uses a shared basic/diluted basis",
                    )
                    recovery("DilutedEPSTTM", inputs, "temporal_aggregation")
    if metrics["gross"][0] is None and not semantic:
        revenue = ttm_inputs("revenue")
        costs = [same_report("cost", f) for f in revenue]
        if revenue and all(costs) and all(c.value >= 0 for c in costs):
            metrics["gross"] = (
                combine(revenue, [r.value - c.value for r, c in zip(revenue, costs, strict=True)]),
                sources(*revenue, *costs),
                "Revenue − cost of revenue in matched periods, using FY + current YTD − prior YTD when needed",
            )
    for field, metric in (
        ("RevenueTTM", "revenue"),
        ("GrossProfitTTM", "gross"),
        ("EPS", "eps"),
        ("DilutedEPSTTM", "diluted"),
        ("DividendPerShare", "dividend"),
        ("NetIncomeTTM", "net"),
        ("OperatingIncomeTTM", "operating"),
        ("DepreciationAndAmortizationTTM", "da"),
        ("WeightedAverageSharesTTM", "weighted"),
    ):
        add(field, *metrics[metric])
    if currency:
        add("Currency", currency, sources(currencies[currency]))
    elif not currencies and metrics["revenue"][0] is not None:
        add("Currency", "USD", metrics["revenue"][1])
    if metrics["dividend"][0] is not None:
        share_basis("dividend", ttm_inputs("dividend"))
    operating, da = metrics["operating"], metrics["da"]
    if operating[0] is not None and da[0] is not None:
        add(
            "EBITDA",
            operating[0] + da[0],
            operating[1] + " | " + da[1],
            "OperatingIncomeTTM + DepreciationAndAmortizationTTM",
        )

    def ratio(field, numerator, denominator, formula):
        if numerator[0] is not None and denominator[0] not in (0, None):
            add(
                field, numerator[0] / denominator[0], numerator[1] + " | " + denominator[1], formula
            )

    def instant(metric):
        fact = pick(metric, latest.period, None)
        return (fact.value, sources(fact)) if fact else (None, "")

    assets, equity = instant("assets"), instant("equity")
    liabilities, total_equity = instant("liabilities"), instant("total_equity")
    debt, total_debt = instant("debt"), instant("total_debt")
    cash, short_debt = instant("cash"), instant("short_debt")
    commercial_paper = instant("commercial_paper")

    def recover_instant(field, metric, value):
        if (
            semantic
            and backfill
            and value[0] is None
            and (fact := pick(metric, latest.period, None, recover=True))
        ):
            recovery(field, (fact,))
            if fact.calculation:
                result.calculations[field] = fact.calculation
            return fact.value, sources(fact)
        return value

    debt = recover_instant("LongTermDebt", "debt", debt)
    short_debt = recover_instant("ShortTermBorrowings", "short_debt", short_debt)
    commercial_paper = recover_instant("CommercialPaper", "commercial_paper", commercial_paper)
    cash = recover_instant("CashAndCashEquivalents", "cash", cash)
    if semantic:
        for field, metric in (
            ("TotalDebt", "total_debt"),
            ("LongTermDebt", "debt"),
            ("ShortTermBorrowings", "short_debt"),
            ("CashAndCashEquivalents", "cash"),
        ):
            item = pick(metric, latest.period, None)
            if item and item.calculation:
                result.calculations[field] = item.calculation
    else:
        current, noncurrent = instant("debt_current"), instant("debt_noncurrent")
        all_current = instant("all_current_debt")
        if debt[0] is None and current[0] is not None and noncurrent[0] is not None:
            debt = (current[0] + noncurrent[0], current[1] + " | " + noncurrent[1])
            result.calculations["LongTermDebt"] = "Current + noncurrent portions of long-term debt"
        if total_debt[0] is None:
            if all_current[0] is not None and noncurrent[0] is not None:
                total_debt = (
                    all_current[0] + noncurrent[0],
                    all_current[1] + " | " + noncurrent[1],
                )
                result.calculations["TotalDebt"] = "All current debt + noncurrent debt"
            elif debt[0] is not None and short_debt[0] is not None:
                total_debt = (debt[0] + short_debt[0], debt[1] + " | " + short_debt[1])
                result.calculations["TotalDebt"] = "LongTermDebt + ShortTermBorrowings"
            elif (
                noncurrent[0] is not None
                and short_debt[0] is not None
                and "filed related + nonrelated parties" in noncurrent[1]
            ):
                total_debt = (noncurrent[0] + short_debt[0], noncurrent[1] + " | " + short_debt[1])
                result.calculations["TotalDebt"] = "Filed short-term and noncurrent debt"
    if total_debt[0] is not None and cash[0] is not None:
        result.net_debt = (
            total_debt[0] - cash[0],
            total_debt[1] + " | " + cash[1],
        )
        add("NetDebt", *result.net_debt, "TotalDebt − CashAndCashEquivalents")
    minority, temporary, total = (
        instant("noncontrolling"),
        instant("temporary_equity"),
        instant("balance_total"),
    )

    def reconciles(left, right, metrics=()):
        tolerance = 0.0
        for metric in metrics:
            fact = pick(metric, latest.period, None)
            if fact and fact.decimals is not None:
                low, high = rounding_interval(fact.value, fact.decimals)
                tolerance += (high - low) / 2
        return abs(left - right) <= max(1, tolerance)

    if equity[0] is None and total_equity[0] is not None and minority[0] is not None:
        equity = (total_equity[0] - minority[0], total_equity[1] + " | " + minority[1])
        result.calculations["StockholdersEquity"] = (
            "Total equity less reported noncontrolling interest"
        )
    result.preferred_equity = instant("preferred_equity")
    balance_equity = total_equity if total_equity[0] is not None else equity
    result.balance_check = {
        "assets": assets[0],
        "reported_total": total[0],
        "liabilities": liabilities[0],
        "equity": balance_equity[0],
        "temporary_equity": temporary[0],
    }
    balance_conflict = False
    equity_metric = "total_equity" if total_equity[0] is not None else "equity"
    component_metrics = ("assets", "liabilities", equity_metric)
    totals_match = (
        reconciles(assets[0], total[0], ("assets", "balance_total"))
        if assets[0] is not None and total[0] is not None
        else None
    )
    component_inputs_available = all(
        item[0] is not None for item in (assets, liabilities, balance_equity)
    )
    if component_inputs_available:
        components = liabilities[0] + balance_equity[0]
        components_match = reconciles(assets[0], components, component_metrics) or (
            temporary[0] is not None
            and reconciles(
                assets[0], components + temporary[0], (*component_metrics, "temporary_equity")
            )
        )
        balance_conflict = not components_match
        if balance_conflict and totals_match is not True:
            assets, equity = (None, ""), (None, "")
            result.calculations.pop("StockholdersEquity", None)
            for field in ("TotalAssets", "StockholdersEquity"):
                result.missing[field] = "Reconciliation: balance-sheet totals disagree"
    result.balance_check["components_reconciled"] = (
        not balance_conflict if component_inputs_available else None
    )
    result.balance_check["reported_totals_reconciled"] = totals_match
    if totals_match is False and semantic:
        balance_conflict = True
    for field, item in (
        ("TotalAssets", assets),
        ("StockholdersEquity", equity),
        ("TotalDebt", total_debt),
        ("LongTermDebt", debt),
        ("ShortTermBorrowings", short_debt),
        ("CommercialPaper", commercial_paper),
        ("CashAndCashEquivalents", cash),
    ):
        add(field, *item)
    ratio("ProfitMargin", metrics["net"], metrics["revenue"], "NetIncomeTTM / RevenueTTM")
    ratio(
        "OperatingMarginTTM",
        metrics["operating"],
        metrics["revenue"],
        "OperatingIncomeTTM / RevenueTTM",
    )
    if not semantic or not balance_conflict:
        ratio("ReturnOnAssetsTTM", metrics["net"], assets, "NetIncomeTTM / ending TotalAssets")
        ratio(
            "ReturnOnEquityTTM", metrics["net"], equity, "NetIncomeTTM / ending StockholdersEquity"
        )
    else:
        for field in ("ReturnOnAssetsTTM", "ReturnOnEquityTTM", "BookValue"):
            result.missing[field] = "Balance sheet detail reconciliation failed"
    if (not semantic or not balance_conflict) and (
        result.single_common_class is True
        or (result.single_common_class is None and not result.share_class)
    ):
        ratio(
            "BookValue",
            equity,
            (cover.get("SharesOutstanding"), latest.url),
            "StockholdersEquity / SharesOutstanding",
        )
    if (
        semantic
        and not balance_conflict
        and "BookValue" not in result.values
        and (
            result.single_common_class is False
            and (member := cover.get("_listing_member"))
            and not (result.preferred_equity[0] or temporary[0])
        )
    ):
        shares = by_end[("overview_backfill:class_shares", "shares", latest.period, member)]
        equity_terms = [
            f
            for f in backfill
            if f.concept == "overview_backfill:class_equity"
            and f.unit == currency
            and f.accession == latest.accession
            and f in by_end[(f.concept, f.unit, f.end, f.member)]
        ]
        listed_equity = [f for f in equity_terms if f.member == member]
        parent = pick("equity", latest.period, None)
        if (
            len(shares) == len(listed_equity) == 1
            and parent
            and parent.accession == latest.accession
            and len(equity_terms) == len({f.member for f in equity_terms})
            and {f.member for f in equity_terms} == cover.get("_common_share_members")
            and len(equity_terms) > 1
            and abs(parent.value - sum(f.value for f in equity_terms))
            <= sum(
                rounding_interval(f.value, f.decimals)[1] - f.value for f in (parent, *equity_terms)
            )
        ):
            class_equity, share_count = listed_equity[0], shares[0]
            evidence = (
                class_equity,
                share_count,
                parent,
                *(f for f in equity_terms if f != class_equity),
            )
            add(
                "BookValue",
                class_equity.value / share_count.value,
                sources(*evidence),
                "Filed stockholders' equity attributable to the listed common class / "
                "outstanding shares of that class at the same balance sheet date",
            )
            recovery("BookValue", evidence, "accounting_identity")
    ratio(
        "RevenuePerShareTTM",
        metrics["revenue"],
        metrics["weighted"],
        "RevenueTTM / WeightedAverageSharesTTM",
    )

    def quarter_from_ytd(metric, end, ytd, tag):
        start = ytd.start
        matches = {
            fact
            for lag in range(77, 106)
            if (prior_end := end - timedelta(days=lag)) >= start
            and (fact := pick(metric, prior_end, ((prior_end - start).days,) * 2, tag))
            and (fact.end - fact.start).days >= 77
        }
        if len(matches) != 1:
            return None
        prior = next(iter(matches))
        if prior.scope != ytd.scope:
            return None
        return ytd.value - prior.value, sources(ytd, prior), (end - prior.end).days

    def fourth_quarter_growth():
        if not semantic or latest != annual:
            return None
        current = pick("revenue", latest.period, (350, 380))
        if not current:
            return None
        prior = pick("revenue", current.start - timedelta(days=1), (350, 380))
        if not prior or prior.accession != current.accession or prior.scope != current.scope:
            return None

        def nine_months(year):
            # Only a single, verified face concept may be matched to the
            # issuer-level, non-dimensional CompanyFacts observation.
            expression = year.reported_concept or ""
            match = re.match(r"^(us-gaap:[A-Za-z0-9]+) \[role=[^;]+; \1@", expression)
            if (
                not match
                or expression.count("@") != 1
                or match[1].split(":")[-1] not in CONCEPTS["revenue"]
            ):
                return None
            candidates = [
                f
                for lag in range(77, 106)
                for f in by_end[(match[1], year.unit, year.end - timedelta(days=lag), None)]
                if f.start == year.start
                and 245 <= (f.end - f.start).days <= 295
                and eligible[f.accession].form in {"10-Q", "10-K"}
            ]
            return candidates[0] if len(candidates) == 1 else None

        current_ytd, prior_ytd = nine_months(current), nine_months(prior)
        if (
            not current_ytd
            or not prior_ytd
            or abs((current.end - current_ytd.end).days - (prior.end - prior_ytd.end).days) > 7
        ):
            return None
        current_q4, prior_q4 = current.value - current_ytd.value, prior.value - prior_ytd.value
        if current_q4 < 0 or prior_q4 <= 0:
            return None
        return (
            (current_q4 - prior_q4) / prior_q4,
            sources(current, current_ytd, prior, prior_ytd),
            "YoY change of Q4 consolidated revenue (each FY less same fiscal year's nine months)",
        )

    def comparable_revenue_from_ytd():
        inputs = ttm_inputs("revenue")
        if len(inputs) != 3:
            return None
        _, current, prior = inputs
        if (current.end - current.start).days <= 105 or current.concept != prior.concept:
            return None
        tag = (
            current.concept
            if current.concept.startswith("overview:")
            else current.concept.split(":")[-1]
        )
        current_quarter = quarter_from_ytd("revenue", current.end, current, tag)
        prior_quarter = quarter_from_ytd("revenue", prior.end, prior, tag)
        if (
            current_quarter
            and prior_quarter
            and prior_quarter[0]
            and abs(current_quarter[2] - prior_quarter[2]) <= 7
        ):
            return (
                (current_quarter[0] - prior_quarter[0]) / abs(prior_quarter[0]),
                current_quarter[1] + " | " + prior_quarter[1],
                "YoY change of fiscal quarters derived from current YTD less preceding YTD",
            )
        return None

    for field, metric in (
        ("QuarterlyRevenueGrowthYOY", "revenue"),
        ("QuarterlyEarningsGrowthYOY", "diluted"),
    ):
        quarter = pick(metric, latest.period, (77, 105))
        if quarter is None:
            continue
        tag = (
            quarter.concept
            if quarter.concept.startswith("overview:")
            else quarter.concept.split(":")[-1]
        )
        target = latest.period - timedelta(days=365)
        prior = [
            f
            for offset in range(-7, 8)
            if (f := pick(metric, target + timedelta(days=offset), (77, 105), tag))
        ]
        if len(prior) == 1 and prior[0].value != 0 and prior[0].scope == quarter.scope:
            old = prior[0]
            add(
                field,
                (quarter.value - old.value) / abs(old.value),
                sources(quarter, old),
                "(Current quarter − comparable prior-year quarter) / |prior-year quarter|",
            )
    if "QuarterlyRevenueGrowthYOY" not in result.values and (
        derived := (comparable_revenue_from_ytd() or fourth_quarter_growth())
    ):
        add("QuarterlyRevenueGrowthYOY", *derived)
    for field, metric in (
        ("RevenueTTM", "revenue"),
        ("TotalAssets", "assets"),
        ("CashAndCashEquivalents", "cash"),
        ("StockholdersEquity", "equity"),
        ("OperatingIncomeTTM", "operating"),
        ("DepreciationAndAmortizationTTM", "da"),
    ):
        if field in result.values or field in result.missing:
            continue
        tagged = {"us-gaap:" + tag for tag in CONCEPTS[metric]}
        candidates = [
            fact for fact in facts if fact.concept in tagged and fact.end == latest.period
        ]
        if field == "RevenueTTM" and annual is None and candidates:
            reason = "PIT: no eligible annual anchor for this registrant"
        elif candidates and all(fact.accession not in eligible for fact in candidates):
            reason = "PIT: matching observations only in filings outside the cutoff"
        elif any(fact.accession in eligible for fact in candidates):
            reason = "Parsing or coverage: ambiguous context, unit or comparable period inputs"
        else:
            reason = "Not verified: no equivalent consolidated filing line in accepted tags"
        result.missing[field] = reason
    for field, prerequisites in (
        ("EBITDA", ("OperatingIncomeTTM", "DepreciationAndAmortizationTTM")),
        ("NetDebt", ("TotalDebt", "CashAndCashEquivalents")),
    ):
        if field not in result.values:
            missing = [name for name in prerequisites if name not in result.values]
            result.missing[field] = "Calculation inputs: " + ", ".join(missing)
    if semantic:
        for field in (
            "CashAndCashEquivalents",
            "DepreciationAndAmortizationTTM",
            "RevenueTTM",
            "GrossProfitTTM",
            "LongTermDebt",
            "ShortTermBorrowings",
        ):
            if field not in result.values and "PIT:" not in result.missing.get(field, ""):
                result.missing[field] = {
                    "CashAndCashEquivalents": "Statement scope: unrestricted cash or explicit restricted-cash reconciliation unavailable",
                    "DepreciationAndAmortizationTTM": "Statement scope: complete pure D&A or comparable filing periods unavailable (mixed or partial expenses excluded)",
                    "RevenueTTM": "Statement scope: consolidated total revenue or comparable FY/YTD inputs unavailable",
                    "GrossProfitTTM": "Statement scope: gross profit or complete comparable revenue and cost of revenue unavailable",
                    "LongTermDebt": "Statement scope: complete carrying-value current/noncurrent long-term debt unavailable",
                    "ShortTermBorrowings": "Statement scope: separate short-term borrowings not verified",
                }[field]
    if "TotalDebt" not in result.values:
        result.missing["TotalDebt"] = (
            "Calculation inputs: complete non-overlapping borrowings unavailable"
        )
    if semantic:
        for field, reason in {
            "BookValue": "Equity basis: same-class common equity and eligible common shares could not be verified",
            "DilutedEPSTTM": "EPS basis: an eligible annual EPS or comparable same-class diluted numerator and shares were unavailable",
            "WeightedAverageSharesTTM": "Share basis: no comparable confirmed weighted-average shares across the FY and YTD inputs",
            "CommercialPaper": "Filing scope: no verified carrying amount outstanding for the complete commercial paper program at the reporting date",
        }.items():
            if field not in result.values:
                result.missing.setdefault(field, reason)
    if profile is not None:
        for field in ("Industry", "Description", "OfficialSite"):
            if field not in result.values:
                result.missing[field] = "PIT filing profile: no verified value in eligible filing"
    return result


def successor_annual(latest, latest_facts, annual, annual_facts, comparative, comparative_facts):
    """Select FY facts only when a successor's comparative YTD matches the original filing."""
    accepted = {
        "overview:revenue": "revenue",
        "us-gaap:NetIncomeLoss": "net",
        "overview:gross": "gross",
        "overview:da": "da",
        "us-gaap:OperatingIncomeLoss": "operating",
    }
    year_start = annual.period + timedelta(days=1)
    elapsed = (latest.period - year_start).days
    if not 60 <= elapsed <= 295 or abs((latest.period - comparative.period).days - 365) > 7:
        return (), ()

    def unique(facts, filing, concept, start, end):
        matches = {
            f
            for f in facts
            if f.accession == filing.accession
            and f.concept == concept
            and f.unit == "USD"
            and f.member is None
            and f.start == start
            and f.end == end
        }
        return next(iter(matches)) if len(matches) == 1 else None

    fy_starts = {
        f.start
        for f in annual_facts
        if f.concept == "overview:revenue"
        and f.start
        and f.end == annual.period
        and 350 <= (f.end - f.start).days <= 380
    }
    if len(fy_starts) != 1:
        return (), ()
    fy_start = next(iter(fy_starts))
    anchors, metrics = [], []
    for concept, metric in accepted.items():
        fy = unique(annual_facts, annual, concept, fy_start, annual.period)
        current = unique(latest_facts, latest, concept, year_start, latest.period)
        old = unique(comparative_facts, comparative, concept, fy_start, comparative.period)
        restated = unique(latest_facts, latest, concept, fy_start, comparative.period)
        if (
            all((fy, current, old, restated))
            and old.value == restated.value
            and (fy.scope == current.scope == old.scope == restated.scope)
        ):
            anchors.append(fy)
            metrics.append(metric)
    return anchors, metrics


def load_overviews(symbol, cutoffs, *, enrich=True):
    from edgar.exceptions import EdgarError

    from tradingagents.dataflows.vendors.sec_statement_resolver import FilingStatements

    try:
        current_cik = edgartools_tickers().get(ticker_key(symbol))
    except EdgarError as exc:
        raise VendorUnavailableError("EdgarTools could not read the SEC ticker index") from exc
    if current_cik is None:
        raise NoMarketDataError(symbol, symbol, "SEC ticker lookup returned no filer")
    datasets = {}
    covers, primary, profiles, industries = {}, {}, {}, {}
    statements = {}
    results = {}
    recovery_fields = {
        "CashAndCashEquivalents",
        "GrossProfitTTM",
        "OperatingIncomeTTM",
        "DepreciationAndAmortizationTTM",
        "LongTermDebt",
        "CommercialPaper",
        "ShortTermBorrowings",
        "WeightedAverageSharesTTM",
        "DilutedEPSTTM",
        "BookValue",
    }

    def parse(report, filing, key):
        xbrl = report.xbrl()
        if xbrl is None:
            return None
        resolver = FilingStatements(xbrl, filing, key[0])
        primary[key] = list(original_facts(xbrl, filing, key[0], statements=resolver))
        statements[key] = xbrl, resolver
        return xbrl

    for cutoff in cutoffs:
        for cik, issuer_cutoff in issuer_history(symbol, current_cik, cutoff):
            if cik not in datasets:
                datasets[cik] = edgartools_data(symbol, cik)
            filings, facts, reports = datasets[cik]
            latest, annual = filing_choices(filings, issuer_cutoff)
            if issuer_cutoff < cutoff:
                filings = [filing for filing in filings if filing.available < issuer_cutoff]
                facts = [fact for fact in facts if fact.filed < issuer_cutoff]
            if latest:
                break
        cover, original, profile = {}, [], {}
        if latest:
            key = (cik, latest.accession)
            if key not in covers:
                report = reports.filter(accession_number=latest.accession)[0]
                try:
                    if enrich:
                        xbrl = parse(report, latest, key)
                        if xbrl is None:
                            raise VendorUnavailableError(
                                f"EdgarTools could not read {latest.accession}"
                            )
                        try:
                            industries[key] = filing_industry(report, latest, cik)
                        except EdgarError:
                            industries[key] = {}
                        items = edgar_cover(report, cik, xbrl)
                    else:
                        items = edgar_cover(report, cik)
                    covers[key] = cover_values(items, symbol, cik, latest)
                except EdgarError as exc:
                    raise VendorUnavailableError(
                        f"EdgarTools could not read {latest.accession}"
                    ) from exc
            cover = covers[key]
            if enrich:
                original = list(primary[key])
                profile = dict(industries[key])
                if annual:
                    annual_key = (cik, annual.accession)
                    if annual_key not in profiles:
                        report = reports.filter(accession_number=annual.accession)[0]
                        try:
                            if annual_key not in primary:
                                parse(report, annual, annual_key)
                            profiles[annual_key] = filing_business(
                                report, annual, cover.get("Symbol")
                            )
                        except EdgarError:
                            profiles[annual_key] = {}
                    if annual_key != key:
                        original.extend(primary.get(annual_key, ()))
                    profile.update(profiles[annual_key])
        succession = None
        transition = issuer_transition(symbol, current_cik)
        if enrich and latest and not annual and transition:
            successor, predecessor, effective, published, proof = transition
            if (
                cik == successor
                and max(effective, published) < cutoff
                and latest.period >= effective
            ):
                if predecessor not in datasets:
                    # The predecessor is optional. A failed lookup must not
                    # hide the successor's own eligible statements.
                    with contextlib.suppress(
                        NoMarketDataError, VendorUnavailableError, FileNotFoundError
                    ):
                        datasets[predecessor] = edgartools_data(symbol, predecessor)
                old_filings, _, old_reports = datasets.get(predecessor, ([], [], None))
                _, anchor = filing_choices(old_filings, min(effective, cutoff))
                previous = [
                    f
                    for f in old_filings
                    if f.form == "10-Q"
                    and f.available < effective
                    and abs((latest.period - f.period).days - 365) <= 7
                ]
                if anchor and len(previous) == 1:
                    comparable = previous[0]
                    try:
                        for item in (anchor, comparable):
                            old_key = (predecessor, item.accession)
                            if old_key not in primary:
                                parse(
                                    old_reports.filter(accession_number=item.accession)[0],
                                    item,
                                    old_key,
                                )
                    except (EdgarError, FileNotFoundError, IndexError, VendorUnavailableError):
                        pass
                    anchors, metrics = successor_annual(
                        latest,
                        original,
                        anchor,
                        primary.get((predecessor, anchor.accession), ()),
                        comparable,
                        primary.get((predecessor, comparable.accession), ()),
                    )
                    if anchors:
                        original.extend(anchors)
                        filings = [*filings, anchor, comparable]
                        succession = {
                            "predecessor": predecessor,
                            "effective": effective.isoformat(),
                            "source": proof,
                            "comparison_filing": comparable.url,
                            "metrics": metrics,
                        }
        options = {
            "primary": original,
            "profile": profile if enrich else None,
            "semantic": enrich,
            "succession": succession,
        }
        result = overview(symbol, cutoff, filings, facts, cover, **options)
        if enrich and latest and (missing := recovery_fields - result.values.keys()):
            extra = [
                fact
                for filing in dict.fromkeys(f for f in (latest, annual) if f)
                if (parsed := statements.get((cik, filing.accession)))
                for fact in backfill_facts(
                    *parsed,
                    filing,
                    cik,
                    missing,
                    instant=filing == latest,
                    listing_member=cover.get("_listing_member")
                    if cover.get("_single_common_class") is False
                    else None,
                )
            ]
            if extra:
                result = overview(symbol, cutoff, filings, facts, cover, backfill=extra, **options)
        growth = "QuarterlyEarningsGrowthYOY"
        release = None
        if (
            enrich
            and latest
            and latest == annual
            and result.single_common_class is True
            and growth not in result.values
            and result.values.get("Currency") == "USD"
            and (annual_eps := result.values.get("DilutedEPSTTM")) is not None
        ):
            prior = [
                f
                for f in filings
                if f.form == "10-K"
                and f.available < cutoff
                and 350 <= (annual.period - f.period).days <= 380
            ]
            if len(prior) == 1:
                with contextlib.suppress(EdgarError):
                    release = q4_earnings_release(cik, annual, cutoff, prior[0].period, annual_eps)
                if release:
                    filing, url, current_eps, prior_eps = release
                    result.values[growth] = (current_eps - prior_eps) / abs(prior_eps)
                    result.sources[growth] = (
                        f"{url} (Form 8-K Item 2.02, GAAP diluted EPS in USD/share, "
                        f"quarter ended {annual.period}: {current_eps}; {prior[0].period}: {prior_eps})"
                    )
                    result.calculations[growth] = (
                        "(Current Q4 diluted EPS − prior Q4 diluted EPS) / |prior Q4 diluted EPS|"
                    )
                    result.missing.pop(growth, None)
        if release:
            filings = [*filings, release[0]]
        results[cutoff] = OverviewRun(cik, filings, facts, result)
    return results


def overview_cutoff(as_of_date: str | None) -> date:
    return date.fromisoformat(as_of_date) if as_of_date else datetime.now(NEW_YORK).date()


def load_overview(ticker: str, cutoff: date) -> Overview:
    result = load_overviews(ticker, [cutoff])[cutoff].result
    if not result.values:
        raise NoMarketDataError(ticker, ticker, f"no SEC 10-K or 10-Q before {cutoff}")
    return result


def get_fundamentals(ticker: str, as_of_date: str | None = None) -> str:
    as_of = overview_cutoff(as_of_date)
    result = load_overview(ticker, as_of + timedelta(days=1))
    return json.dumps({"AsOf": as_of.isoformat(), **result.values, "Sources": result.sources})
