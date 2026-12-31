import json
from datetime import date, datetime, timedelta

import pytest

from tradingagents.dataflows.vendors import sec_fmp_overview, sec_overview, sharadar_backfill
from tradingagents.dataflows.vendors.overview_validation import classify, not_applicable

DAY = date(2025, 12, 31)
SESSION = "2025-12-30"
VALUES = {
    "Symbol": "BRK-B",
    "Exchange": "NYSE",
    "CIK": "0001067983",
    "Currency": "USD",
    "GrossProfitTTM": 0,
    "TrailingPE": 42,
    "ForwardPE": 8,
    "EBITDA": float("nan"),
}
TICKER = {
    "table": "stocks",
    "ticker": "BRK.B",
    "category": "Domestic Common Stock Primary Class",
    "permaticker": "196523",
    "currency": "USD",
    "sector": "Financials",
    "firstpricedate": "1997-12-31",
    "firstadded": "2015-04-14",
    "lastupdated": SESSION,
    "relatedtickers": "BRK.A",
    "secfilings": "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0001067983",
}
FILING = sec_overview.Filing(
    "q",
    date(2025, 9, 30),
    date.fromisoformat(SESSION),
    datetime.fromisoformat(SESSION + "T20:00:00+00:00"),
    "10-Q",
    "SEC",
)


@pytest.fixture
def provider(monkeypatch):
    rows = {
        "tickers": [TICKER.copy()],
        "daily": [
            {"ticker": "BRK.B", "date": str(DAY), "pe": 15, "ev": 500},
            {"ticker": "BRK.B", "date": SESSION, "pe": 12, "ev": 600, "lastupdated": SESSION},
        ],
        "ART": [
            {"datekey": str(DAY), "ebitda": 1, "revenue": 1, "divyield": 0.04},
            {
                "datekey": SESSION,
                "ebitda": 100_000_000,
                "revenue": 300_000_000,
                "divyield": 0,
                "lastupdated": SESSION,
            },
        ],
        "ARQ": [{"date": SESSION, "debtc": 0, "lastupdated": SESSION}],
        "stocks": [],
    }

    def read(key, table, ticker, *, start=None, end=None, dimension=None):
        assert ticker == "BRK.B"
        if table != "tickers":
            assert str(end) == SESSION
        records = rows[dimension or table]
        if isinstance(records, str):
            raise sharadar_backfill.SharadarUnavailable(records)
        if dimension:
            return [
                {"ticker": ticker, "dimension": dimension, "reportperiod": "2025-09-30", **row}
                for row in records
            ]
        return records

    monkeypatch.setattr(sharadar_backfill, "_read", read)
    monkeypatch.delenv("SHARADAR_TICKERS_ARCHIVE", raising=False)
    return rows


def test_routed_backfill_admits_only_eligible_definition_and_preserves_values(
    provider, monkeypatch
):
    sec = sec_overview.Overview(VALUES, dict.fromkeys(VALUES, "SEC"), latest_filing=FILING)
    monkeypatch.setenv("SHARADAR_API_KEY", "key")
    monkeypatch.delenv("FMP_API_KEY", raising=False)
    monkeypatch.setattr(sec_fmp_overview, "load_overview", lambda *_: sec)
    monkeypatch.setattr(
        sec_fmp_overview.sharadar_overview,
        "overview",
        lambda *_, **__: sharadar_backfill.MarketOverview(),
    )
    row = json.loads(sec_fmp_overview.get_fundamentals("BRK-B", str(DAY - timedelta(days=1))))
    assert row["Sector"] == "Financial Services"
    assert row["GrossProfitTTM"] == 0 and row["Sources"]["GrossProfitTTM"] == "SEC"
    assert row["TrailingPE"] == 42 and row["ForwardPE"] == 8
    for name in (
        "PERatio",
        "EBITDA",
        "EVToRevenue",
        "DividendYield",
        "ShortTermBorrowings",
        "CommercialPaper",
    ):
        assert name not in row
        assert classify(row["MissingFields"][name]) == "definition_mismatch"
    result = sharadar_backfill.overview("key", "BRK-B", DAY, VALUES, filing=FILING, audit=True)
    assert result.evidence["PERatio"][0] == 12
    assert result.evidence["EVToRevenue"][0] == 2
    assert result.evidence["DividendYield"][0] == result.evidence["ShortTermBorrowings"][0] == 0
    assert result.evidence["EBITDA"][1].filing_date == SESSION


@pytest.mark.parametrize(
    "outcome,expected",
    [("HTTP 403", "permission"), ("HTTP 401", "authentication"), ([], "missing_data")],
)
def test_access_errors_are_distinct_from_empty_observations(provider, outcome, expected):
    provider["ART"] = outcome
    result = sharadar_backfill.overview("key", "BRK-B", DAY, VALUES, filing=FILING)
    assert result.evidence["EBITDA"][1].validation_status == expected


def test_later_revision_belongs_in_audit_only(provider):
    provider["tickers"][0]["lastupdated"] = str(DAY)
    provider["ART"][1]["lastupdated"] = "2026-01-01"
    result = sharadar_backfill.overview("key", "BRK-B", DAY, VALUES, filing=FILING)
    assert "Sector" not in result.values
    assert result.evidence["EBITDA"][1].validation_status == "pit_unverified"
    assert result.evidence["EBITDA"][0] == 100_000_000


@pytest.mark.parametrize(
    "field,replacement",
    [
        ("ticker", "BRK.A"),
        ("secfilings", "https://www.sec.gov/cgi-bin/browse-edgar?CIK=117"),
        ("firstpricedate", str(DAY)),
    ],
)
def test_never_uses_related_class_recycled_ticker_or_future_listing(provider, field, replacement):
    provider["tickers"][0][field] = replacement
    result = sharadar_backfill.overview("key", "BRK-B", DAY, VALUES, filing=FILING)
    assert not result.values
    assert classify(result.missing["Sector"]) == "mapping_failed"


def test_prior_vintage_and_structural_na(provider, tmp_path, monkeypatch):
    archive = tmp_path / "tickers.json"
    archive.write_text(
        json.dumps(
            {
                SESSION: [TICKER],
                str(DAY): [{**TICKER, "lastupdated": str(DAY), "sector": "Energy"}],
            }
        )
    )
    monkeypatch.setenv("SHARADAR_TICKERS_ARCHIVE", str(archive))
    provider["ART"] = []
    result = sharadar_backfill.overview("key", "BRK-B", DAY, VALUES, filing=FILING)
    assert result.values["Sector"] == "Financial Services"
    assert "captured " + SESSION in result.sources["Sector"]
    insurance = not_applicable(sec_overview.Overview({"EBITDA": 12}, {}, sic="6331"))
    assert "EVToEBITDA" in insurance and "EBITDA" not in insurance
    assert not not_applicable(sec_overview.Overview({}, {}, sic="6798"))


def test_successor_annual_requires_same_comparative_and_excludes_share_metrics():
    annual = FILING._replace(accession="fy", period=date(2024, 12, 31))
    comparable = FILING._replace(accession="prior", period=date(2024, 9, 30))
    start = date(2024, 1, 1)

    def fact(filing, starts, value, concept="overview:revenue", end=None):
        return sec_overview.Fact(
            concept,
            "USD",
            starts,
            end or filing.period,
            filing.filed,
            filing.accession,
            value,
            scope="total",
        )

    fy = fact(annual, start, 600)
    current = fact(FILING, date(2025, 1, 1), 450)
    prior = fact(comparable, start, 415)
    restated = fact(FILING, start, 415, end=comparable.period)
    assert sec_overview.successor_annual(
        FILING, [current, restated], annual, [fy], comparable, [prior]
    ) == ([fy], ["revenue"])
    assert sec_overview.successor_annual(
        FILING, [current, restated._replace(value=414)], annual, [fy], comparable, [prior]
    ) == ([], [])
