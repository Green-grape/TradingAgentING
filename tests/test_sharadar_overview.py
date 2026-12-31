import json
from datetime import date, timedelta
from functools import wraps
from urllib.parse import parse_qs, urlparse

import pytest
import requests

from tradingagents.dataflows.vendors import sec_fmp_overview, sec_overview, sharadar_overview

CUTOFF = date(2025, 12, 31)
SESSION = "2025-12-30"
SEC = "https://www.sec.gov/Archives/edgar/data/1/000000000125000001/test.htm"


@pytest.fixture
def inputs(monkeypatch):
    values = {
        "Symbol": "TEST",
        "Exchange": "NYSE",
        "Currency": "USD",
        "LatestQuarter": "2025-12-27",
        "DilutedEPSTTM": 4,
        "SharesOutstanding": 100,
        "RevenueTTM": 1000,
        "StockholdersEquity": 400,
        "TotalAssets": 1500,
        "OperatingIncomeTTM": 120,
        "DepreciationAndAmortizationTTM": 30,
    }
    basis = (date(2024, 12, 29), date(2025, 12, 29))
    filing = sec_overview.Filing("original", date(2025, 12, 27), basis[1], None, "10-K", SEC)
    sec = sec_overview.Overview(
        values,
        dict.fromkeys(values, SEC),
        net_debt=(50, SEC),
        sic="3600",
        single_common_class=True,
        share_count_date=date(2025, 12, 27),
        common_share_counts={"TEST": 100},
        per_share_basis={"diluted": basis},
        latest_filing=filing,
    )
    records = {
        "actions": [
            {"date": d, "action": "dividend", "value": 0.50, "contraticker": "N/A"}
            for d in (
                "2024-12-12",
                "2025-03-12",
                "2025-06-12",
                "2025-09-12",
                "2025-12-12",
                "2025-12-31",
            )
        ],
        "stocks": [
            {"date": d, "closeunadj": 20, "close": 20}
            for d in ("2025-03-12", "2025-06-12", "2025-09-12", "2025-12-12", SESSION, "2025-12-31")
        ],
        "fundamentals": [
            {
                "date": "2025-12-29",
                "reportperiod": "2025-12-27",
                "dimension": "ART",
                "assets": "1500",
                "equity": "400",
                "revenue": "1000",
                "opinc": "120",
                "depamor": "30",
                "ebitda": "150",
            }
        ],
    }
    calls = []

    def request(url, *, params, **_):
        table = url.rsplit("/", 1)[1]
        calls.append((table, params))
        assert params["to"] <= CUTOFF
        response = requests.Response()
        if isinstance(records[table], int):
            response.status_code = records[table]
        else:
            response.status_code = 200
            rows = [{"ticker": "TEST", **row} for row in records[table]]
            response._content = json.dumps({"count": len(rows), "data": rows}).encode()
        return response

    monkeypatch.delenv("FMP_API_KEY", raising=False)
    monkeypatch.setenv("SHARADAR_API_KEY", "demo")
    monkeypatch.setattr(sec_fmp_overview, "load_overview", lambda *_: sec)
    monkeypatch.setattr(sharadar_overview, "get_scrubbed", request)
    monkeypatch.setattr(
        sec_fmp_overview.sharadar_backfill,
        "load_pit_snapshot",
        lambda *_, **__: sec_fmp_overview.sharadar_backfill.PITSnapshot(
            {"verified": True}, {}, {}, {}, {}
        ),
    )
    original_fallback = sharadar_overview.overview

    @wraps(original_fallback)
    def legacy_modes(*args, **kwargs):
        kwargs.pop("require_vintage", None)
        return original_fallback(*args, **kwargs)

    monkeypatch.setattr(sharadar_overview, "overview", legacy_modes)
    sharadar_overview._request.cache_clear()
    yield sec, records, calls
    sharadar_overview._request.cache_clear()


def invoke():
    return json.loads(sec_fmp_overview.get_fundamentals("TEST", (CUTOFF - timedelta(days=1)).isoformat()))


def test_sharadar_fills_dated_dividends_and_sec_reconciled_valuations(inputs):
    _, _, calls = inputs
    result = invoke()
    assert result["ExDividendDate"] == "2025-12-12"
    assert result["DividendYield"] == 0.1
    assert result["EBITDA"] == 150
    assert result["PERatio"] == 5
    assert result["EnterpriseValue"] == 2050
    assert result["EVToEBITDA"] == 2050 / 150
    assert "DividendPerShare" in result["MissingFields"]
    assert "DividendDate" in result["MissingFields"]
    assert "declara" in result["MissingFields"]["DividendPerShare"]
    assert "payment" in result["MissingFields"]["DividendDate"]
    assert "demo" not in result["Sources"]["DividendYield"]
    assert "2025-12-31=" not in result["Sources"]["DividendYield"]
    assert SEC in result["Sources"]["EBITDA"]
    for endpoint, params in calls:
        if endpoint == "fundamentals":
            assert params["dimension"] == "ART" and params["from"] == params["to"]
    invoke()
    assert len(calls) == 3
    assert parse_qs(urlparse(result["Sources"]["ExDividendDate"].split()[1]).query)["to"] == [
        SESSION
    ]


@pytest.mark.parametrize(
    "key,value",
    [
        ("date", "2025-12-31"),
        ("reportperiod", "2025-09-27"),
        ("dimension", "MRT"),
        ("ebitda", 151),
        ("depamor", 31),
        ("opinc", 121),
        ("ebitda", 0),
    ],
)
def test_sharadar_blocks_unmatched_fundamentals(inputs, key, value):
    _, records, _ = inputs
    records["fundamentals"][0][key] = value
    payload = invoke()
    assert "EBITDA" not in payload
    assert "EVToEBITDA" not in payload
    assert payload["EVToRevenue"] == 2.05


@pytest.mark.parametrize("mode", ["split", "backadjusted", "unsupported", "failed_prices"])
def test_sharadar_blocks_unproven_yield_but_keeps_eligible_ex_date(inputs, mode):
    _, data, _ = inputs
    if mode == "split":
        data["actions"].append({"date": "2025-06-02", "action": "split", "value": 2})
    elif mode == "backadjusted":
        data["stocks"][1]["close"] = 10
    elif mode == "unsupported":
        data["fundamentals"] = 403
        data["stocks"] = 429
    else:
        data["stocks"] = 504
    output = invoke()
    assert "DividendYield" in output["MissingFields"]
    assert output["ExDividendDate"] == "2025-12-12"
    assert output["RevenueTTM"] == 1000


def test_sharadar_preserves_fmp_values_and_rejects_disagreeing_price(inputs, monkeypatch):
    _, _, _ = inputs
    monkeypatch.setenv("FMP_API_KEY", "demo")
    monkeypatch.setattr(
        sec_fmp_overview,
        "market_overview",
        lambda *_, **__: sharadar_overview.MarketOverview(
            values={"DividendYield": 0.04, "PreviousClose": 20.1, "PriceDate": SESSION},
            sources={"DividendYield": "FMP", "PreviousClose": "FMP", "PriceDate": "FMP"},
        ),
    )
    result = invoke()
    assert result["DividendYield"] == 0.04
    assert result["Sources"]["DividendYield"] == "FMP"
    assert "PERatio" in result["MissingFields"]
    assert result["PreviousClose"] == 20.1
    assert result["ExDividendDate"] == "2025-12-12"


def test_sharadar_only_substitutes_dividend_amount_with_fmp_declaration(inputs, monkeypatch):
    sec, data, _ = inputs
    sec.fiscal_ttm = (date(2025, 1, 1), date(2025, 12, 27))
    declarations = [
        {
            "symbol": "TEST",
            "date": row["date"],
            "declarationDate": row["date"][:8] + "01",
            "frequency": "Quarterly",
            "dividend": None if row["date"] == "2025-03-12" else 0.50,
        }
        for row in data["actions"]
        if row["date"] != CUTOFF.isoformat()
    ]
    monkeypatch.setenv("FMP_API_KEY", "demo")
    monkeypatch.setattr(
        sec_fmp_overview,
        "market_overview",
        lambda *_, **__: sharadar_overview.MarketOverview(dividend_events=declarations),
    )
    result = invoke()
    assert result["DividendPerShare"] == 2
    assert "decl 2025-03-01/ex 2025-03-12" in result["Sources"]["DividendPerShare"]
    assert SEC in result["Sources"]["DividendPerShare"]
    assert "DividendDate" in result["MissingFields"]


def test_sharadar_accepts_complete_quarterly_cash_cycle_with_variable_gaps():
    amounts = {
        (date.fromisoformat(day), "dividend"): amount
        for day, amount in (
            ("2024-12-13", 0.2075),
            ("2025-03-21", 0.235),
            ("2025-05-09", 0.235),
            ("2025-08-15", 0.235),
            ("2025-12-12", 0.235),
        )
    }
    prices = {day: {"close": 100, "closeunadj": 100} for day, _ in amounts}
    events = sharadar_overview._cash_cycle(amounts, prices, date(2025, 1, 1), date(2025, 12, 30))
    assert len(events) == 4
    assert sum(amount for _, amount in events) == 0.94


def test_strict_mode_retains_only_independently_recreated_financial_fields(inputs, monkeypatch):
    sec, _, calls = inputs
    # Exercise the original implementation instead of the legacy replay fixture wrapper.
    original = sharadar_overview.overview.__wrapped__
    monkeypatch.setattr(sharadar_overview, "overview", original)
    result = original("demo", "TEST", CUTOFF, sec, sec.values, sec.sources, require_vintage=True)
    assert result.values == {"EBITDA": 150}
    assert "publication vintage unavailable" in result.missing["ExDividendDate"]
    assert [table for table, _ in calls] == ["fundamentals"]
