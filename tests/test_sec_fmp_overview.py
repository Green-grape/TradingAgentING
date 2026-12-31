import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from threading import Barrier, Event

import pytest
import requests
from langchain_core.messages import AIMessage
from langgraph.prebuilt import ToolNode

from tradingagents.agents.analysts.fundamentals_analyst import TOOLS
from tradingagents.dataflows.config import run_config
from tradingagents.dataflows.fmp import overview as fmp
from tradingagents.dataflows.router import route_to_vendor
from tradingagents.dataflows.vendors import sec_fmp_overview, sec_overview


def _response(payload, status=200, **headers):
    response = requests.Response()
    response.status_code = status
    response.headers.update(headers)
    response._content = json.dumps(payload).encode()
    return response


@pytest.fixture(autouse=True)
def isolate_client(monkeypatch):
    monkeypatch.setattr(fmp, "sleep", lambda _: None)
    monkeypatch.setenv("FMP_API_KEY", "test-key")
    sec_fmp_overview._market_client.cache_clear()
    yield
    sec_fmp_overview._market_client.cache_clear()


@pytest.mark.parametrize(
    "symbol, fiscal_end, filing_date, eps, share_class, month",
    [
        ("AAPL", "2025-09-27", "2025-10-31", 5, None, "September"),
        ("BRK-A", "2025-12-31", "2026-03-02", 5, "A", "December"),
        ("RIVN", "2025-12-31", "2026-02-12", -5, None, "December"),
        ("ORCL", "2025-05-31", "2025-06-18", 5, None, "May"),
    ],
)
def test_hybrid_uses_sec_fiscal_periods_and_dated_fmp_valuations(
    monkeypatch, symbol, fiscal_end, filing_date, eps, share_class, month
):
    period, filed = date.fromisoformat(fiscal_end), date.fromisoformat(filing_date)
    start, cutoff = period - timedelta(days=364), filed + timedelta(days=1)
    url = "https://www.sec.gov/Archives/edgar/data/1/0001/annual.htm"
    filings = [
        sec_overview.Filing("known", period, filed, None, "10-K", url),
        sec_overview.Filing("future", period, cutoff, None, "10-K/A", url + "?future"),
    ]
    facts = []
    for tag, value in {
        "Revenues": 500,
        "GrossProfit": 200,
        "OperatingIncomeLoss": 50,
        "NetIncomeLoss": eps * 10,
        "DepreciationAndAmortization": 10,
        "EarningsPerShareBasic": eps,
        "EarningsPerShareDiluted": eps,
        "CommonStockDividendsPerShareDeclared": 2,
    }.items():
        unit = "USD/shares" if "PerShare" in tag else "USD"
        facts.append(
            sec_overview.Fact("us-gaap:" + tag, unit, start, period, filed, "known", value)
        )
    for tag, value in {
        "Assets": 500,
        "StockholdersEquity": 200,
        "LongTermDebt": 100,
        "ShortTermBorrowings": 20,
        "CashAndCashEquivalentsAtCarryingValue": 80,
    }.items():
        facts.append(
            sec_overview.Fact("us-gaap:" + tag, "USD", None, period, filed, "known", value)
        )
    facts.append(sec_overview.Fact("us-gaap:Revenues", "USD", start, period, cutoff, "future", 999))
    cover = {
        "Symbol": symbol,
        "Exchange": "NYSE",
        "Name": "Test issuer",
        "SharesOutstanding": 10,
        "_share_class": share_class,
        "_share_date": filed,
    }

    def load(ticker, dates):
        assert ticker == symbol and dates == [cutoff]
        sec = sec_overview.overview(ticker, cutoff, filings, facts, cover)
        return {cutoff: sec_overview.OverviewRun(1, filings, facts, sec)}

    monkeypatch.setattr(sec_overview, "load_overviews", load)

    def quote(url, **options):
        endpoint = url.removeprefix(fmp._BASE_URL)
        if endpoint == fmp._PRICES:
            assert options["params"]["to"] == filed.isoformat()
            return _response(
                [
                    {"date": filed.isoformat(), "adjClose": 100},
                    {"date": cutoff.isoformat(), "adjClose": 1000},
                ]
            )
        if endpoint == fmp._CAP:
            return _response(
                [
                    {"date": filed.isoformat(), "marketCap": 1000, "RevenueTTM": 9},
                    {"date": cutoff.isoformat(), "marketCap": 5000},
                ]
            )
        return _response([])

    monkeypatch.setattr(fmp, "get_scrubbed", quote)
    result = json.loads(
        sec_fmp_overview.get_fundamentals(symbol, filed.isoformat(), price_date=filed.isoformat())
    )
    assert result["AsOf"] == filed.isoformat()
    assert result["FiscalYearEnd"] == month
    assert result["LatestQuarter"] == fiscal_end
    assert result["PriceDate"] == filed.isoformat()
    assert result["MarketCapitalization"] == 1000
    assert result["RevenueTTM"] == 500
    assert result["GrossProfitTTM"] == 200
    assert result["NetIncomeTTM"] == eps * 10
    assert result["DilutedEPSTTM"] == eps
    assert result["NetDebt"] == 40
    if share_class:
        assert "DividendYield" in result["MissingFields"]
    else:
        assert result["DividendYield"] == 0.02
    assert result["OperatingMarginTTM"] == 0.1
    assert result["ReturnOnAssetsTTM"] == eps * 10 / 500
    assert url in result["Sources"]["RevenueTTM"]
    assert "RevenueTTM" not in result["Calculations"]
    assert "?future" not in result["Sources"]["RevenueTTM"]
    assert "Beta" in result["MissingFields"]
    if not share_class:
        assert result["BookValue"] == 20
        assert result["PriceToBookRatio"] == 5
        assert result["EnterpriseValue"] == 1040
        assert result["EVToEBITDA"] == 1040 / 60
        assert result["Calculations"]["EVToEBITDA"] == "EnterpriseValue / positive EBITDA"
        assert url in result["Sources"]["EVToEBITDA"]
    else:
        assert "PriceToBookRatio" not in result
        assert "share class" in result["MissingFields"]["EVToEBITDA"]
    if eps > 0 and not share_class:
        assert result["TrailingPE"] == 20
    else:
        assert "TrailingPE" not in result


@pytest.fixture
def stub_sec(monkeypatch):
    sec = sec_overview.Overview(
        {"Name": "Example", "Symbol": "AAPL", "Exchange": "NASDAQ", "RevenueTTM": 120},
        {"Name": "SEC", "Symbol": "SEC", "Exchange": "SEC", "RevenueTTM": "SEC"},
    )
    monkeypatch.setattr(sec_fmp_overview, "load_overview", lambda *_: sec)
    return sec


def test_missing_key_serves_sec_and_explains_missing_fields(monkeypatch, stub_sec):
    monkeypatch.delenv("FMP_API_KEY")
    result = json.loads(sec_fmp_overview.get_fundamentals("AAPL", "2025-06-30"))
    assert result["RevenueTTM"] == 120
    assert result["MarketDataStatus"] == {
        "FMP": "missing FMP_API_KEY",
        "Sharadar": "missing SHARADAR_API_KEY",
    }
    assert result["MissingFields"]["MarketCapitalization"] == "missing FMP_API_KEY"
    assert "Sector" not in result
    assert "ForwardEPS" in result["MissingFields"]


def test_merge_protects_sec_and_allows_only_owned_fields(monkeypatch, stub_sec):
    stub_sec.values["DividendYield"] = 0.01
    stub_sec.sources["DividendYield"] = "SEC yield source"
    market = fmp.MarketOverview(
        values={"DividendYield": 2, "RevenueTTM": 0, "EPS": 777, "MarketCapitalization": 1000},
        sources={
            "DividendYield": "FMP yield",
            "RevenueTTM": "FMP",
            "EPS": "FMP",
            "MarketCapitalization": "FMP cap",
        },
        calculations={"DividendYield": "FMP formula"},
    )
    monkeypatch.setattr(sec_fmp_overview, "market_overview", lambda *_, **__: market)
    result = json.loads(sec_fmp_overview.get_fundamentals("AAPL", "2025-06-30"))
    assert result["DividendYield"] == 0.01
    assert result["Sources"]["DividendYield"] == "SEC yield source"
    assert "DividendYield" not in result["Calculations"]
    assert "EPS" not in result
    assert result["RevenueTTM"] == 120
    assert result["MarketCapitalization"] == 1000


def test_partial_failures_leave_sec_and_successful_endpoints_and_retry(monkeypatch, stub_sec):
    calls = []

    def fetch(url, **_):
        endpoint = url.removeprefix(fmp._BASE_URL)
        calls.append(endpoint)
        if endpoint == fmp._PRICES:
            return _response([{"date": "2025-06-27", "adjClose": 100}])
        if endpoint == fmp._CAP:
            if calls.count(endpoint) <= 2:
                raise requests.Timeout()
            return _response([{"date": "2025-06-27", "marketCap": 200}])
        if endpoint == fmp._PIT:
            return _response({}, 402)
        if endpoint == fmp._GRADES:
            return _response({}, 429, **{"Retry-After": "60"})
        return _response([])

    monkeypatch.setattr(fmp, "get_scrubbed", fetch)
    first = json.loads(sec_fmp_overview.get_fundamentals("AAPL", "2025-06-30"))
    assert first["RevenueTTM"] == 120
    assert first["PreviousClose"] == 100
    assert "MarketCapitalization" not in first
    assert first["MarketDataStatus"][fmp._CAP] == "Timeout"
    assert first["MarketDataStatus"][fmp._GRADES] == "HTTP 429"
    assert first["MarketDataStatus"][fmp._PIT] == "HTTP 402"
    second = json.loads(sec_fmp_overview.get_fundamentals("AAPL", "2025-06-30"))
    assert second["MarketCapitalization"] == 200
    assert calls.count(fmp._CAP) == 3
    assert calls.count(fmp._PRICES) == calls.count(fmp._PIT) == 1


def test_concurrent_calls_share_response_for_the_same_request(monkeypatch):
    rendezvous = Barrier(3)
    requested = Event()
    release = Event()
    calls = []

    def fetch(*_, **options):
        calls.append(options["params"]["symbol"])
        requested.set()
        assert release.wait(5)
        return _response([{"date": "2025-06-27", "marketCap": 200}])

    def read():
        rendezvous.wait(timeout=5)
        return client.fetch(fmp._CAP, "AAPL")

    client = fmp.MarketClient("test-key")
    monkeypatch.setattr(fmp, "get_scrubbed", fetch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(read) for _ in range(2)]
        rendezvous.wait(timeout=5)
        assert requested.wait(5)
        release.set()
        assert futures[0].result(timeout=5) == futures[1].result(timeout=5)
    assert calls == ["AAPL"]


def test_analyst_toolnode_keeps_state_injection_and_default_vendor(monkeypatch, stub_sec):
    monkeypatch.delenv("FMP_API_KEY")
    node = ToolNode(list(TOOLS))
    state = {
        "company_of_interest": "AAPL",
        "trade_date": "2025-06-30",
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_fundamentals",
                        "args": {"curr_date": "2026-01-01"},
                        "id": "fundamentals-call",
                    }
                ],
            )
        ],
    }
    # The compiled graph supplies the LangGraph runtime the tool node uses.
    from langgraph.graph import START, StateGraph
    from typing_extensions import TypedDict

    class State(TypedDict):
        messages: list
        company_of_interest: str
        trade_date: str

    graph = StateGraph(State)
    graph.add_node("tools", node)
    graph.add_edge(START, "tools")
    with run_config({}):
        result = json.loads(graph.compile().invoke(state)["messages"][-1].content)
    assert result["AsOf"] == state["trade_date"]
    assert result["Symbol"] == "AAPL"
    assert result["RevenueTTM"] == 120


def test_non_sec_ticker_reports_project_no_data_status(monkeypatch):
    monkeypatch.setattr(sec_overview, "edgartools_tickers", dict)
    with run_config({}):
        result = route_to_vendor("get_fundamentals", "NO-SEC-FILER", "2025-06-30")
    assert result.startswith("NO_DATA_AVAILABLE:")
    assert "SEC ticker lookup returned no filer" in result
