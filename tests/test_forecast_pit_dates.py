from datetime import UTC, datetime
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import ToolNode

from cli import prompts
from tradingagents.agents import tools
from tradingagents.agents.context import get_forecast_context_from_state
from tradingagents.agents.state import AgentState
from tradingagents.dataflows.vendors import sec_earnings, sec_edgar
from tradingagents.dataflows.vendors.alpha_vantage import news as av_news
from tradingagents.forecast import resolve_forecast_dates
from tradingagents.graph.propagation import Propagator


@pytest.mark.parametrize(
    ("trade", "cutoff", "entry", "exit_day"),
    [
        ("2026-07-22", "2026-07-22", "2026-07-23", "2026-07-30"),
        ("2026-07-10", "2026-07-12", "2026-07-13", "2026-07-20"),
        ("2026-06-30", "2026-06-30", "2026-07-01", "2026-07-09"),
        ("2026-07-02", "2026-07-05", "2026-07-06", "2026-07-13"),
    ],
)
def test_cli_graph_schedule_uses_exchange_sessions_and_ny_calendar_days(trade, cutoff, entry, exit_day):
    state = Propagator().create_initial_state("TSLA", trade, forecast_horizon=5)
    assert state["trade_date"] == state["market_data_end_date"] == trade
    assert (state["information_cutoff_date"], state["entry_date"], state["exit_date"]) == (
        cutoff, entry, exit_day,
    )
    prompt = get_forecast_context_from_state(state)
    assert f"Information cutoff: {cutoff} (inclusive, America/New_York)" in prompt
    assert f"Entry: {entry} at the adjusted open" in prompt
    assert f"Exit: {exit_day} at the adjusted open" in prompt


def test_cli_uses_new_york_today_to_validate_user_dates(monkeypatch):
    monkeypatch.setattr(prompts, "get_current_date", lambda: "2026-07-22")
    assert prompts.parse_analysis_date("2026-07-22") == "2026-07-22"
    with pytest.raises(ValueError, match="future"):
        prompts.parse_analysis_date("2026-07-23")


def test_live_schedule_excludes_the_incomplete_session():
    schedule = resolve_forecast_dates(
        "AMZN", "2026-07-10", 5, now=datetime(2026, 7, 10, 18, tzinfo=UTC),
    )
    assert schedule.market_data_end_date == "2026-07-09"
    assert schedule.information_cutoff_date == "2026-07-12"


def test_toolnode_uses_separate_bounds_for_news_and_prices(monkeypatch):
    state = Propagator().create_initial_state("AMZN", "2026-07-10")
    route = Mock(return_value="evidence")
    monkeypatch.setattr(tools, "route_to_vendor", route)

    for tool, end in ((tools.get_news, "2026-07-12"), (tools.get_stock_data, "2026-07-10")):
        state["messages"] = [AIMessage(content="", tool_calls=[{
            "id": "date_test", "name": tool.name,
            "args": {"start_date": "2026-07-09", "end_date": "2026-07-13"},
        }])]
        graph = StateGraph(AgentState)
        graph.add_node("tools", ToolNode([tool]))
        graph.add_edge(START, "tools")
        graph.compile().invoke(state)
        route.assert_called_with(tool.name, "AMZN", "2026-07-09", end)

    tools.get_fundamentals.func("AMZN", "2026-07-13", state=state)
    route.assert_called_with("get_fundamentals", "AMZN", "2026-07-12", price_date="2026-07-10")


@pytest.mark.parametrize("global_news", [False, True])
def test_alpha_vantage_news_filters_the_response_at_ny_midnight(monkeypatch, global_news):
    fetch = Mock(return_value={"feed": [
        {"time_published": "20260713T035959", "title": "Sunday ET"},
        {"time_published": "20260713T040000", "title": "Entry day ET"},
        {"title": "Unverifiable"},
    ]})
    monkeypatch.setattr(av_news, "_make_api_request", fetch)
    if global_news:
        result = av_news.get_global_news("2026-07-12", look_back_days=2)
    else:
        result = av_news.get_news("AMZN", "2026-07-10", "2026-07-12")

    assert fetch.call_args.args[1]["time_from"] == "20260710T0400"
    assert fetch.call_args.args[1]["time_to"] == "20260713T0400"
    assert [article["title"] for article in result["feed"]] == ["Sunday ET"]
    assert result["undated_items_excluded"] == 1


def test_tsla_uses_july_22_release_and_waits_for_public_10q(monkeypatch):
    # Accession, acceptance and public filing dates are from SEC submissions.
    fields = ("form", "items", "filingDate", "acceptanceDateTime", "accessionNumber", "reportDate")
    rows = [
        ("8-K", "2.02", "2026-07-02", "2026-07-02T13:01:26Z", "0001628280-26-046717", "2026-07-02"),
        ("8-K", "2.02", "2026-07-22", "2026-07-22T20:35:52Z", "0001628280-26-049213", "2026-07-22"),
        ("10-Q", "", "2026-07-23", "2026-07-23T01:02:31Z", "0001628280-26-049270", "2026-06-30"),
    ]
    recent = dict(zip(fields, zip(*rows, strict=True), strict=True))
    recent["primaryDocument"] = ["release.htm", "release2.htm", "quarterly.htm"]
    monkeypatch.setattr(sec_earnings, "cik_for", lambda _: "0001318605")
    monkeypatch.setattr(sec_earnings, "_cached_json", lambda *_: {"filings": {"recent": recent}})
    monkeypatch.setattr(sec_earnings, "_earnings_exhibits", lambda *_: ["Q2 exhibit content"])
    cutoff = Propagator().create_initial_state("TSLA", "2026-07-22")["information_cutoff_date"]
    evidence = sec_earnings.get_sec_earnings("TSLA", cutoff)
    assert "Q2 exhibit content" in evidence
    assert "000162828026049213" in evidence
    assert "000162828026046717" not in evidence

    facts = {"Revenues": {"units": {"USD": [
        {"end": "2026-03-31", "start": "2026-01-01", "filed": "2026-04-23", "val": 100},
        {"end": "2026-06-30", "start": "2026-04-01", "filed": "2026-07-23", "val": 200},
        {"end": "2026-03-31", "start": "2026-01-01", "filed": "2026-10-22", "val": 999},
    ]}}}
    values, _ = sec_edgar._as_of(facts, ("Revenues",), cutoff, ((70, 110),))
    assert values == {("2026-03-31", 0): 100}
