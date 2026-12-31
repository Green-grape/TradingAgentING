import csv
import json
from unittest.mock import MagicMock

import pandas as pd
import pytest

from tradingagents.weight_backtest import simulate


def prices(opens, closes):
    return pd.DataFrame({"Open": opens, "Close": closes}, index=pd.to_datetime([
        "2026-01-05", "2026-01-09", "2026-01-12", "2026-01-16", "2026-01-20"]))


def test_next_open_and_short_position():
    data = prices([100, 110, 120, 100, 90], [100, 110, 125, 90, 80])
    calls = []
    def decide(day, cash, shares, price, value):
        calls.append((day, cash, shares, price, value))
        return {"weight": -0.5 if len(calls) == 1 else 0, "reason": "test"}
    rows, final, last = simulate(data, "2026-01-05", "2026-01-20", 10000, decide, every=1)
    assert rows[0]["action"] == "initial cash"
    assert rows[0]["trade_quantity"] == 0
    assert calls[0] == ("2026-01-05", 10000, 0, 100, 10000)
    assert rows[1]["date"] == "2026-01-09"
    assert rows[1]["action"] == "sell"
    assert rows[1]["price"] == 110
    assert rows[1]["shares"] == pytest.approx(-5000 / 110)
    assert rows[1]["cash"] == 15000
    assert calls[1] == ("2026-01-09", 15000, rows[1]["shares"], 110, 10000)
    assert rows[2]["date"] == "2026-01-12"
    assert rows[2]["shares"] == 0
    assert rows[1]["forecast_exit_date"] == rows[2]["date"] == "2026-01-12"
    assert rows[1]["realized_return"] == pytest.approx(120 / 110 - 1)
    assert final == pytest.approx(15000 - 5000 / 110 * 120)
    assert last == "2026-01-20"


@pytest.mark.parametrize(("weight", "action"), [(0, "hold"), (0.5, "buy")])
def test_first_decision_can_stay_in_cash_or_buy(weight, action):
    data = prices([100, 110, 120, 100, 90], [100, 110, 125, 90, 80]).iloc[1:4]
    rows, _, _ = simulate(
        data, "2026-01-09", "2026-01-16", 10000,
        lambda *args: {"weight": weight, "reason": "test"},
        every=1,
    )
    assert len(rows) == 2  # Only the first decision has a complete forecast window.
    assert rows[1]["decision_date"] == "2026-01-09"
    assert rows[1]["date"] == "2026-01-12"
    assert rows[1]["action"] == action
    assert rows[1]["shares"] == pytest.approx(10000 * weight / 120)
    assert rows[1]["cash"] == 10000 * (1 - weight)


def test_invalid_weight_and_missing_open():
    data = prices([100, 110, 120, 100, 90], [100, 110, 125, 90, 80])
    with pytest.raises(ValueError):
        simulate(data, "2026-01-05", "2026-01-20", 10000, lambda *args: {"weight": -1.1, "reason": "bad"}, every=1)
    data.iloc[2, 0] = float("nan")
    with pytest.raises(ValueError):
        simulate(data, "2026-01-05", "2026-01-20", 10000, lambda *args: {"weight": 0, "reason": "test"}, every=1)


def test_short_insolvency_stops():
    data = prices([100, 100, 100, 300, 300], [100, 100, 100, 300, 300])
    with pytest.raises(ValueError, match="non-positive"):
        simulate(data, "2026-01-05", "2026-01-20", 10000, lambda *args: {"weight": -1, "reason": "test"}, every=1)


def test_forecast_horizon_counts_sessions_and_excludes_incomplete_tail():
    data = prices([100, 110, 120, 140, 200], [100, 110, 125, 90, 300])
    decide = MagicMock(return_value={"weight": 1, "reason": "long"})
    rows, final, last = simulate(data, "2026-01-05", "2026-01-20", 10000, decide, every=2)
    decide.assert_called_once()
    assert rows[1]["date"] == "2026-01-09"
    assert rows[1]["forecast_exit_date"] == last == "2026-01-16"
    assert rows[1]["realized_return"] == pytest.approx(140 / 110 - 1)
    assert final == pytest.approx(10000 * 140 / 110)


@pytest.mark.parametrize("horizon", [0, -1, True, 1.5, "2"])
def test_state_rejects_invalid_forecast_horizon(horizon):
    from tradingagents.graph.propagation import Propagator

    with pytest.raises(ValueError, match="positive integer"):
        Propagator().create_initial_state("ABC", "2026-01-05", forecast_horizon=horizon)


def test_backtest_passes_portfolio_and_uses_pm_weight(tmp_path, monkeypatch):
    import tradingagents.weight_backtest as backtest

    data = prices([100, 110, 120, 100, 90], [100, 110, 125, 90, 80])
    seen = []

    class Graph:
        def __init__(self, analysts, config):
            assert config["weight_backtest"] is True

        def propagate(self, ticker, day, portfolio, *, forecast_dates):
            assert forecast_dates.trade_date == day
            seen.append((day, portfolio))
            return {"final_target_weight": -0.5, "final_trade_decision": "short"}, "Sell"

    monkeypatch.setattr(backtest, "get_current_date", lambda: "2026-02-01")
    monkeypatch.setattr(backtest, "get_open_close", lambda *args: data)
    monkeypatch.setattr(backtest, "TradingAgentsGraph", Graph)
    path, rows, final, _ = backtest.run_weight_backtest(
        "ABC", "2026-01-05", "2026-01-20", {"results_dir": str(tmp_path)}, every=1,
    )
    assert seen[0][0] == "2026-01-05"
    assert seen[0][1].current_price == 100
    assert seen[0][1].cash == 10000
    assert seen[0][1].equity == 10000
    assert seen[0][1].positions == []
    assert seen[0][1].current_weight == 0
    assert seen[1][1].current_weight == pytest.approx(-0.5)
    assert rows[1]["weight"] == -0.5
    summary = json.loads(path.with_name("summary.json").read_text())
    assert summary["mode"] == "full"
    assert summary["forecast_horizon"] == 1
    assert summary["benchmark"] == "SPY"
    assert summary["benchmark_return"] == pytest.approx(90 / 110 - 1)
    assert summary["excess_return"] == pytest.approx(final / 10000 - 90 / 110)


def test_probability_sizing_uses_forecast_and_records_next_open_trade(tmp_path, monkeypatch):
    import tradingagents.weight_backtest as backtest
    from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
    from tradingagents.agents.schemas import UpsideForecast

    data = prices([100, 110, 120, 100, 90], [100, 110, 125, 90, 80]).iloc[1:]
    llm = MagicMock()
    structured = llm.with_structured_output.return_value
    structured.invoke.side_effect = [
        UpsideForecast(probability_up=0.60), UpsideForecast(probability_up=0.40),
    ]

    class Graph:
        def __init__(self, analysts, config):
            self.forecast = create_portfolio_manager(
                llm, weight_backtest=config["weight_backtest"],
                probability_sizing=config["probability_sizing"],
            )

        def propagate(self, ticker, day, portfolio, *, forecast_dates):
            state = self.forecast({
                "company_of_interest": ticker, "trade_date": day,
                "risk_debate_state": {"history": "debate"},
                "investment_plan": "research", "trader_investment_plan": "proposal",
            })
            return state, state["final_rating"]

    monkeypatch.setattr(backtest, "get_current_date", lambda: "2026-02-01")
    monkeypatch.setattr(backtest, "get_open_close", lambda *args: data)
    monkeypatch.setattr(backtest, "TradingAgentsGraph", Graph)
    path, rows, _, _ = backtest.run_weight_backtest(
        "ABC", "2026-01-09", "2026-01-20", {"results_dir": str(tmp_path)},
        probability_sizing=True, every=1,
    )

    assert llm.with_structured_output.call_args.args[0] is UpsideForecast
    assert rows[1]["date"] == "2026-01-12"
    assert rows[1]["weight"] == pytest.approx(0.1617435)
    assert rows[1]["shares"] == pytest.approx(10000 * rows[1]["weight"] / 120)
    assert rows[2]["weight"] == pytest.approx(-rows[1]["weight"])
    with path.open(newline="", encoding="utf-8") as handle:
        assert [row["probability_up"] for row in csv.DictReader(handle)] == ["", "0.6", "0.4"]
    assert [backtest.probability_to_weight(p) for p in (0, 0.5, 1)] == [-1, 0, 1]


@pytest.mark.parametrize("probability_sizing", [False, True])
def test_research_backtest_saves_forecast_in_both_sizing_paths(tmp_path, monkeypatch, probability_sizing):
    import tradingagents.weight_backtest as backtest

    graph = MagicMock()
    weight = backtest.probability_to_weight(0.6)
    graph.return_value.propagate.return_value = ({
        "final_target_weight": weight, "final_probability_up": 0.6, "final_trade_decision": "forecast",
    }, "Buy")
    data = prices([100, 110, 120, 140, 200], [100, 110, 125, 90, 300])
    monkeypatch.setattr(backtest, "TradingAgentsGraph", graph)
    monkeypatch.setattr(backtest, "get_current_date", lambda: "2026-02-01")
    monkeypatch.setattr(backtest, "get_open_close", lambda *args: data)
    path, rows, _, _ = backtest.run_weight_backtest(
        "ABC", "2026-01-05", "2026-01-20", {"results_dir": str(tmp_path)},
        every=2, mode="research", probability_sizing=probability_sizing,
    )

    assert graph.call_args.kwargs["config"]["forecast_horizon"] == 2
    assert graph.call_args.kwargs["config"]["mode"] == "research"
    assert rows[1]["weight"] == weight
    with path.open(newline="", encoding="utf-8") as handle:
        assert [row["probability_up"] for row in csv.DictReader(handle)] == ["", "0.6"]
