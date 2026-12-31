"""A single-asset portfolio driven by signed target weights at a fixed trading-session cadence."""

from __future__ import annotations

import csv
import json
import logging
import math
from datetime import date, timedelta
from pathlib import Path
from time import perf_counter

import pandas as pd
from pydantic import BaseModel, Field

from tradingagents.agents.schemas import UpsideForecast
from tradingagents.backtest import _new_run
from tradingagents.dataflows.date_window import get_current_date
from tradingagents.dataflows.vendors.yahoo.market import get_open_close
from tradingagents.forecast import (
    DEFAULT_FORECAST_HORIZON,
    ForecastDates,
    GraphMode,
    probability_to_weight,
    validate_forecast_horizon,
)
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.memory.settlement import resolve_benchmark
from tradingagents.portfolio import PortfolioContext, Position

logger = logging.getLogger(__name__)


class TargetWeight(BaseModel):
    weight: float = Field(
        ge=-1,
        le=1,
        allow_inf_nan=False,
        description="Signed target fraction of portfolio equity",
    )
    reason: str = Field(description="Brief explanation for the target weight")
    probability_up: float | None = None


def simulate(
    prices, start, end, initial_cash, decide, record=None, *,
    every=DEFAULT_FORECAST_HORIZON, pass_forecast_dates=False,
):
    """Schedule analysis every N sessions; trade at the next open.

    Adjusted prices, fractional units, no fees or short borrowing costs; fills
    assume the opening price is available for sizing at that same price. Each
    forecast and exposure is evaluated at the open N sessions after the fill.
    The final value is marked at the last such open within the requested range.
    """
    every = validate_forecast_horizon(every)
    start, end = date.fromisoformat(start), date.fromisoformat(end)
    if end < start or initial_cash <= 0 or not math.isfinite(initial_cash):
        raise ValueError("Invalid dates or initial cash")
    series = prices.copy()
    if not isinstance(series, pd.DataFrame) or not {"Open", "Close"}.issubset(
        series.columns
    ):
        raise ValueError("Daily open and close prices are required")
    series.index = pd.to_datetime(series.index).tz_localize(None).normalize()
    series = series.sort_index()
    series = series[(series.index.date >= start) & (series.index.date <= end)]
    if (
        series.empty
        or series.index.has_duplicates
        or not series[["Open", "Close"]]
        .apply(
            lambda col: col.map(lambda x: pd.notna(x) and math.isfinite(x) and x > 0)
        )
        .all()
        .all()
    ):
        raise ValueError(
            "No valid daily open and close prices for the requested period"
        )
    days = [day.date().isoformat() for day in series.index]
    if len(days) < every + 2:
        raise ValueError(f"At least {every + 2} trading sessions are required for a complete {every}-session forecast")
    opens = series["Open"].to_numpy()
    closes = series["Close"].to_numpy()
    cash, shares = initial_cash, 0.0
    rows = [
        {
            "date": days[0],
            "action": "initial cash",
            "price": "",
            "weight": 0.0,
            "trade_quantity": 0.0,
            "shares": shares,
            "cash": cash,
            "value": initial_cash,
            "decision_date": "",
            "information_cutoff_date": "",
            "reason": "",
            "forecast_exit_date": "",
            "forecast_exit_open": "",
            "realized_return": "",
            "value_at_forecast_exit": "",
        }
    ]
    if record:
        record(rows[-1])
    for day_index in range(0, len(days) - every - 1, every):
        decision_day = days[day_index]
        fill_index = day_index + 1
        exit_index = fill_index + every
        price = float(closes[day_index])
        value = cash + shares * price
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Portfolio equity is non-positive at decision")
        dates = ForecastDates(decision_day, days[fill_index], days[exit_index], decision_day)
        args = (decision_day, cash, shares, price, value)
        target = decide(*args, forecast_dates=dates) if pass_forecast_dates else decide(*args)
        target = TargetWeight.model_validate(target)
        fill = float(opens[fill_index])
        value_at_fill = cash + shares * fill
        if not math.isfinite(value_at_fill) or value_at_fill <= 0:
            raise ValueError("Portfolio equity is non-positive at execution")
        new_shares = value_at_fill * target.weight / fill
        action = (
            "buy" if new_shares > shares else "sell" if new_shares < shares else "hold"
        )
        trade_quantity = new_shares - shares
        shares, cash = new_shares, value_at_fill * (1 - target.weight)
        exit_open = float(opens[exit_index])
        exit_value = cash + shares * exit_open
        if not math.isfinite(exit_value) or exit_value <= 0:
            raise ValueError("Portfolio equity is non-positive at forecast exit")
        row = {
            "date": days[fill_index],
            "action": action,
            "price": fill,
            "weight": target.weight,
            "trade_quantity": trade_quantity,
            "shares": shares,
            "cash": cash,
            "value": value_at_fill,
            "decision_date": decision_day,
            "information_cutoff_date": dates.information_cutoff_date,
            "reason": target.reason,
            "forecast_exit_date": days[exit_index],
            "forecast_exit_open": exit_open,
            "realized_return": exit_open / fill - 1,
            "value_at_forecast_exit": exit_value,
        }
        if target.probability_up is not None:
            row["probability_up"] = target.probability_up
        rows.append(row)
        if record:
            record(row)
    return rows, rows[-1]["value_at_forecast_exit"], rows[-1]["forecast_exit_date"]


def _benchmark_return(benchmark, entry, exit_date):
    end_exclusive = (date.fromisoformat(exit_date) + timedelta(days=1)).isoformat()
    opens = get_open_close(benchmark, entry, end_exclusive)["Open"].copy()
    opens.index = pd.to_datetime(opens.index).tz_localize(None).normalize()
    first, last = (float(opens.loc[pd.Timestamp(day)]) for day in (entry, exit_date))
    if not all(math.isfinite(price) and price > 0 for price in (first, last)):
        raise ValueError("Benchmark entry and exit require valid adjusted opens")
    return last / first - 1


def run_weight_backtest(
    ticker,
    start,
    end,
    config,
    initial_cash=10000,
    analysts=("market", "news"),
    progress=None,
    *,
    probability_sizing=False,
    every=DEFAULT_FORECAST_HORIZON,
    mode=GraphMode.FULL,
):
    started = perf_counter()
    every = validate_forecast_horizon(every)
    mode = GraphMode(mode)
    if end > get_current_date():
        raise ValueError("End date cannot be in the future")
    # Exclude today's potentially incomplete bar, regardless of local timezone.
    end = min(
        end, (date.fromisoformat(get_current_date()) - timedelta(days=1)).isoformat()
    )
    prices = get_open_close(
        ticker, start, (date.fromisoformat(end) + timedelta(days=1)).isoformat()
    )
    run_root = Path(config["results_dir"]) / "weight_backtest"
    run_id = _new_run(run_root)
    run_dir = run_root / run_id
    run_config = {
        **config,
        "results_dir": str(run_dir),
        "memory_log_path": str(run_dir / "memory.md"),
        "weight_backtest": True,
        "probability_sizing": probability_sizing,
        "forecast_horizon": every,
        "mode": mode.value,
    }
    graph = None
    path = run_dir / "trades.csv"
    save_probability = probability_sizing or mode is GraphMode.RESEARCH

    def decide(day, cash, shares, price, value, *, forecast_dates):
        nonlocal graph
        if graph is None:
            graph = TradingAgentsGraph(analysts, config=run_config)
        if progress:
            progress(day)
        portfolio = PortfolioContext(
            cash=cash,
            currency="USD",
            positions=[Position(ticker=ticker, quantity=shares)] if shares else [],
            current_price=price,
            equity=value,
            current_weight=shares * price / value,
        )
        state, signal = graph.propagate(ticker, day, portfolio=portfolio, forecast_dates=forecast_dates)
        if probability_sizing:
            forecast = UpsideForecast(probability_up=state.get("final_probability_up"))
            return TargetWeight(
                weight=probability_to_weight(forecast.probability_up),
                reason=state.get("final_trade_decision", ""),
                probability_up=forecast.probability_up,
            )
        weight = state.get("final_target_weight")
        if signal == "REVIEW" or weight is None:
            raise ValueError(f"No valid {mode} target weight for {day}; stopping")
        return TargetWeight(
            weight=weight, reason=state.get("final_trade_decision", ""),
            probability_up=state.get("final_probability_up") if save_probability else None,
        )

    def record(row):
        if save_probability:
            row = {**row, "probability_up": row.get("probability_up")}
        exists = path.exists()
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if not exists:
                writer.writeheader()
            writer.writerow(row)

    rows, final, last = simulate(
        prices, start, end, initial_cash, decide, record, every=every, pass_forecast_dates=True
    )
    benchmark = resolve_benchmark(ticker, config)
    entry = rows[1]["date"]
    benchmark_error = None
    try:
        benchmark_return = _benchmark_return(benchmark, entry, last)
    except Exception as exc:
        logger.warning("Benchmark %s unavailable for %s through %s: %s", benchmark, entry, last, exc)
        benchmark_return = None
        benchmark_error = str(exc)
    strategy_return = final / initial_cash - 1
    summary = {
        "ticker": ticker,
        "mode": mode.value,
        "forecast_horizon": every,
        "probability_sizing": probability_sizing,
        "entry_date": entry,
        "exit_date": last,
        "initial_cash": initial_cash,
        "final_value": final,
        "return": strategy_return,
        "benchmark": benchmark,
        "benchmark_return": benchmark_return,
        "excess_return": strategy_return - benchmark_return if benchmark_return is not None else None,
        "benchmark_error": benchmark_error,
        "trades": sum(row["trade_quantity"] != 0 for row in rows),
        "decisions": len(rows) - 1,
        "elapsed_seconds": perf_counter() - started,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return path, rows, final, last
