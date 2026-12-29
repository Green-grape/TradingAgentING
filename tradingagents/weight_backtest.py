"""A single-asset portfolio driven by weekly signed target weights."""

from __future__ import annotations

import csv
import math
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field

from tradingagents.agents.schemas import UpsideForecast
from tradingagents.backtest import _new_run
from tradingagents.dataflows.date_window import get_current_date
from tradingagents.dataflows.vendors.yahoo.market import get_open_close
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.portfolio import PortfolioContext, Position
from scipy.stats import norm


class TargetWeight(BaseModel):
    weight: float = Field(
        ge=-1,
        le=1,
        allow_inf_nan=False,
        description="Signed target fraction of portfolio equity",
    )
    reason: str = Field(description="Brief explanation for the target weight")
    probability_up: float | None = None


def probability_to_weight(probability_up: float) -> float:
    """Map a forecast to signed exposure via the standard normal CDF."""
    if not 0 <= probability_up <= 1:
        raise ValueError("Upside probability must be between 0 and 1")
    if probability_up in (0, 1):
        return 2 * probability_up - 1
    z = (probability_up - 0.5) / math.sqrt(probability_up * (1 - probability_up))
    return 2 * norm.cdf(z) - 1


def simulate(prices, start, end, initial_cash, decide, record=None):
    """Start in cash, decide at the first close and weekly, trade at the next open.

    Adjusted prices, fractional units, no fees or short borrowing costs; fills
    assume the opening price is available for sizing at that same price.
    """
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
    days = list(series.index)
    cash, shares = initial_cash, 0.0
    rows = [
        {
            "date": days[0].date().isoformat(),
            "action": "initial cash",
            "price": "",
            "weight": 0.0,
            "trade_quantity": 0.0,
            "shares": shares,
            "cash": cash,
            "value": initial_cash,
            "decision_date": "",
            "reason": "",
        }
    ]
    if record:
        record(rows[-1])
    # Weekly decisions use the final session of completed weeks. The first
    # session gets a decision of its own if there is another open to trade at.
    weeks = {}
    for day in days:
        friday = day.date() + timedelta(days=4 - day.weekday())
        if day.weekday() <= 4 and friday <= end:
            weeks[friday] = day
    decision_days = {days[0], *weeks.values()}
    for day_index, decision_day in enumerate(days[:-1]):
        if decision_day not in decision_days:
            continue
        execution = days[day_index + 1]
        price = float(series.loc[decision_day, "Close"])
        value = cash + shares * price
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Portfolio equity is non-positive at decision")
        target = decide(decision_day.date().isoformat(), cash, shares, price, value)
        target = TargetWeight.model_validate(target)
        fill = float(series.loc[execution, "Open"])
        value_at_fill = cash + shares * fill
        if not math.isfinite(value_at_fill) or value_at_fill <= 0:
            raise ValueError("Portfolio equity is non-positive at execution")
        new_shares = value_at_fill * target.weight / fill
        action = (
            "buy" if new_shares > shares else "sell" if new_shares < shares else "hold"
        )
        trade_quantity = new_shares - shares
        shares, cash = new_shares, value_at_fill * (1 - target.weight)
        row = {
            "date": execution.date().isoformat(),
            "action": action,
            "price": fill,
            "weight": target.weight,
            "trade_quantity": trade_quantity,
            "shares": shares,
            "cash": cash,
            "value": value_at_fill,
            "decision_date": decision_day.date().isoformat(),
            "reason": target.reason,
        }
        if target.probability_up is not None:
            row["probability_up"] = target.probability_up
        rows.append(row)
        if record:
            record(row)
    final = cash + shares * float(series["Close"].iloc[-1])
    if not math.isfinite(final) or final <= 0:
        raise ValueError("Portfolio equity is non-positive at final close")
    return rows, final, days[-1].date().isoformat()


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
):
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
    }
    graph = TradingAgentsGraph(analysts, config=run_config)
    path = run_dir / "trades.csv"

    def decide(day, cash, shares, price, value):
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
        state, signal = graph.propagate(ticker, day, portfolio=portfolio)
        if probability_sizing:
            forecast = UpsideForecast(probability_up=state.get("final_probability_up"))
            return TargetWeight(
                weight=probability_to_weight(forecast.probability_up),
                reason=state.get("final_trade_decision", ""),
                probability_up=forecast.probability_up,
            )
        weight = state.get("final_target_weight")
        if signal == "REVIEW" or weight is None:
            raise ValueError(f"No valid PM target weight for {day}; stopping")
        return TargetWeight(weight=weight, reason=state.get("final_trade_decision", ""))

    def record(row):
        if probability_sizing:
            row = {**row, "probability_up": row.get("probability_up")}
        exists = path.exists()
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if not exists:
                writer.writeheader()
            writer.writerow(row)

    rows, final, last = simulate(prices, start, end, initial_cash, decide, record)
    return path, rows, final, last
