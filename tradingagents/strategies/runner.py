"""Command-level orchestration. Price files are opened only after forecasting."""

import csv
import math
from pathlib import Path

from tradingagents.forecast import DEFAULT_FORECAST_HORIZON, GraphMode, probability_to_weight
from tradingagents.graph.propagation import Propagator
from tradingagents.weight_backtest import TargetWeight

from .agent import review
from .allocation import POLICIES
from .prompts import TASKS, analyst_prompt, brief
from .replay import HORIZON, STRATEGIES, evaluate, metrics
from .research import ReviewedTarget


def read_forecasts(path, strategy, mode):
    """Reject incompatible or ambiguous forecasts before opening realized prices."""
    decisions = {}
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["strategy"], row["mode"], int(row["horizon"])) != (strategy, mode, HORIZON):
                raise ValueError("Wrong strategy, graph mode or horizon")
            key = row["date"], row["ticker"]
            if key in decisions:
                raise ValueError(f"Duplicate forecast for {key}")
            p = float(row["probability_up"]) if row["probability_up"] else None
            weight = float(row["weight"])
            if p is not None and not 0 <= p <= 1:
                raise ValueError("Invalid probability")
            if mode == GraphMode.RESEARCH and (
                p is None or not math.isclose(weight, probability_to_weight(p), abs_tol=1e-10)
            ):
                raise ValueError("Invalid research forecast weight")
            fields = {"weight": weight, "probability_up": p, "reason": "Saved forecast"}
            if "review_code" in row:
                if mode != GraphMode.RESEARCH:
                    raise ValueError("Reviews require research mode")
                decisions[key] = ReviewedTarget(**fields, review_code=row["review_code"])
            else:
                decisions[key] = TargetWeight(**fields)
    return decisions


def collect(strategy, mode, config, output, emit):
    """Write each finished forecast immediately. Never overwrite an existing run."""
    decisions = {}
    with Path(output).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["strategy", "mode", "horizon", "date", "ticker", "probability_up", "weight"]
            + (["review_code"] if mode == GraphMode.RESEARCH else [])
        )
        books = list(STRATEGIES[strategy].books())
        total = sum(map(len, books))
        for book in books:
            for _, row in book.iterrows():
                emit(f"{len(decisions) + 1}/{total}  {row.date}  {row.ticker}")
                target, _ = review(brief(strategy, row), config, mode=mode, horizon=HORIZON)
                decisions[row.date, row.ticker] = target
                writer.writerow(
                    [
                        strategy,
                        mode,
                        HORIZON,
                        row.date,
                        row.ticker,
                        target.probability_up,
                        target.weight,
                        *([target.review_code] if mode == GraphMode.RESEARCH else []),
                    ]
                )
                stream.flush()
    return decisions


def run(
    strategy,
    config,
    *,
    day=None,
    ticker=None,
    preview=False,
    mode=GraphMode.RESEARCH,
    horizon=None,
    baseline=False,
    backtest=None,
    forecasts=None,
    allocation="auto",
    emit=print,
):
    if strategy not in STRATEGIES:
        raise ValueError("Choose v20, v17b1, v20-ggroup, v20-ggroup25 or v17b1-ggroup25")
    mode = GraphMode(mode)
    count = sum([baseline, backtest is not None, forecasts is not None])
    if allocation not in POLICIES:
        raise ValueError(f"Choose one of {POLICIES}")
    if allocation != "auto" and (
        not count or baseline or (mode == GraphMode.FULL and allocation != "legacy")
    ):
        raise ValueError("Choose an allocation for a compatible forecast replay")
    if count:
        if count != 1 or ticker or day or preview or horizon not in (None, HORIZON):
            raise ValueError(
                "Choose one replay option alone. Both monthly windows use 20 sessions."
            )
        decisions = None
        if forecasts is not None:
            decisions = read_forecasts(forecasts, strategy, mode)
        elif backtest is not None:
            decisions = collect(strategy, mode, config, backtest, emit)
        detail, nav = evaluate(strategy, decisions, allocation=allocation)
        emit(f"Allocation = {detail.allocation.iat[0]}")
        emit(detail.groupby("date").exposure.sum().to_string())
        emit(metrics(nav).to_string(float_format=lambda x: f"{x:.6f}"))
        return

    module = STRATEGIES[strategy]
    book = module.screen(day or module.SNAPSHOT)
    if not ticker:
        if preview or horizon is not None:
            raise ValueError("Specify --ticker for a single forecast")
        fields = [
            "date",
            "ticker",
            "bm",
            "score" if strategy.startswith("v17b1") else "D",
            "weight",
        ]
        emit(book[fields].to_string(index=False))
        return
    match = book[book.ticker == ticker.upper()]
    if len(match) != 1:
        raise ValueError("Ticker must be in the selected book for this date")
    evidence = brief(strategy, match.iloc[0])
    horizon = DEFAULT_FORECAST_HORIZON if horizon is None else horizon
    if preview:
        state = Propagator().create_initial_state(
            evidence.ticker,
            evidence.date,
            instrument_context=evidence.instrument(evidence.ticker, evidence.date),
            forecast_horizon=horizon,
            mode=mode,
        )
        for role in TASKS:
            emit(analyst_prompt(state, role))
        return
    target, report = review(evidence, config, mode=mode, horizon=horizon)
    emit(target.model_dump_json(indent=2))
    emit(str(report))
