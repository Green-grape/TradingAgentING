"""Two 20-session windows on the dev simulator's adjusted-open convention."""

import numpy as np
import pandas as pd

from tradingagents.forecast import resolve_forecast_dates
from tradingagents.weight_backtest import TargetWeight, simulate

from . import ggroup, v17b1, v20
from .allocation import allocate, resolve_policy
from .ggroup25 import Experiment
from .v20 import _read

STRATEGIES = {
    "v20": v20,
    "v17b1": v17b1,
    "v20-ggroup": ggroup,
    "v20-ggroup25": Experiment("v20"),
    "v17b1-ggroup25": Experiment("v17b1"),
}
HORIZON = 20
WINDOWS = (("2026-10-30", "2026-11-02", "2026-12-01"), ("2026-11-30", "2026-12-01", "2026-12-30"))


def _sleeve(prices, day, entry, exit_day, target):
    """One native single-ticker simulation. The strategy only spends long exposure."""
    rows, value, end = simulate(prices, day, exit_day, 1.0, lambda *_: target, every=HORIZON)
    if len(rows) != 2 or rows[1]["date"] != entry or end != exit_day:
        raise ValueError("Incomplete adjusted-open window")
    return value - 1, rows[1]["realized_return"]


def evaluate(strategy, decisions=None, *, allocation="auto"):
    """Combine exact-date model outputs only after the last forecast is fixed."""
    books = list(STRATEGIES[strategy].books())
    expected = {(row.date, row.ticker) for book in books for row in book.itertuples()}
    if decisions is not None and set(decisions) != expected:
        raise ValueError("Provide one forecast for every dated selection")
    policy = resolve_policy(decisions, allocation)
    frames = _read("adjusted.csv.gz")
    if "-ggroup" in strategy:
        frames = pd.concat([frames, _read("ggroup-adjusted.csv.gz")], ignore_index=True)
    if frames.duplicated(["ticker", "date"]).any():
        raise ValueError("Duplicate observation in adjusted prices")
    prices = {
        symbol: group.set_index("date").sort_index() for symbol, group in frames.groupby("ticker")
    }
    records, paths = [], []
    start_value = 1.0
    benchmarks = prices["SPY"].loc[WINDOWS[0][1] : WINDOWS[-1][2]].index
    for book, (day, entry, end) in zip(books, WINDOWS, strict=True):
        size = (
            ggroup.COUNTS[day]
            if strategy == "v20-ggroup"
            else (25 if strategy.endswith("-ggroup25") else 20)
        )
        if not book.date.eq(day).all() or len(book) != size or book.ticker.nunique() != size:
            raise ValueError("Mismatched monthly book")
        dates = resolve_forecast_dates("SPY", day, HORIZON)
        if (entry, end) != (dates.entry_date, dates.exit_date):
            raise ValueError("Forecast and execution schedules disagree")
        index = benchmarks[(benchmarks >= entry) & (benchmarks <= end)]
        if len(index) != HORIZON + 1:
            raise ValueError("Incomplete trading calendar")
        curve = pd.Series(1.0, index=index)
        targets = [
            TargetWeight(weight=1, reason="Reference")
            if decisions is None
            else TargetWeight.model_validate(decisions[day, ticker])
            for ticker in book.ticker
        ]
        amounts, notes = allocate(strategy, book, targets, policy)
        for row, target, amount, note in zip(
            book.itertuples(), targets, amounts, notes, strict=True
        ):
            frame = prices[row.ticker]
            signed_return, realized = _sleeve(frame, day, entry, end, target)
            opens = frame.loc[entry:end, "Open"]
            if not opens.index.equals(index):
                raise ValueError(f"Invalid open dates for {row.ticker}")
            curve += amount * (opens / opens.iloc[0] - 1)
            records.append(
                {
                    "date": day,
                    "entry": entry,
                    "exit": end,
                    "ticker": row.ticker,
                    "reference": row.weight,
                    "probability_up": target.probability_up,
                    "signed_weight": target.weight,
                    "exposure": amount,
                    "allocation": policy,
                    "review_code": getattr(target, "review_code", None),
                    "adjustment": note,
                    "asset_return": realized,
                    "signed_sleeve_return": signed_return,
                    "contribution": amount * realized,
                }
            )
        paths.append(start_value * (curve.iloc[1:] if paths else curve))
        start_value *= curve.iloc[-1]
    nav = pd.concat(paths).rename("portfolio").to_frame()
    for ticker in ("SPY", "QQQ"):
        series = prices[ticker].loc[nav.index, "Open"]
        if series.isna().any() or not series.gt(0).all():
            raise ValueError(f"Missing benchmark opens for {ticker}")
        nav[ticker] = series / series.iat[0]
    if "-ggroup" in strategy:
        members = _read("ggroup.csv").ticker
        panel = pd.DataFrame({ticker: prices[ticker].Open for ticker in members}).loc[nav.index]
        if (
            panel.shape != (41, 25)
            or not np.isfinite(panel).all().all()
            or not panel.gt(0).all().all()
        ):
            raise ValueError("Incomplete GGROUP benchmark")
        # Reset to 4% per member at the same two opens as the strategy.
        relative = []
        capital = 1.0
        for _, entry, end in WINDOWS:
            window = panel.loc[entry:end]
            path = capital * (window / window.iloc[0]).mean(axis=1)
            relative.append(path.iloc[1:] if relative else path)
            capital = path.iloc[-1]
        nav["GGROUP25"] = pd.concat(relative)
        if strategy.endswith("-ggroup25") and policy == "legacy":
            # Counterfactual: remove eligibility and allocation effects, keep the same forecasts.
            weights = pd.DataFrame(records).pivot(
                index="date", columns="ticker", values="signed_weight"
            ).clip(lower=0) / len(members)
            paths = []
            capital = 1.0
            for day, entry, end in WINDOWS:
                window = panel.loc[entry:end]
                path = capital * (1 + (window / window.iloc[0] - 1) @ weights.loc[day])
                paths.append(path.iloc[1:] if paths else path)
                capital = path.iloc[-1]
            nav["agent25"] = pd.concat(paths)
    return pd.DataFrame(records), nav


def metrics(nav):
    daily = nav.pct_change().iloc[1:]
    return pd.DataFrame(
        {
            "Nov 2 to Dec 1": nav.loc["2026-12-01"] / nav.iloc[0] - 1,
            "Dec 1 to Dec 30": nav.iloc[-1] / nav.loc["2026-12-01"] - 1,
            "cumulative": nav.iloc[-1] / nav.iloc[0] - 1,
            "Sharpe0": daily.mean() / daily.std().replace(0, np.nan) * np.sqrt(252),
            "MDD": (nav / nav.cummax() - 1).min(),
        }
    )
