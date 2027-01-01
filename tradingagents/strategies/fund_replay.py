"""Paired GGROUP experiments. Never select a trial by its realized performance."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import TypeAdapter

from .fund import Decision, account_on, digest, price_panel, quant_size, universe, validate
from .fund_graph import dossier
from .replay import WINDOWS, evaluate, metrics
from .runner import read_forecasts
from .v20 import DATA

BUNDLE = TypeAdapter(list[Decision])


def load_trial(path):
    return BUNDLE.validate_json(Path(path).read_text(encoding="utf8"))


def allocations(strategy, decisions):
    """Validate the two separate manager histories before valuing any outcomes."""
    index = {(d.date, d.arm): d for d in decisions}
    if len(decisions) != 4 or len(index) != 4 or any(d.strategy != strategy for d in decisions):
        raise ValueError("Expected exactly four unique portfolio decisions")
    from .ggroup25 import Experiment

    prior = {"D": None, "E": None}
    books = {}
    for reference, (day, _, _) in zip(Experiment(strategy).books(), WINDOWS, strict=True):
        b = universe(strategy, day)
        required = set(reference.loc[reference.weight.gt(0), "ticker"])
        for arm in ("D", "E"):
            record = index[day, arm]
            account = account_on(day, prior[arm])
            if record.account != account or record.input_sha256 != digest(dossier(strategy, day)):
                raise ValueError("Dated inputs or prior account do not match")
            weights = validate(strategy, b, record.portfolio, required if arm == "D" else None)
            books[day, arm] = prior[arm] = weights
        books[day, "C"] = quant_size(strategy, b, list(books[day, "E"]))
    return books


def compare(strategy, trials):
    """Return monthly ticker ledger, daily adjusted-open NAV and two-period metrics."""
    if not trials:
        raise ValueError("No trials")
    name = strategy + "-ggroup25"
    books = [allocations(strategy, trial) for trial in trials]
    saved = read_forecasts(DATA / (name + "-research.csv"), name, "research")
    old, nav = evaluate(name, saved, allocation="legacy")
    old = old.set_index(["date", "ticker"])
    prices = price_panel().Open.unstack("ticker").sort_index()
    curves = {}
    ledger = []
    for day, entry, end in WINDOWS:
        frame = old.loc[day]
        assets = prices.loc[entry:end, frame.index]
        if len(assets) != 21 or not np.isfinite(assets).all().all() or not assets.gt(0).all().all():
            raise ValueError("Expected 21 positive opens per ticker")
        change = assets / assets.iloc[0] - 1
        active = {"A": frame.reference, "B": frame.exposure}
        for i, trial in enumerate(books, 1):
            for arm in "CDE":
                active[f"{arm}{i}"] = pd.Series(trial[day, arm], dtype=float).reindex(
                    frame.index, fill_value=0
                )
        for label, w in active.items():
            previous = curves.get(label)
            curve = 1 + change @ w
            if previous is not None:
                curve = pd.concat([previous, previous.iloc[-1] * curve.iloc[1:]])
            curves[label] = curve
            ledger.append(
                pd.DataFrame(
                    {
                        "date": day,
                        "arm": label,
                        "ticker": w.index,
                        "weight": w.values,
                        "asset_return": change.iloc[-1].values,
                        "contribution": (w * change.iloc[-1]).values,
                    }
                )
            )
    result = pd.DataFrame(curves)
    if not np.allclose(nav.portfolio, result.B, atol=1e-12, rtol=0):
        raise ValueError("Native replay mismatch")
    result = result.join(nav[["GGROUP25", "SPY", "QQQ"]])
    return pd.concat(ledger, ignore_index=True), result, metrics(result)


def stability(ledger):
    """Mean pairwise Jaccard and one-way reallocation incl. cash. Population SD across runs."""
    rows = []
    for day, frame in ledger.groupby("date"):
        for arm in "CDE":
            w = frame.loc[frame.arm.str.startswith(arm)].pivot(
                index="arm", columns="ticker", values="weight"
            )
            if len(w) < 2:
                continue
            tickers = w.columns
            w["cash"] = 1 - w.sum(axis=1)
            similarities = []
            distances = []
            for i, j in combinations(w.index, 2):
                a = w.loc[i, tickers] > 0
                b = w.loc[j, tickers] > 0
                similarities.append((a & b).sum() / (a | b).sum() if (a | b).any() else 1)
                distances.append((w.loc[i] - w.loc[j]).abs().sum() / 2)
            rows.append(
                {
                    "date": day,
                    "arm": arm,
                    "jaccard": np.mean(similarities),
                    "mean_stock_sd": w[tickers].std(ddof=0).mean(),
                    "cash_sd": w.cash.std(ddof=0),
                    "reallocated": np.mean(distances),
                }
            )
    return pd.DataFrame(rows)


def run(strategy, config, *, output=None, saved=None, emit=print):
    from .fund import NAMES
    from .fund_graph import run_fund

    if strategy not in NAMES or (saved and output):
        raise ValueError("Choose v20 or v17b1 and at most one input or new output")
    if output:
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=False)
        trial = run_fund(strategy, config, folder, emit=emit)
        (folder / "decisions.json").write_bytes(BUNDLE.dump_json(trial, indent=2))
        trials = [trial]
    else:
        paths = [saved] if saved else [DATA / f"fund-{strategy}-{n}.json" for n in range(1, 4)]
        trials = [load_trial(p) for p in paths]
    ledger, _, summary = compare(strategy, trials)
    emit(summary.to_string(float_format=lambda x: f"{x:.6f}"))
    emit(ledger.groupby(["date", "arm"]).weight.sum().unstack().to_string())
    if len(trials) > 1:
        emit(stability(ledger).to_string(index=False))
