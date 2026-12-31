"""Replay all validated draws, with a frozen aggregation rule and identical price windows."""

import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from tradingagents.forecast import GraphMode, probability_to_weight

from .event_agent import (
    KEYS,
    MODEL,
    REPEATS,
    checked_notes,
    fingerprint,
    inputs,
    packet,
    predict,
    validate,
)
from .replay import evaluate, metrics
from .research import ReviewedTarget
from .runner import read_forecasts
from .v20 import DATA

EXTRA = ("beat_qqq_65", "touch30_252", "touch30_504", "touch100_504")


def load_draws(key, rows):
    """No missing, duplicated, relabelled or incompatible trials."""
    expected = {(day, t, i) for day, t in inputs(key).index for i in range(1, REPEATS + 1)}
    seen = {}
    result = []
    for r in rows:
        ix = r["date"], r["ticker"], r["repeat"]
        if r["strategy"] != key or r["model"] != MODEL or ix not in expected or ix in seen:
            raise ValueError("Unexpected or repeated forecast")
        info, check, allowed = packet(key, *ix[:2])
        if r["input_sha256"] != fingerprint(info):
            raise ValueError("Input mismatch")
        q = validate(r["forecast"], info, check, allowed)
        if q != checked_notes(q, info):
            raise ValueError("Unverified numbers in archived notes")
        seen[ix] = True
        result.append({"date": ix[0], "ticker": ix[1], "repeat": ix[2], **q.model_dump()})
    if set(seen) != expected:
        raise ValueError("Need three validated forecasts for every ticker and date")
    return pd.DataFrame(result).sort_values(["date", "ticker", "repeat"])


def ensemble(draws):
    results = []
    for (day, t), g in draws.groupby(["date", "ticker"]):
        code, count = Counter(g.review_code).most_common(1)[0]
        results.append(
            {
                "date": day,
                "ticker": t,
                "prior": g.prior_pct.iat[0] / 100,
                "review_code": code if count > REPEATS // 2 else "NONE",
                "p_std": g.probability_up.std(ddof=0),
                "split": bool(g.probability_up.min() < 0.5 < g.probability_up.max()),
                **{k: g[k].mean() for k in ("probability_up",) + EXTRA},
            }
        )
    return pd.DataFrame(results)


def decisions(frame):
    return {
        (r.date, r.ticker): ReviewedTarget(
            probability_up=r.probability_up,
            weight=probability_to_weight(r.probability_up),
            review_code=r.review_code,
            reason="GGROUP research",
        )
        for r in frame.itertuples()
    }


def scores(y, p):
    n = int(y.sum())
    m = len(y) - n
    # Equal decimal means can differ by one floating-point rounding unit.
    auc = ((p.round(12).rank() * y).sum() - n * (n + 1) / 2) / (n * m) if m * n else np.nan
    return {
        "brier": ((p - y) ** 2).mean(),
        "hits": int(((p - 0.5) * (2 * y - 1) > 0).sum()),
        "neutral": int((p == 0.5).sum()),
        "auc": auc,
        "p_mean": p.mean(),
    }


def compare(key, draws):
    combined = ensemble(draws)
    past = {
        tag: read_forecasts(DATA / f"{key}-{tag}.csv", key, GraphMode.RESEARCH)
        for tag in ("research", "review")
    }
    updated = decisions(combined)
    plans = [
        ("quant", None, "auto"),
        ("original", past["research"], "legacy"),
        ("previous", past["review"], "review"),
        ("event", updated, "review"),
        ("previous_legacy", past["review"], "legacy"),
        ("event_legacy", updated, "legacy"),
        ("previous_bounded", past["review"], "bounded"),
        ("event_bounded", updated, "bounded"),
    ]
    for trial, group in draws.groupby("repeat"):
        plans.append((f"draw{trial}", decisions(group), "review"))
    summary = []
    details = []
    curves = {}
    for method, book, allocation in plans:
        detail, nav = evaluate(key, book, allocation=allocation)
        detail = detail.merge(
            combined.drop(columns=["probability_up", "review_code"]),
            on=["date", "ticker"],
            validate="one_to_one",
        )
        detail["method"] = method
        detail["probability_up"] = detail.probability_up.astype(float)
        detail["y"] = (detail.asset_return > 0).astype(int)
        detail["loss"] = (detail.probability_up - detail.y) ** 2 if book is not None else np.nan
        if method != "event":
            detail = detail.drop(columns=list(EXTRA) + ["p_std", "split"])
        details.append(detail)
        curves[method] = nav.portfolio
        m = metrics(nav).loc["portfolio"]
        row = {
            "method": method,
            "nov": m.iloc[0],
            "dec": m.iloc[1],
            "total": m.cumulative,
            "mdd": m.MDD,
            "sharpe0": m.Sharpe0,
            "exposure": detail.exposure.sum() / 2,
        }
        if book is not None:
            row.update(scores(detail.y, detail.probability_up))
            for label, (_, g) in zip(["nov", "dec"], detail.groupby("date"), strict=True):
                row[label + "_brier"] = g.loss.mean()
        summary.append(row)
    for ticker in ("GGROUP25", "SPY", "QQQ"):
        curves[ticker] = nav[ticker]
    summary.append({"method": "prior", **scores(detail.y, detail.prior)})
    return (
        pd.DataFrame(summary).set_index("method"),
        pd.concat(details, ignore_index=True),
        pd.DataFrame(curves),
    )


def live(key, config, output):
    """A fresh paid run. Retain completed draws when a later request fails."""
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    config = {
        **config,
        "quick_think_llm": MODEL,
        "deep_think_llm": MODEL,
        "llm_provider": "openrouter",
        "deep_think_provider": "openrouter",
        "quick_think_provider": "openrouter",
        "backend_url": None,
        "quick_think_backend_url": None,
        "deep_think_backend_url": None,
        "max_tokens": 2300,
        "llm_max_retries": 1,
    }
    path = root / "forecasts.jsonl"
    with path.open("x", encoding="utf-8") as stream:
        for rep in range(1, REPEATS + 1):
            for day, t in sorted(inputs(key).index):
                for attempt in range(3):
                    try:
                        params = {**config, "results_dir": str(root / str(rep) / str(attempt))}
                        r = predict(key, day, t, params)
                        break
                    except ValueError:
                        if attempt == 2:
                            raise
                stream.write(json.dumps({**r, "repeat": rep, "model": MODEL}) + "\n")
                stream.flush()
    return path


def archive(key, path=None):
    path = Path(path) if path else DATA / f"{key}-event.jsonl.gz"
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return load_draws(key, (json.loads(line) for line in stream))


def run(strategy, config, *, saved=None, output=None, emit=print):
    key = f"{strategy}-ggroup25"
    if key not in KEYS or (saved is not None and output is not None):
        raise ValueError("Choose v20 or v17b1 and only one input mode")
    if output is not None:
        saved = live(key, config, output)
    from .event_diagnostics import diagnostics

    summary, detail, nav = compare(key, archive(key, saved))
    tables = diagnostics(strategy, detail)
    if output is not None:
        for label, frame in [("summary", summary), ("holdings", detail), ("nav", nav)]:
            frame.to_csv(Path(output) / f"{label}.csv", index=label != "holdings")
    emit(summary.to_string(float_format=lambda v: f"{v:.6f}"))
    emit(
        "event = 3-draw mean with the previous review allocation. Only the 20-session outcome is mature."
    )
    emit(f"GGROUP25 {nav.GGROUP25.iloc[-1] - 1:+.4%}. Prior is a forecast-only comparator.")
    for name, table in tables.items():
        emit(name)
        emit(table.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
        if output is not None:
            table.to_csv(Path(output) / f"{name}.csv", index=False)
