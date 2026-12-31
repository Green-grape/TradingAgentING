"""Time-locked base rates and dated evidence for the GGROUP earnings experiment."""

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from .event_agent import supply
from .event_features import LOCK, SECTOR, event_for, features, prices
from .fund import universe
from .ggroup25 import DATES
from .v20 import _read

TARGETS = ["beat_ew", "ge5", "le_minus5", "up", "top5", "ge10"]
SYMBOLS = sorted(SECTOR)
K = 24


def labels(r):
    """r is one date's vector of terminal returns, with ticker as index."""
    return pd.DataFrame(
        {
            "beat_ew": r > r.mean(),
            "ge5": r >= 0.05,
            "le_minus5": r <= -0.05,
            "up": r > 0,
            "top5": r.rank(ascending=False, method="first") <= 5,
            "ge10": r >= 0.10,
        }
    ).astype(int)


@lru_cache(maxsize=2)
def earnings(day):
    df = _read("pulse-earnings.csv.gz")
    # Same-day pre-market observations only. Current disclosures also require an SEC reaction.
    return df[
        (df.reported < day) | ((df.reported == day) & (df.timing == "pre-market"))
    ].sort_values("reported")


def category(age, surprise):
    if age > 30 or not np.isfinite(surprise):
        return "stale_or_unknown"
    return "fresh_beat" if surprise > 0 else "fresh_in_line_or_miss"


@lru_cache(maxsize=1)
def training():
    op, close, _ = prices(LOCK)
    op = op[SYMBOLS]
    close = close[SYMBOLS]
    ep = earnings(LOCK)
    windows = []
    first = op.groupby(op.index.str[:7]).head(1)
    for entry in first.index[first.index >= "2018-08-01"]:
        i = op.index.get_loc(entry)
        if i + 20 >= len(op):
            continue
        signal = op.index[i - 1]
        ret = op.iloc[i + 20] / op.iloc[i] - 1
        if ret.isna().any():
            continue
        x = labels(ret)
        x["ret"] = ret
        x["entry"] = entry
        x["signal"] = signal
        x["exit"] = op.index[i + 20]
        momentum = close.iloc[i - 1] / close.iloc[i - 21] - 1
        x["above"] = momentum > momentum.mean()
        # Event analogues use only releases known by the historical decision.
        latest = (
            ep[(ep.reported < signal) | ((ep.reported == signal) & (ep.timing == "pre-market"))]
            .drop_duplicates("ticker", keep="last")
            .set_index("ticker")
            .reindex(SYMBOLS)
        )
        age = (pd.Timestamp(signal) - pd.to_datetime(latest.reported)).dt.days
        x["group"] = [category(a, v) for a, v in zip(age, latest.surprise_pct, strict=True)]
        windows.append(x.rename_axis("ticker").reset_index())
    return pd.concat(windows, ignore_index=True)


@lru_cache(maxsize=1)
def rates():
    h = training()
    sample = h[h.entry.ge("2025-08-01")]
    if len(sample) != 375 or sample.exit.max() != "2026-10-29" or sample.entry.nunique() != 15:
        raise ValueError("Unexpected prior windows")
    base = sample.groupby("entry")[TARGETS].mean().mean()
    conditional = {}
    # The supplied reference series has no previous-month return for August 2025.
    for above, g in sample[sample.entry.gt("2025-08-01")].groupby("above"):
        monthly = g.groupby("entry").beat_ew.mean()
        row = base.copy()
        row["beat_ew"] = (monthly.sum() + K * base.beat_ew) / (len(monthly) + K)
        conditional[bool(above)] = row
    return base, conditional


@lru_cache(maxsize=2)
def daily(day):
    if day not in DATES:
        raise ValueError("Unknown decision date")
    data = features(day)
    return data[data.date.eq(day)].set_index("ticker").loc[SYMBOLS]


def priors(day):
    x = daily(day)
    _, cond = rates()
    return pd.DataFrame([cond[a] for a in x.r20.gt(x.r20.mean())], index=x.index)


def num(x, scale=100):
    return None if pd.isna(x) else round(float(x) * scale, 2)


def event_context(day, row):
    eps = earnings(day)
    series = eps[eps.ticker.eq(row.ticker)].copy()
    last = series.iloc[-1]
    event, response = event_for(row, "earnings")
    if not response or abs((pd.Timestamp(event.filed) - pd.Timestamp(last.reported)).days) > 6:
        raise ValueError(f"Unmatched disclosure {row.ticker}")
    # Estimated cadence from the previous eight intervals, never the actual next report.
    gap = pd.to_datetime(series.reported.tail(9)).diff().dt.days.median()
    age = (pd.Timestamp(day) - pd.Timestamp(last.reported)).days
    prior = series.surprise_pct.iloc[-9:-1].dropna()
    return {
        "eps": [last.reported, num(last.surprise_pct, 1), num(prior.median(), 1), int(gap - age)],
        "sec": [
            event.accession,
            event.accepted_et,
            int(response["sessions"]),
            num(response["first"]),
            num(response["vs_sector"]),
            num(response["volume"], 1),
        ],
        "analogue": category(age, last.surprise_pct),
    }


def packet(day):
    x = daily(day)
    data = universe("v20", day)
    b = priors(day)
    market = _read("pulse-market.csv")
    if market.exit_date.max() > LOCK or market.n.sum() != 14525:
        raise ValueError("Invalid broad reference")
    base, _ = rates()
    past = training()
    ref = {}
    for key, sub in past.groupby("group"):
        stats = sub.groupby("entry")[TARGETS].mean()
        ref[key] = {"months": len(stats), "n": len(sub), "pct": [num(q) for q in stats.mean()]}
    records = {}
    for t in SYMBOLS:
        row = data.loc[t]
        u = x.loc[t]
        info = event_context(day, row)
        records[t] = {
            "prior": [num(v) for v in b.loc[t]],
            "market": [
                SECTOR[t],
                num(u.sector),
                num(u.r5),
                num(u.r20),
                num(u.r65),
                num(u.vol),
                num(u.volume, 1),
            ],
            **info,
            "fund": [
                row.filed,
                row.source,
                num(row.rev),
                num(row.sales),
                num(row.accel),
                num(row.lead, 1),
                num(row.customer, 1),
                num(row.valueRatio, 1),
                num(row.bearRatio, 1),
            ],
            "supply": supply(row).split("\nStatement ")[0][:720],
        }
    u = x.iloc[0]
    report = {
        "as_of": day,
        "targets": TARGETS,
        "recent_15m": [num(v) for v in base],
        "broad_large_nonfinancial_close_up_pct": num(market.rate.mean()),
        "history_last_exit": past.exit.max(),
        "analogue_rates": ref,
        "macro": [
            num(u.market),
            num(u.qqq),
            num(u.breadth),
            num(u.vix, 1),
            num(u.slope, 1),
            num(u.credit),
            num(u.dollar),
        ],
        "stocks": records,
    }
    return json.dumps(
        report, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
