"""Rebuild signal-time market and SEC evidence without using portfolio outcomes."""

from functools import lru_cache

import numpy as np
import pandas as pd

from .ggroup25 import DATES
from .v20 import _read

SECTOR = {
    t: etf
    for etf, names in {
        "XLE": "XOM",
        "XLB": "SCCO",
        "XLI": "GE ADP UBER",
        "XLY": "TSLA NKE MCD AMZN",
        "XLP": "WMT KO PG",
        "XLV": "UNH LLY",
        "XLF": "JPM BRK.A PGR",
        "XLK": "MSFT AAPL NVDA",
        "XLC": "TMUS GOOGL",
        "XLU": "NEE",
        "XLRE": "WELL CBRE",
    }.items()
    for t in names.split()
}
FEATURES = [
    "r5",
    "r20",
    "r65",
    "vol",
    "volume",
    "market",
    "sector",
    "vix",
    "slope",
    "credit",
    "dollar",
]
LOCK = DATES[0]


@lru_cache(maxsize=2)
def prices(day):
    if day not in DATES:
        raise ValueError("Unknown research date")
    data = _read("event-prices.csv.gz")
    data = data[data.date <= day]
    frames = [
        data.pivot(index="date", columns="ticker", values=k).sort_index()
        for k in ["Open", "Close", "Volume"]
    ]
    idx = frames[1]["SPY"].dropna().index
    if idx[-1] != day or not set(SECTOR) <= set(frames[1]):
        raise ValueError("Incomplete research prices")
    return tuple(x.reindex(idx) for x in frames)


@lru_cache(maxsize=2)
def features(day):
    _, c, v = prices(day)

    def pct(k):
        return c.pct_change(k, fill_method=None)

    five, month, quarter = pct(5), pct(20), pct(65)
    vol = pct(1).rolling(20).std() * np.sqrt(252)
    ratio = v.rolling(5).mean() / v.shift(5).rolling(20).mean()
    frames = []
    for symbol, sector in SECTOR.items():
        x = pd.DataFrame(
            {
                "ticker": symbol,
                "r5": five[symbol],
                "r20": month[symbol],
                "r65": quarter[symbol],
                "vol": vol[symbol],
                "volume": ratio[symbol],
                "market": month.SPY,
                "sector": month[sector] - month.SPY,
                "vix": c["^VIX"],
                "slope": c["^TNX"] - c["^IRX"],
                "credit": month.HYG - month.IEF,
                "dollar": month.UUP,
                "yield10": c["^TNX"],
                "bill": c["^IRX"],
                "qqq": month.QQQ,
                "breadth": month[list(SECTOR)].gt(0).mean(axis=1),
            }
        )
        frames.append(x)
    return pd.concat(frames).reset_index().replace([np.inf, -np.inf], np.nan)


@lru_cache(maxsize=1)
def history():
    """All model fitting is locked before the first evaluation entry, even in December."""
    o, c, _ = prices(LOCK)
    days = c.index.to_series().groupby(c.index.str[:7]).last().tolist()
    x = features(LOCK)
    x = x[x.date.isin(days) & x.date.ge("2018-07")].dropna(subset=FEATURES).copy()
    x = x.set_index(["date", "ticker"])
    names = list(SECTOR)
    entry = o[names].shift(-1)
    for horizon in (20, 65, 252, 504):
        end = o[names].shift(-1 - horizon)
        if horizon in (20, 65):
            ret = end / entry - 1
            if horizon == 65:
                ret = ret.sub(o.QQQ.shift(-66) / o.QQQ.shift(-1) - 1, axis=0)
            label = ret.gt(0).where(ret.notna())
            x["y" + str(horizon)] = label.stack().reindex(x.index).astype(float)
        else:
            peak = c[names].rolling(horizon).max().shift(-horizon) / entry - 1
            x["peak" + str(horizon)] = peak.where(end.notna()).stack().reindex(x.index)
        x["exit" + str(horizon)] = x.index.get_level_values("date").map(
            c.index.to_series().shift(-1 - horizon)
        )
    train = x.reset_index().dropna(subset=["y20"]).sort_values(["date", "ticker"])
    if train.exit20.max() > LOCK or len(train) < 1000 or not (train.date < train.exit20).all():
        raise ValueError("Invalid historical target window")
    return train


def _logit(train, query):
    """Regularized logistic fit. Transform using only the training vintage."""
    a = train[FEATURES].to_numpy(float)
    b = query[FEATURES].to_numpy(float)
    center, scale = a.mean(axis=0), a.std(axis=0).clip(1e-8)

    def design(m):
        return np.column_stack((np.ones(len(m)), np.clip((m - center) / scale, -3, 3)))

    a, b = design(a), design(b)
    y = train.y20.to_numpy(float)
    w = np.zeros(a.shape[1])
    penalty = np.diag([0.0] + [len(a) * 0.15] * (len(w) - 1))
    for _ in range(12):
        p = 1 / (1 + np.exp(-a @ w))
        step = np.linalg.solve(
            a.T @ ((p * (1 - p))[:, None] * a) + penalty, a.T @ (y - p) - penalty @ w
        )
        w += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return 1 / (1 + np.exp(-b @ w))


@lru_cache(maxsize=1)
def reliability():
    """Annual forward folds, purged by exit. Smooth score bins toward the historical rate."""
    h = history()
    folds = []
    for year in range(2022, 2027):
        start = f"{year}-01-01"
        training = h[h.exit20 < start]
        hold = h[h.date.str.startswith(str(year))].copy()
        if hold.empty:
            continue
        hold["raw"] = _logit(training, hold)
        hold["fit_end"] = training.exit20.max()
        folds.append(hold)
    return pd.concat(folds, ignore_index=True)


def calibrated(raw):
    past = reliability()
    # Kernel around this score, with fixed bandwidth and 100 pooled pseudocases.
    w = np.exp(-0.5 * ((past.raw - raw) / 0.04) ** 2)
    return (w @ past.y20 + 100 * history().y20.mean()) / (w.sum() + 100)


@lru_cache(maxsize=2)
def panel(day):
    x = features(day)
    today = x[x.date == day].set_index("ticker").copy()
    if len(today) != 25 or not np.isfinite(today[FEATURES].to_numpy()).all():
        raise ValueError("Missing market context")
    today["raw"] = _logit(history(), today)
    today["prior"] = today.raw.map(calibrated)
    return today


def reaction(day, symbol, event):
    """Last close strictly before acceptance. Never use a future close for a late filing."""
    _, c, v = prices(day)
    accepted = pd.Timestamp(event.accepted_et).tz_convert("America/New_York")
    ds = accepted.date().isoformat()
    if ds > day or event.filed > day or event.period > event.filed:
        raise ValueError("Future release")
    # GGROUP observation dates use US regular sessions. Nov 27 was a half-day.
    cutoff = 13 if ds == "2026-11-27" else 16
    i = c.index.searchsorted(ds, side="right" if accepted.hour >= cutoff else "left") - 1
    n = len(c) - i - 1
    if i < 20 or n <= 0:
        return None
    etf = SECTOR[symbol]

    def change(j, k, col):
        return c[col].iat[k] / c[col].iat[j] - 1

    r = change(i, -1, symbol)
    values = {
        "before": change(i - 5, i, symbol),
        "first": change(i, i + 1, symbol),
        "post": r,
        "vs_spy": r - change(i, -1, "SPY"),
        "vs_sector": r - change(i, -1, etf),
        "volume": v[symbol].iat[i + 1] / v[symbol].iloc[i - 19 : i + 1].mean(),
    }
    if not np.isfinite(list(values.values())).all():
        raise ValueError("Invalid event window")
    return dict(start=c.index[i], first_day=c.index[i + 1], sessions=n, **values)


@lru_cache(maxsize=1)
def releases():
    frame = _read("event-sec.csv.gz")
    if len(frame) != 100 or not set(frame.kind) == {"financial", "earnings"}:
        raise ValueError("Expected a filing and an earnings event for every case")
    return frame.set_index(["date", "ticker", "kind"], verify_integrity=True)


def event_for(row, kind):
    item = releases().loc[(row.date, row.ticker, kind)]
    if kind == "financial" and (item.accession != row.source or item.filed != row.filed):
        raise ValueError("Financial statement vintage mismatch")
    return item, reaction(row.date, row.ticker, item)


@lru_cache(maxsize=1)
def historical_signals():
    h = history()
    a = _read("event-fundamentals.csv.gz")
    if not a.filed.lt(a.date).all() or not a.date.lt(LOCK).all():
        raise ValueError("Invalid fundamental vintage")
    return h.merge(a, on=["date", "ticker"], validate="one_to_one")


def analogues(today):
    h = history()
    hist = h[FEATURES]
    distance = (((hist - today[FEATURES].astype(float)) / hist.std()) ** 2).mean(axis=1)
    # Limit repeated observations of the same market shock.
    near = h.loc[distance.sort_values().index].groupby("date", sort=False).head(5).head(150)
    return near


def rate(values):
    y = values.dropna()
    return f"{int(y.sum())}/{len(y)} ({y.mean():.1%})" if len(y) else "unknown"


def base_text(row):
    x = panel(row.date).loc[row.ticker]
    near = analogues(x)
    h = history()
    a = historical_signals()
    pos = a[(a.rev > 0) & (a.sales > 0)]
    long = []
    for days in (252, 504):
        peak = near["peak" + str(days)].dropna()
        long.append(f"{days} sessions +30% / +100% touch: {rate(peak >= 0.30)} / {rate(peak >= 1)}")
    return (
        f"PRIOR | 20-session positive adjusted open-to-open prior {x.prior:.2%}. "
        f"Raw ridge {x.raw:.2%}, forward calibration through {h.exit20.max()}. "
        f"Historical GGROUP up {rate(h.y20)}. Similar regimes up {rate(near.y20)}. "
        f"Historical positive EPS revision AND sales forecast up {rate(pos.y20)} "
        "(partial F1 coverage, small non-independent sample; descriptive only).\n"
        f"LONG | Similar cases beating QQQ over 65 sessions {rate(near.y65)}. "
        + "; ".join(long)
        + ". These use only completed windows and are separate objectives."
    )


def market_text(row):
    x = panel(row.date).loc[row.ticker]
    if abs(x.r20 - row.r20) > 0.0001:
        raise ValueError("Trailing returns disagree")
    return (
        f"TREND | Adjusted close changes 5/20/65 sessions {x.r5:+.2%}/{x.r20:+.2%}/{x.r65:+.2%}. "
        f"20-session annualized volatility {x.vol:.2%}. Volume latest 5 vs prior 20: {x.volume:.2f}x.\n"
        f"MARKET | Trailing 20 SPY {x.market:+.2%}, QQQ {x.qqq:+.2%}, {SECTOR[row.ticker]} "
        f"{x.sector + x.market:+.2%}, GGROUP gainers {x.breadth:.0%}. "
        f"Relative to industry ETF {x.r20 - x.market - x.sector:+.2%}p.\n"
        f"MACRO | VIX {x.vix:.2f}, Treasury 10y {x.yield10:.3f}% and bill {x.bill:.3f}%, "
        f"20-session HYG minus IEF {x.credit:+.2%}p, UUP {x.dollar:+.2%}. "
        "Market proxies only. Do not infer economic releases."
    )


def event_text(row, kind):
    e, r = event_for(row, kind)
    prefix = (
        f"{kind.upper()} | {e.form} {e.accession} period {e.period}, accepted ET {e.accepted_et}."
    )
    if r is None:
        return prefix + " No post-release close observed."
    return (
        prefix + f" Prior close {r['start']}, preceding five sessions {r['before']:+.2%}. "
        f"First reaction session {r['first_day']} {r['first']:+.2%}, "
        f"volume / preceding 20-day mean {r['volume']:.2f}x. "
        f"Prior close through analysis close ({r['sessions']} sessions) {r['post']:+.2%}, "
        f"vs SPY {r['vs_spy']:+.2%}p, vs {SECTOR[row.ticker]} {r['vs_sector']:+.2%}p."
    )
