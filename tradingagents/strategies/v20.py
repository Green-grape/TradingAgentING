"""Frozen US F1 V20, from dated cross-sectional inputs to long-only weights."""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).with_name("data")
SNAPSHOT = "2026-12-30"


def _read(name):
    # Preserve floating-point ties and ticker symbols such as NA.
    return pd.read_csv(
        DATA / name, keep_default_na=False, na_values=[""], float_precision="round_trip"
    )


def _rank(series):
    return ((series.rank() - 0.5) / series.count()).fillna(0.5)


def demand(frame):
    """Score a single, complete universe before eligibility or turnover filters."""
    if frame.date.nunique() != 1 or frame.issuer.duplicated().any():
        raise ValueError("Expected one cross-section with unique issuers")
    x = frame.copy()
    strength = (_rank(x.custSales) + _rank(x.custAccel) + _rank(x.custCap)) / 3
    x["customer"] = (strength + 0.20 * x.direct.fillna(0)).clip(0, 1)
    breadth = x.sales.gt(0).groupby(x.sic).transform("mean")
    x["D"] = (
        25 * x.customer
        + 20 * _rank(x.sales)
        + 15 * _rank(x.lead)
        + 10 * _rank(x.accel)
        + 10 * _rank(breadth)
        + 15 * _rank(x.rev)
        + 5 * _rank(x.r20)
    )
    ok = (
        x.alive.eq(1)
        & x.sales.gt(0)
        & (x.customer.gt(0.50) | x.lead.gt(0))
        & (x.rev.isna() | x.rev.ge(-0.02))
        & x.r20.gt(-0.10)
    )
    return x.loc[ok].copy()


def _choose(pool, prior, *, allow_cash=False):
    ranked = pool[pool.liquid.eq(1)].sort_values(["D", "issuer"], ascending=[False, True])
    keep = ranked.head(40)
    keep = keep[keep.issuer.isin(prior)]
    sic, end = Counter(), Counter()
    selected = []
    for row in pd.concat([keep, ranked.drop(keep.index)]).itertuples():
        if sic[row.sic] >= 4 or end[row.end] >= 6:
            continue
        selected.append(row.Index)
        sic[row.sic] += 1
        end[row.end] += 1
        if len(selected) == 20:
            break
    if len(selected) == 20 or (allow_cash and selected):
        picks = pool.loc[selected].copy()
        picks["retained"] = picks.index.isin(keep.index)
        return picks
    raise ValueError("Fewer than 20 eligible names after liquidity and group limits")


def _bounded(raw, total, upper):
    """Water-fill in proportion to raw scores until the budget or caps bind."""
    weights = np.zeros(len(raw))
    for _ in range(len(raw) + 1):
        active = (raw > 0) & (weights < upper)
        if total <= 1e-12 or not active.any():
            break
        proposal = raw[active] * (total / raw[active].sum())
        add = np.minimum(proposal, upper[active] - weights[active])
        weights[active] += add
        total -= add.sum()
    return weights


def _fill(raw, limits, groups, initial=None, frozen=None):
    """Increase positions proportionally until any issuer or group cap binds."""
    weights = np.zeros(len(raw)) if initial is None else initial.copy()
    active = raw > 0
    if frozen is not None:
        active &= ~frozen
    for _ in range(len(raw) + 1):
        left = 1 - weights.sum()
        if left < 1e-10 or not active.any():
            break
        step = raw * active
        step *= left / step.sum()
        ratio = np.full(len(raw), np.inf)
        np.divide(limits - weights, step, out=ratio, where=active)
        for group in groups:
            capacity = np.maximum(0.30, 0.05 * np.bincount(group))
            room = capacity - np.bincount(group, weights=weights)
            want = np.bincount(group, weights=step)
            ratio[active] = np.minimum(ratio[active], room[group[active]] / want[group[active]])
        fraction = np.clip(ratio.min(), 0, 1)
        weights += step * fraction
        active &= ratio > fraction + 1e-12
    return weights


def _allocate(picks, caps, edges, *, allow_cash=False):
    # Tilt inverse volatility by valuation checks, sector strength and risk-peer upside.
    flags = picks.MRD.eq(0).astype(int) + picks.passB.eq(0).astype(int)
    raw = 0.5**flags * 0.75**picks.quality / picks.vol.clip(0.16, 0.65).fillna(0.65)
    raw *= 0.80 + 0.40 * picks.A.rank(pct=True)
    raw *= 0.80 + 0.40 * picks.neutral.rank(pct=True)
    raw *= 1 - 0.50 * picks.danger.rank(pct=True)
    band = picks.band.to_numpy(int)
    budget = _bounded(caps, 1, 0.10 * np.bincount(band, minlength=4))
    base = np.zeros(len(picks))
    for bucket in np.unique(band):
        mask = band == bucket
        base[mask] = _bounded(raw.to_numpy()[mask], budget[bucket], np.full(mask.sum(), 0.10))

    limits = np.where(picks.quality.eq(1) | picks.matched.eq(0), 0.05, 0.08)
    groups = [pd.factorize(picks[field])[0] for field in ("bm", "end")]
    weights = _fill(base, limits, groups)
    if not allow_cash and weights.sum() < 1 - 1e-9:
        # Overlapping caps may block proportional filling. Use the frozen projection.
        from scipy.optimize import minimize

        matrix = np.array([g == k for g in groups for k in np.unique(g)], dtype=float)
        result = minimize(
            lambda w: np.sum((w - base / base.sum()) ** 2),
            np.full(20, 0.05),
            method="SLSQP",
            bounds=[(0, lim) for lim in limits],
            constraints=[
                {"type": "eq", "fun": lambda w: w.sum() - 1},
                {
                    "type": "ineq",
                    "fun": lambda w: np.maximum(0.30, 0.05 * matrix.sum(1)) - matrix @ w,
                },
            ],
            options={"ftol": 1e-12},
        )
        if not result.success:
            raise ValueError("Infeasible V20 allocation")
        weights = result.x

    # A named customer's indirect exposure is capped at 1% of the whole book.
    exposures = {}
    penalty = np.zeros(len(picks))
    positions = {ticker: k for k, ticker in enumerate(picks.ticker)}
    for edge in edges.itertuples():
        if edge.ticker not in positions:
            continue
        i = positions[edge.ticker]
        share = edge.pct / 100
        exposures.setdefault(edge.buyer, np.zeros(len(picks)))[i] = share
        penalty[i] += 0.5 * share * (share + edge.severity)
    if exposures:
        matrix = np.stack(list(exposures.values()))
        reduced = weights * (1 - np.clip(penalty, 0, 0.5))
        cut = np.minimum(1, 0.01 / (matrix @ reduced))
        reduced *= np.where(matrix > 0, cut[:, None], 1).min(axis=0)
        weights = _fill(weights, limits, groups, reduced, reduced < weights - 1e-13)
        if (matrix @ weights > 0.01000001).any():
            raise ValueError("Customer exposure exceeded")
    for group in groups:
        if (
            np.bincount(group, weights=weights) > np.maximum(0.30, 0.05 * np.bincount(group)) + 1e-8
        ).any():
            raise ValueError("Group cap exceeded")
    if (
        (not allow_cash and not np.isclose(weights.sum(), 1, rtol=0, atol=1e-8))
        or not np.isfinite(weights).all()
        or weights.sum() > 1 + 1e-8
        or (weights <= 0).any()
        or (weights > limits + 1e-8).any()
    ):
        raise ValueError("Incomplete or over-limit V20 allocation")
    return weights


def select(pool, caps, edges, prior=(), *, allow_cash=False):
    """Select from a single eligible vintage. Rank risk peers before liquidity."""
    pool = pool.reset_index(drop=True)
    caps = np.asarray(caps, dtype=float)
    if (
        pool.date.nunique() != 1
        or pool.date.isna().any()
        or pool.issuer.duplicated().any()
        or pool.ticker.duplicated().any()
        or pool[["issuer", "ticker", "bm", "sic", "end"]].isna().any().any()
        or not pool.band.isin(range(4)).all()
        or caps.shape != (4,)
        or not np.isclose(caps.sum(), 1)
        or (caps <= 0).any()
    ):
        raise ValueError("Invalid V20 cross-section or capitalisation bands")
    if (
        not pool.D.between(0, 100).all()
        or not pool[["A", "B", "pdown252", "pdown504"]]
        .apply(lambda col: col.between(0, 1))
        .all()
        .all()
        or not pool[["quality", "matched", "MRD", "passB", "alive", "liquid"]]
        .isin([0, 1])
        .all()
        .all()
    ):
        raise ValueError("Invalid V20 scores or controls")
    day = pool.date.iat[0]
    if (
        not edges.date.eq(day).all()
        or not edges.filed.le(day).all()
        or edges.duplicated(["ticker", "buyer"]).any()
        or not edges.pct.between(0, 100, inclusive="right").all()
        or not edges.severity.between(0, 1).all()
    ):
        raise ValueError("Invalid or out-of-date customer exposure")
    pool["danger"] = (pool.pdown252 + pool.pdown504) / 2
    decile = ((pool.danger.rank(pct=True) - 1e-8) * 10).astype(int)
    pool["neutral"] = pool.B.groupby(decile).rank(pct=True)
    picks = _choose(pool, prior, allow_cash=allow_cash)
    picks["weight"] = _allocate(picks, caps, edges, allow_cash=allow_cash)
    picks = picks.sort_values(["D", "issuer"], ascending=[False, True]).reset_index(drop=True)
    picks["rank"] = np.arange(1, len(picks) + 1)
    return picks


def books(through=None):
    """Replay eligible monthly books to date, or compute the independent daily screen."""
    sessions = _read("sessions.csv")
    links = _read("customers.csv")
    if through is not None and through not in sessions.date.values:
        raise ValueError(f"No exact V20 signal for {through}")
    if through == SNAPSHOT:
        sessions = sessions[sessions.date == SNAPSHOT]
    else:
        sessions = sessions[sessions.date < SNAPSHOT]
        if through is not None:
            sessions = sessions[sessions.date <= through]
    prior = set()
    if through != SNAPSHOT:
        opening = _read("opening.csv")
        if not opening.date.eq(sessions.date.iat[0]).all() or opening.issuer.nunique() != 20:
            raise ValueError("Invalid V20 opening book")
        prior = set(opening.issuer)
    for file, rows in sessions.groupby("file", sort=False):
        frame = _read(file)
        for session in rows.itertuples(index=False, name=None):
            day, *shares, count, _ = session
            pool = frame[frame.date == day]
            if len(pool) != count:
                raise ValueError(f"Incomplete V20 inputs for {day}")
            if day == SNAPSHOT:
                pool = demand(pool)
            picks = select(pool, shares, links[links.date == day], prior)
            prior = set(picks.loc[picks.alive.eq(1), "issuer"])
            yield picks


def screen(day=SNAPSHOT):
    """Return the exact dated top 20 without consulting outcomes or an LLM."""
    for picks in books(day):
        if picks.date.iat[0] == day:
            return picks
    raise ValueError(f"No V20 signal for {day}")
