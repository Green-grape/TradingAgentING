"""V17B.1 continuous book. Inputs are eligible rows and frozen cross-sectional ranks."""

import numpy as np
import pandas as pd

from .v20 import _bounded, _read

SNAPSHOT = "2026-12-29"
COUNTS = {"2026-10-30": 836, "2026-11-30": 791, SNAPSHOT: 880}
# Independent Dec 29 vintage. The market-cap bands for the two historical dates are shared.
SNAPSHOT_CAPS = np.array(
    [0.8383627468207242, 0.11685322047249722, 0.04090022421527343, 0.0038838084915051854]
)


def _choose(frame, prior, *, allow_cash=False):
    frame = frame.assign(score=75 * frame.dRank + 25 * frame.aRank)
    order = frame.sort_values(["score", "issuer"], ascending=[False, True])
    keep = order.head(40)
    keep = keep[keep.issuer.isin(prior)]
    candidates = pd.concat([keep, order.drop(keep.index)])
    selected, counts, weak = [], {}, 0
    for ceiling in (10, 20):
        for row in candidates.itertuples():
            if row.Index in selected or counts.get(row.sic, 0) >= 4:
                continue
            if row.weak and weak >= ceiling:
                continue
            selected.append(row.Index)
            weak += int(row.weak)
            counts[row.sic] = counts.get(row.sic, 0) + 1
            if len(selected) == 20:
                return order.loc[selected].copy()
    if selected and allow_cash:
        return order.loc[selected].copy()
    raise ValueError("Insufficient V17B.1 candidates")


def _size(picks, caps):
    raw = 0.75**picks.quality / picks.vol.clip(0.16, 0.65).fillna(0.65)
    band = picks.band.to_numpy(int)
    budget = _bounded(caps, 1, 0.10 * np.bincount(band, minlength=4))
    base = np.zeros(len(picks))
    for bucket in np.unique(band):
        mask = band == bucket
        base[mask] = _bounded(raw.to_numpy()[mask], budget[bucket], np.full(mask.sum(), 0.10))

    both = picks.priceOK_B.eq(1) & picks.safe.eq(1)
    limit = np.minimum(
        np.where(picks.quality.eq(1) | picks.matched.eq(0), 0.05, 0.08),
        np.where(picks.weak.eq(1), 0.025, np.where(both, 0.08, 0.0625)),
    )
    groups = [picks.weak.to_numpy(bool)]
    for field in ("bm", "end"):
        groups.extend(picks[field].eq(k).to_numpy(bool) for k in picks[field].unique())

    # Stop allocating to each saturated group. The residual can stay in cash.
    weights = np.zeros(len(picks))
    active = base > 0
    while active.any() and weights.sum() < 1 - 1e-10:
        step = base * active
        step *= (1 - weights.sum()) / step.sum()
        ratio = np.divide(limit - weights, step, out=np.full(len(picks), np.inf), where=active)
        for group in groups:
            want = step[group].sum()
            if want > 0:
                ratio[group] = np.minimum(ratio[group], (0.25 - weights[group].sum()) / want)
        fraction = np.clip(ratio.min(), 0, 1)
        weights += step * fraction
        active &= ratio > fraction + 1e-12
    return weights


def books(through=None):
    if through is not None and through not in COUNTS:
        raise ValueError("Unknown V17B.1 signal date")
    prior = set(_read("v17b1-prior.csv").issuer)
    data = _read("v17b1-scores.csv.gz")
    sessions = _read("sessions.csv").set_index("date")
    for day, count in COUNTS.items():
        if day > (through or "2026-11-30"):
            break
        frame = data[data.date == day]
        if len(frame) != count or frame.issuer.nunique() != count or len(prior) != 20:
            raise ValueError(f"Incomplete V17B.1 book for {day}")
        if not frame.dRank.between(0, 1).all() or not frame.aRank.between(0, 1).all():
            raise ValueError("Invalid V17B.1 percentiles")
        caps = (
            SNAPSHOT_CAPS
            if day == SNAPSHOT
            else sessions.loc[day, ["0", "1", "2", "3"]].to_numpy(float)
        )
        picks = _choose(frame, prior)
        picks["weight"] = _size(picks, caps)
        prior = set(picks.issuer)
        yield picks.sort_values(["score", "issuer"], ascending=[False, True]).reset_index(drop=True)


def screen(day=SNAPSHOT):
    return next(book for book in books(day) if book.date.iat[0] == day)
