"""US book construction after forecasts are frozen. No realized price inputs."""

import numpy as np

from .research import DIRECTION, ReviewedTarget, evidence
from .v20 import _read

POLICIES = ("auto", "legacy", "bounded", "review")
MAX_TILT = 0.20


def resolve_policy(decisions, allocation):
    if allocation not in POLICIES:
        raise ValueError(f"Choose one of {POLICIES}")
    if decisions is None:
        if allocation != "auto":
            raise ValueError("A sizing policy requires forecasts")
        return "reference"
    typed = {isinstance(t, ReviewedTarget) for t in decisions.values()}
    if len(typed) > 1:
        raise ValueError("Cannot mix archived and reviewed forecasts")
    if allocation == "review" and typed != {True}:
        raise ValueError("Review requires a review_code column")
    if allocation == "auto":
        return "review" if typed == {True} else "legacy"
    return allocation


def _project(book, tilt, v17, edges):
    """Fund additions only from reductions. Never scale unchanged positions up."""
    base = book.weight.to_numpy(float)
    anchor = base * (1 + np.minimum(tilt, 0))
    limit = np.where(book.quality.eq(1) | book.matched.eq(0), 0.05, 0.08)
    if v17:
        both = book.priceOK_B.eq(1) & book.safe.eq(1)
        limit = np.minimum(limit, np.where(book.weak.eq(1), 0.025, np.where(both, 0.08, 0.0625)))
    if not np.isfinite(base).all() or (base < 0).any() or (base > limit + 1e-8).any():
        raise ValueError("Invalid reference weights")
    plus = np.minimum(base * np.maximum(tilt, 0), np.maximum(limit - anchor, 0))

    def constrain(coeff, cap):
        # Nonnegative coefficients mean later cuts preserve earlier constraints.
        room = cap - anchor @ coeff
        if room < -1e-8:
            raise ValueError("Reference violates a portfolio constraint")
        want = plus @ coeff
        if want > max(0, room):
            plus[coeff > 0] *= max(0, room) / want

    if v17:
        constrain(book.weak.to_numpy(bool), 0.25)
    for field in ("bm", "end"):
        for label in book[field].unique():
            mask = book[field].eq(label).to_numpy(bool)
            count = np.count_nonzero(mask & (base > 0))
            constrain(mask, 0.25 if v17 else max(0.30, 0.05 * count))
    for _, links in edges.groupby("buyer"):
        shares = links.groupby("ticker").pct.sum()
        constrain(book.ticker.map(shares).fillna(0).to_numpy(float) / 100, 0.01)
    constrain(np.ones(len(base)), min(base.sum(), 1.0))
    return anchor + plus


def allocate(strategy, book, targets, policy):
    """Return actual long weights and an audit label in the original book order."""
    if policy == "reference":
        return book.weight.to_numpy(), ["reference"] * len(book)
    signal = np.array([t.weight for t in targets])
    if policy == "legacy":
        return book.weight.to_numpy() * np.maximum(signal, 0), ["legacy"] * len(book)
    if policy not in ("bounded", "review"):
        raise ValueError("Resolve allocation policy first")
    tilt = np.clip(signal, -MAX_TILT, MAX_TILT)
    notes = []
    for i, (row, target) in enumerate(zip(book.itertuples(), targets, strict=True)):
        if row.weight == 0:
            note = "unselected"
        elif signal[i] == 0:
            note = "neutral"
        elif policy == "bounded":
            note = "bounded"
        elif target.review_code == "NONE":
            note = "abstain"
        elif target.review_code not in evidence(row):
            note = "unsupported"
        elif DIRECTION[target.review_code] * signal[i] < 0:
            note = "disagree"
        else:
            note = "confirmed"
        if note not in ("confirmed", "bounded"):
            tilt[i] = 0
        notes.append(note)
    edges = _read("customers.csv")
    edges = edges[edges.date.eq(book.date.iat[0])]
    weights = _project(book, tilt, strategy.startswith("v17b1"), edges)
    for i in np.flatnonzero(weights < book.weight.to_numpy() * (1 + tilt) - 1e-10):
        notes[i] = "capped"
    return weights, notes
