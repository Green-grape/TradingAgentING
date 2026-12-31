"""Isolated outcome evaluation. The screen and agent prompts never read these inputs."""

import numpy as np
import pandas as pd

from .strategy import _read, books


def replay(fee=0.001, *, decisions=None):
    """Rebuild the frozen book at next-session closes with one-way net trade costs."""
    if not 0 <= fee < 0.5:
        raise ValueError("Invalid one-way fee")
    # Fix every selection first. Outcome coverage must never influence selection.
    portfolios = list(books())
    if decisions is not None:
        expected = {(r.date, r.ticker) for p in portfolios for r in p.itertuples()}
        if set(decisions) != expected:
            raise ValueError("Expected exactly one agent decision per dated selection")
        for picks in portfolios:
            weights = np.asarray(
                [decisions[r.date, r.ticker] for r in picks.itertuples()], dtype=float
            )
            if not np.isfinite(weights).all() or (np.abs(weights) > 1).any():
                raise ValueError("Missing or invalid agent target_weight")
            # A veto or reduction stays in cash. No increase can break a V20 cap.
            picks["weight"] = np.clip(weights, 0, picks.weight.to_numpy())
    paths = _read("held-paths.csv.gz").set_index(["date", "issuer"], verify_integrity=True)
    result = _read("benchmarks.csv").set_index("date", verify_integrity=True)
    calendar = result.index
    nav = np.ones(len(calendar))
    # Carry the opening portfolio to the first fill. Its first-day returns stay
    # on this side of the selection boundary, including for the opening names.
    opening = _read("opening.csv").set_index("issuer", verify_integrity=True)
    move = _read("opening-move.csv").set_index("issuer", verify_integrity=True)
    if (
        not opening.date.eq(calendar[0]).all()
        or not move.day.eq(calendar[1]).all()
        or set(move.index) != set(opening.index)
        or not np.isclose(opening.weight.sum(), 1)
        or not move.relative.gt(0).all()
    ):
        raise ValueError("Invalid V20 first-session carry")
    previous = opening.weight * move.relative
    nav[1] = previous.sum()
    previous /= nav[1]
    next_entry = 1
    for picks in portfolios:
        signal = picks.date.iat[0]
        held = paths.loc[signal].reindex(picks.issuer)
        entry = calendar.get_loc(held.entry.iat[0])
        stop = calendar.get_loc(held.stop.iat[0])
        if (
            entry != next_entry
            or calendar[entry - 1] != signal
            or stop <= entry
            or held.entry.nunique(dropna=False) != 1
            or held.stop.nunique(dropna=False) != 1
        ):
            raise ValueError(f"Non-contiguous V20 execution window at {signal}")
        next_entry = stop
        days = np.arange(stop - entry + 1)
        movement = held[[f"d{k}" for k in days]].to_numpy(dtype=float, copy=True)
        if not np.isfinite(movement).all() or not (movement[:, 0] == 1).all():
            raise ValueError(f"Missing or invalid V20 path at {signal}")
        exit_day = held["exit"].to_numpy()
        sold = exit_day >= 0
        movement *= np.where(sold[:, None] & (days >= exit_day[:, None]), 1 - fee, 1)
        target = picks.set_index("issuer").weight
        turnover = target.sub(previous, fill_value=0).abs().sum()
        cash = max(0.0, 1.0 - target.sum()) if decisions is not None else 0.0
        values = movement.T @ target.to_numpy() + cash
        nav[entry : stop + 1] = nav[entry] * (1 - fee * turnover) * values
        previous = (target * movement[:, -1] / values[-1]).where(~sold, 0)
    if next_entry != len(nav) - 1:
        raise ValueError("Missing final V20 window")
    nav[-1] *= 1 - fee * previous.sum()
    result.insert(0, "V20" if decisions is None else "Agent", nav)
    result.index = pd.to_datetime(calendar)
    return result


def metrics(nav):
    """Decimal returns, daily sample volatility, 252 sessions, risk-free rate zero."""
    daily = nav.pct_change().iloc[1:]
    multiple = nav.iloc[-1] / nav.iloc[0]
    return pd.DataFrame(
        {
            "return": multiple - 1,
            "Sharpe0": daily.mean() / daily.std() * np.sqrt(252),
            "MDD": (nav / nav.cummax() - 1).min(),
        }
    )


def monthly(nav):
    """Calendar returns including the move from the prior close on each first session."""
    last = nav.groupby(nav.index.to_period("M")).last()
    return last.pct_change().iloc[1:]
