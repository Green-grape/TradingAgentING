"""GGROUP experiment. Forecast every member before applying the trading constraints."""

import numpy as np

from . import v17b1, v20
from .v20 import _read

DATES = ("2026-10-30", "2026-11-30")


def _signals(name):
    members = _read("ggroup.csv")
    data = _read("ggroup25.csv.gz")
    if len(members) != 25 or members.issuer.nunique() != 25 or members.ticker.nunique() != 25:
        raise ValueError("Expected 25 distinct GGROUP constituents")
    data = data.merge(members, on=["issuer", "ticker"], how="left", validate="many_to_one")
    if (
        len(data) != 50
        or data.duplicated(["date", "ticker"]).any()
        or not data.date.isin(DATES).all()
        or not (data.extended + data.v20_covered).eq(1).all()
        or not data.filed.lt(data.date).all()
        or not data.period.le(data.filed).all()
    ):
        raise ValueError("Incomplete, duplicated or late GGROUP evidence")
    # Each strategy retains its own native price series and EPS vintage.
    suffix = "_" + name
    other = "_v20" if name == "v17b1" else "_v17b1"
    data = data.drop(columns=[s for s in data if s.endswith(other)])
    return data.rename(columns=lambda s: s.removesuffix(suffix))


class Experiment:
    SNAPSHOT = DATES[-1]

    def __init__(self, name):
        self.name = name

    def books(self, through=None):
        if through is not None and through not in DATES:
            raise ValueError("Unknown GGROUP date")
        data = _signals(self.name)
        caps = _read("sessions.csv").set_index("date")
        links = _read("customers.csv")
        prior = set()
        for day in DATES:
            if through is not None and day > through:
                break
            book = data.loc[data.date.eq(day)].copy()
            shares = caps.loc[day, ["0", "1", "2", "3"]].to_numpy(float)
            if self.name == "v20":
                pool = book[book.eligible.eq(1)]
                picks = v20.select(pool, shares, links[links.date.eq(day)], prior, allow_cash=True)
            else:
                book["score"] = 75 * book.dRank + 25 * book.aRank
                picks = v17b1._choose(book[book.eligible.eq(1)], prior, allow_cash=True)
                picks["weight"] = v17b1._size(picks, shares)
            prior = set(picks.issuer)
            book["weight"] = book.issuer.map(picks.set_index("issuer").weight).fillna(0)
            if (
                len(book) != 25
                or not np.isfinite(book.weight).all()
                or not book.weight.between(0, 0.080000001).all()
                or book.weight.sum() > 1.000000001
            ):
                raise ValueError("GGROUP portfolio violates a limit")
            yield book.sort_values("ticker").reset_index(drop=True)

    def screen(self, day=SNAPSHOT):
        return next(book for book in self.books(day) if book.date.iat[0] == day)
