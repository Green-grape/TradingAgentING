"""Restrict the frozen V20 signal universe to the project's GGROUP Top1 list."""

from . import v20
from .v20 import _read

SNAPSHOT = "2026-11-30"
COUNTS = {"2026-10-30": 8, SNAPSHOT: 9}


def books(through=None):
    if through is not None and through not in COUNTS:
        raise ValueError("Unknown GGROUP signal date")
    members = _read("ggroup.csv")
    if len(members) != 25 or members.ticker.nunique() != 25 or members.issuer.nunique() != 25:
        raise ValueError("Expected 25 GGROUP tickers and issuers")
    eligible = _read("signals.csv.gz")
    links = _read("customers.csv")
    sessions = _read("sessions.csv").set_index("date")
    prior = set()
    for day, count in COUNTS.items():
        if through is not None and day > through:
            break
        frame = eligible[eligible.date.eq(day)].merge(
            members, on=["issuer", "ticker"], validate="one_to_one"
        )
        if not frame.v20_covered.eq(1).all() or frame.liquid.sum() != count:
            raise ValueError("Incomplete GGROUP signal intersection")
        caps = sessions.loc[day, ["0", "1", "2", "3"]].to_numpy(float)
        picks = v20.select(frame, caps, links[links.date.eq(day)], prior, allow_cash=True)
        if len(picks) != count:
            raise ValueError("Unexpected GGROUP book")
        prior = set(picks.loc[picks.alive.eq(1), "issuer"])
        yield picks


def screen(day=SNAPSHOT):
    return next(book for book in books(day) if book.date.iat[0] == day)


def extra_evidence(ticker, day):
    """Historical records, never an assumption that the contract is still active."""
    links = _read("ggroup-relations.csv")
    rows = links[(links.supplier.eq(ticker) | links.customer.eq(ticker)) & links.published.lt(day)]
    return "".join(
        f"\n과거 자료 {row.published} | {row.supplier} → {row.customer} | {row.evidence}. "
        "현재 계약 상태, 비중과 매출 효과는 미확인."
        for row in rows.itertuples()
    )
