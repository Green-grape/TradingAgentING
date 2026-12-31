"""Offline checks for the two GGROUP runs. No requests to an LLM or market provider."""

import gzip
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tradingagents.strategies import (
    event_agent as agent,
    event_features as ef,
    event_replay as replay,
)
from tradingagents.strategies.v20 import DATA

DAY = "2026-10-30"


def test_maturity_and_calendar():
    h = ef.history()
    o, c, _ = ef.prices(DAY)
    assert len(h) == 2462
    assert h.exit20.max() == "2026-10-29"
    assert (ef.reliability().fit_end < ef.reliability().date).all()
    for horizon in (20, 65, 252, 504):
        exits = h["exit" + str(horizon)].dropna()
        assert exits.max() <= DAY
    r = h.iloc[-1]
    i = o.index.get_loc(r.date)
    assert o.index[i + 21] == r.exit20
    assert r.y20 == float(o[r.ticker].iat[i + 21] > o[r.ticker].iat[i + 1])
    assert c.index.max() == DAY
    assert set(ef.SECTOR) == set(ef.panel(DAY).index)


def test_cutoff_excludes_future_prices(monkeypatch):
    read = ef._read

    def changed(name):
        x = read(name)
        if name == "event-prices.csv.gz":
            x.loc[x.date > DAY, ["Open", "Close", "Volume"]] = 1e9
        return x

    expected = ef.prices(DAY)
    monkeypatch.setattr(ef, "_read", changed)
    before = ef.prices.__wrapped__(DAY)
    for a, b in zip(expected, before, strict=True):
        pd.testing.assert_frame_equal(a, b)


def test_tmus_after_close_does_not_use_trailing_return():
    row = agent.inputs(agent.KEYS[0]).loc[(DAY, "TMUS")]
    e, z = ef.event_for(row, "financial")
    assert e.accepted_et.startswith("2026-10-28T16:05:54")
    assert z["first_day"] == "2026-10-29" and z["sessions"] == 2
    assert z["post"] == pytest.approx(0.056456, abs=1e-5)
    assert row.r20 < 0
    assert z["vs_spy"] > 0 and z["volume"] > 0
    assert "2026-12-01" not in agent.packet(agent.KEYS[0], DAY, "TMUS")[0].evidence


def test_late_filing_missing_is_not_zero():
    def event(day):
        return SimpleNamespace(accepted_et=day + "T17:00:00-04:00", period="2026-09-30", filed=day)

    assert ef.reaction(DAY, "MSFT", event(DAY)) is None
    with pytest.raises(ValueError, match="Future"):
        ef.reaction(DAY, "MSFT", event("2026-11-02"))


def test_complete_vintages():
    for _, row in agent.inputs(agent.KEYS[1]).iterrows():
        for kind in ("earnings", "financial"):
            e, stats = ef.event_for(row, kind)
            assert e.filed <= row.date
            assert stats and stats["first_day"] <= row.date
        packet, values, allowed = agent.packet(agent.KEYS[1], row.date, row.ticker)
        assert len(values) == 3 and "PRIOR |" in packet.evidence
        assert "nan" not in packet.evidence.lower().split()
        assert "target_weight" not in packet.evidence and "asset_return" not in packet.evidence


def test_quotes_and_unverified_claims():
    info, check, allowed = agent.packet(agent.KEYS[0], DAY, "TMUS")
    result = dict(
        probability_up=0.54,
        rationale="Fresh demand",
        uncertainty="Noise",
        review_code="NONE",
        beat_qqq_65=0.5,
        touch30_252=0.25,
        touch30_504=0.5,
        touch100_504=0.1,
        sources=["TREND", "FINANCIAL"],
        **check,
    )
    q = agent.validate(result, info, check, allowed)
    assert agent.checked_notes(q, info) == q
    q.rationale = "Revenue grew 98277.9%"
    assert agent.checked_notes(q, info).rationale.startswith("Withheld")
    for edits in (
        {"earnings_pct": -3.0},
        {"prior_pct": 1.0},
        {"review_code": "BUYER_DOWN"},
        {"sources": ["PRIOR", "PRIOR"]},
        {"touch30_504": 0.01},
    ):
        with pytest.raises(ValueError):
            agent.validate({**result, **edits}, info, check, allowed)


@pytest.mark.parametrize("key", agent.KEYS)
def test_archive_is_complete_and_input_bound(key):
    with gzip.open(DATA / f"{key}-event.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == 150
    df = replay.load_draws(key, rows)
    for invalid in [rows[:1], rows[:1] * 2, [{**rows[0], "input_sha256": "invalid"}]]:
        with pytest.raises(ValueError):
            replay.load_draws(key, invalid)
    mean = replay.ensemble(df)
    assert len(mean) == 50 and mean.groupby("date").size().eq(25).all()
    summary, detail, nav = replay.compare(key, df)
    assert len(nav) == 41
    q = detail[detail.method == "event"]
    assert np.isclose(q.loss.mean(), summary.at["event", "brier"])
    assert np.isclose(
        summary.at["previous", "brier"], 0.244656 if key.startswith("v20") else 0.246382
    )
    assert q.exposure.between(0, 0.080000001).all()
    assert q.loc[q.reference.eq(0), "exposure"].eq(0).all()
    assert (q.exposure <= 1.2 * q.reference + 1e-8).all()
    assert (q.exposure >= 0.8 * q.reference - 1e-8).all()
    assert np.isclose(
        (1 + q.groupby("date").contribution.sum()).prod() - 1, summary.at["event", "total"]
    )
