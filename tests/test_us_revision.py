"""Regression tests for the 4-week revisions study."""

import json

import numpy as np
import pandas as pd
import pytest

from tradingagents.strategies import pulse, pulse_graph, revision_inputs as r


def test_archived_calendars():
    cases = r.pairs().loc[list(r.DATES)]
    assert len(cases) == 50 and cases.y_b.count() == 50
    assert cases.q_b.count() == 46
    assert list(cases.groupby(level=0).scheduled.count()) == [6, 1]
    assert cases.at[(r.DATES[0], "AAPL"), "scheduled"] == "2026-11-02"
    assert cases.at[(r.DATES[1], "NKE"), "scheduled"] == "2026-12-17"
    assert cases.at[(r.DATES[0], "BRK.A"), "symbol"] == "BRK.B"
    assert cases.eps_utc.lt(cases.index.get_level_values(0) + " 20:00").all()


def test_safe_cutoffs_and_out_of_time_calibration():
    h = r.past()
    assert len(h) == 1650 and h.exit.max() == "2026-10-29"
    assert (h.first_close <= h.date).all()
    z = r.folds()
    assert len(z) == 825 and z.fit_end.lt(z.date).all()
    v = r.validation()
    assert len(v) == 525 and v.blend_end.lt(v.date).all()
    with pytest.raises(ValueError):
        r.fit(h, h, r.PRICE)
    for t in r.TARGETS:
        weights = r.blend(z, t)
        assert min(weights.values()) >= 0 and sum(weights.values()) == pytest.approx(1)
        assert v["blend_" + t].between(0, 1).all()


def test_forecast_packets_and_feature_cutoffs():
    for day in r.DATES:
        x = json.loads(r.packet(day))
        assert len(x["stocks"]) == 25 and x["history_last_exit"] < r.LOCK
        for _t, row in x["stocks"].items():
            assert row["eps"][0] <= row["reaction"][0] <= day
            assert row["fund"][2] is None
            assert row["schedule"][1] is None or row["schedule"][1] > day
            assert all(
                pair is None or pair[0] < pair[1] <= day <= pair[2] for pair in row["revision"][1:]
            )
            assert "y_beat_ew" not in row
    assert json.loads(r.packet(r.DATES[0]))["stocks"]["AAPL"]["eps"][0] == "2026-07-30"


def test_separate_archives_and_equal_risk():
    df = pulse_graph.archive(revision=True)
    assert len(df) == 50 and np.allclose(df.groupby("date").top5.sum(), 5)
    assert (df.ge10 <= df.ge5).all() and (df.ge5 <= df.up).all()
    assert df[r.TARGETS].ge(0).all().all()
    assert df[r.TARGETS].le(1).all().all()
    output = pulse.evaluate(df, revision=True)
    score = output["scores"].iloc[0]
    obs = output["stocks"]
    assert score.brier == pytest.approx(((obs.beat_ew - obs.y_beat_ew) ** 2).mean())
    ret = output["portfolio"].set_index("portfolio")
    for label in ["agent7", "old_agent7", "python7", "agent7_fractional", "equal35"]:
        assert ret.loc[label, "avg_stock"] == pytest.approx(0.35)
    assert ret.loc["old_agent7", "net"] == pytest.approx(0.01381086086)
    assert (ret.net < ret.gross).all()
    assert output["random"].n.tolist() == [10000, 2520]
    assert not pd.isna(output["stocks"]["ret"]).any()
