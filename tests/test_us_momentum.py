"""Offline regression of the GGROUP earnings study and independent forecast checks."""

import gzip
import json

import numpy as np
import pandas as pd
import pytest

from tradingagents.strategies import pulse, pulse_graph as graph, pulse_inputs as inp


def test_reference_windows_and_shrinkage():
    train = inp.training()
    h = train[train.entry >= "2025-08-01"]
    assert h.groupby("entry").size().tolist() == [25] * 15
    assert h.exit.max() == "2026-10-29"
    assert h[inp.TARGETS].sum().tolist() == [179, 115, 86, 194, 75, 54]
    rates, by = inp.rates()
    assert rates.up == pytest.approx(194 / 375)
    assert by[False].beat_ew == pytest.approx(0.4733152843)
    assert by[True].beat_ew == pytest.approx(0.4869645092)
    assert np.allclose(inp.priors(inp.DATES[0]).up, rates.up)


def test_dates_and_market_data():
    day = inp.DATES[0]
    text = inp.packet(day)
    assert "2026-11-02" not in text and "jpf_nov" not in text
    panel = json.loads(text)["stocks"]
    assert len(panel) == 25
    assert panel["AAPL"]["eps"][0] == "2026-07-30"
    assert panel["XOM"]["eps"][0] == day
    for item in panel.values():
        assert item["eps"][0] <= day and item["sec"][1][:10] <= day
    assert json.loads(inp.packet(inp.DATES[1]))["stocks"]["AAPL"]["eps"][0] == "2026-11-02"


def test_broken_forecast_is_rejected():
    with gzip.open(graph.DATA / "pulse-forecasts.json.gz", "rt", encoding="utf8") as f:
        records = json.load(f)
    with pytest.raises(ValueError):
        graph.forecasts(records[:1])
    with pytest.raises(ValueError):
        graph.forecasts([{**records[0], "hash": "invalid"}, records[1]])
    obj = records[0]["manager"]
    obj["AAPL"][0][0] = 9
    with pytest.raises(ValueError):
        graph.validate(obj)
    with pytest.raises(ValueError):
        json.loads('{"a":1,"a":2}', object_pairs_hook=graph.unique)


def test_20_session_terminal_thresholds():
    x = inp.labels(pd.Series([0.05, 0.1, -0.05, 0, 0.01, 0.02, -0.13]))
    assert x.ge5.sum() == 2 and x.le_minus5.sum() == 2 and x.up.sum() == 4 and x.ge10.sum() == 1
    assert x.top5.sum() == 5 and x.beat_ew.sum() == 4


@pytest.fixture(scope="module")
def replay():
    return pulse.evaluate(graph.archive())


def test_coverage_and_attribution(replay):
    x = replay["stocks"]
    assert len(x) == 50 and not x.duplicated(["date", "ticker"]).any()
    assert np.allclose(x.groupby("date").top5.sum(), 5)
    assert x.ge10.le(x.ge5).all() and x.ge5.le(x.up).all()
    assert (x.beat_ew - x.prior_beat_ew).abs().le(0.080000001).all()
    summary = replay["scores"].query("period=='both'").set_index("target")
    for k in inp.TARGETS:
        actual = x["y_" + k]
        assert summary.at[k, "brier"] == pytest.approx(np.mean((x[k] - actual) ** 2))
    assert x.y_beat_ew.sum() == 29
    assert x.y_ge10.sum() == 1


def test_matching_random_and_costs(replay):
    scores = replay["portfolio"].set_index("portfolio")
    assert replay["random"].n.tolist() == [10000, 2520]
    assert replay["random"].overlap.tolist() == [3, 6]
    assert scores.at["agent7", "net"] == pytest.approx(0.01381086086)
    assert scores.at["agent7", "matched_net"] == pytest.approx(scores.at["equal35", "net"])
    assert len(replay["tie_sensitivity"]) == 3
    assert scores.at["agent7", "gross"] > scores.at["agent7", "net"]
    assert np.allclose(scores.gross, replay["gross_nav"][scores.index].iloc[-1] - 1)
    assert (
        replay["weights"].query("portfolio=='agent7'")[inp.SYMBOLS].gt(0).sum(axis=1) == 7
    ).all()
