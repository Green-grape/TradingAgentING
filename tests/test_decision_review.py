"""No network, provider credentials or paid model calls."""

import copy
import json
from types import SimpleNamespace

import pytest

from tradingagents.strategies import decision_review as study
from tradingagents.strategies.review_customer import request, signals
from tradingagents.strategies.review_graph import archived, invoke, live_day, verify
from tradingagents.strategies.review_inputs import DAYS, groups, panel, pm, timeline


@pytest.fixture(scope="module")
def stored():
    return archived()


def test_original_scores_and_coverage(stored):
    tables = study.evaluate(stored)
    s = tables["summary"].set_index("method")
    assert len(tables["periods"]) == 23 * len(s)
    assert s.loc["J", ["ret", "up", "beat"]].to_numpy() == pytest.approx(
        [0.0152050082587, 0.2490933195652, 0.2493124895652]
    )
    assert s.at["H", "ret"] == pytest.approx(0.0122400346967)
    assert s.at["V", "ret"] - s.at["U", "ret"] == pytest.approx(0.00015896507637)
    assert s.at["J", "win"] == 16
    assert len(tables["customer"]) == 300
    assert tables["decisions"].exit.max() == "2026-06-01"


def test_timing_and_links():
    sg, links = signals()
    assert len(links) == 640 and links.r20.count() == 432
    assert len(sg) == 150 and sg.supplier.nunique() == 9
    assert (links.signal_date < links.date).all() and (links.date <= links.use_to).all()
    assert not links.duplicated(["idx", "customer_cik", "supplier_cik"]).any()
    for clock in timeline().values():
        assert all(n > 0 for n in clock["pending"])
        if clock["n"]:
            assert clock["release"] == round((clock["hit"] + 0.5) / (clock["n"] + 1) * 100, 3)


def test_blinded_customer_pair(stored):
    for i, s in stored.items():
        prior = (s["J"], json.loads(pm(i, "J", s["X"])["messages"][1]["content"]))
        u, v = [request(i, k, prior) for k in ("U", "V")]
        payload = json.loads(v["messages"][1]["content"])
        for k, obs in payload["stocks"].items():
            assert obs["facts"].pop(k + ":CM")["priced"] > 0
        assert payload == json.loads(u["messages"][1]["content"])
        assert sum(r["weight"] for r in s["V"].values()) == payload["budget"]
        assert set(s["U"]) == set(s["V"])


@pytest.mark.parametrize("fault", ["cash", "max", "copy", "citation", "nan", "invalid_tag"])
def test_invalid_pm(stored, fault):
    a = stored[DAYS[0]]
    q = pm(DAYS[0], "J", a["X"])
    y = copy.deepcopy(a["J"])
    item = next(iter(y["stocks"].values()))
    if fault == "cash":
        y["cash"] += 1
    if fault == "max":
        item["weight"] = 9
    if fault == "copy":
        for r in y["stocks"].values():
            r["why"] = "모든 회사에서 복제된 가설입니다."
    if fault == "citation":
        item["evidence"] = "other:invented"
    if fault == "nan":
        item["expected"] = float("nan")
    if fault == "invalid_tag":
        item["reason"] = "KEEP" if item["reason"] != "KEEP" else "RISK"
    with pytest.raises(ValueError):
        verify("J", q, y)


def test_live_graph_matches_replay(stored):
    i = DAYS[0]

    def fake(name, q):
        k = name[0]
        a = stored[i][k]
        if k == "X":
            a = {t: a[t] for t in groups(i)[int(name.split("_")[-1])]}
        verify(k, q, a)
        return a

    result = live_day(i, fake)
    assert result == {k: stored[i][k] for k in ["X", "J", "U", "V"]}


def test_validation_retries_and_resume(tmp_path, stored):
    q = panel(37, 0)
    valid = {k: stored[37]["X"][k] for k in groups(37)[0]}
    bad = copy.deepcopy(valid)
    next(iter(bad.values())).update(driver="NONE", up=4)
    replies = iter([bad, valid])

    def send(messages, **kwargs):
        assert kwargs["extra_body"]["reasoning"]["effort"] == "high"
        return SimpleNamespace(content=json.dumps(next(replies)), response_metadata={})

    assert invoke(SimpleNamespace(invoke=send), tmp_path, "X_37_0", q) == valid
    assert invoke(None, tmp_path, "X_37_0", q) == valid
    with pytest.raises(ValueError):
        invoke(None, tmp_path, "X_37_0", panel(37, 1))
