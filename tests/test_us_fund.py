"""Portfolio controls and regression checks for the two independent US experiments."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tradingagents.strategies import allocation, fund, fund_graph
from tradingagents.strategies.fund_replay import compare, load_trial, stability
from tradingagents.strategies.prompts import brief
from tradingagents.strategies.replay import STRATEGIES, evaluate
from tradingagents.strategies.research import ReviewedTarget
from tradingagents.strategies.runner import read_forecasts
from tradingagents.strategies.v20 import DATA, _read


@pytest.mark.parametrize(
    "name,n", [("v20", 40), ("v20-ggroup", 17), ("v20-ggroup25", 50), ("v17b1-ggroup25", 50)]
)
def test_dated_reviews(name, n):
    rows = _read(name + "-review.csv").set_index(["date", "ticker"], verify_integrity=True)
    assert len(rows) == n
    for book in STRATEGIES[name].books():
        for _, row in book.iterrows():
            text = brief(name, row).evidence
            assert (
                hashlib.sha256(text.encode()).hexdigest()
                == rows.loc[(row.date, row.ticker), "evidence_sha"]
            )
            if name.startswith("v17b1"):
                assert f"{75 * row.dRank + 25 * row.aRank:.2f}/100" in text
            elif row.ticker == "TMUS" and row.date == "2026-10-30":
                assert "계산 결과는 충족" in text
    new = read_forecasts(DATA / (name + "-review.csv"), name, "research")
    old = read_forecasts(DATA / (name + "-research.csv"), name, "research")
    with pytest.raises(ValueError, match="review_code"):
        evaluate(name, old, allocation="review")
    detail, _ = evaluate(name, new)
    assert detail.allocation.eq("review").all()
    assert (detail.exposure >= detail.reference * 0.8 - 1e-10).all()
    assert (detail.exposure <= detail.reference * 1.2 + 1e-10).all()
    assert (
        detail.groupby("date").exposure.sum() <= detail.groupby("date").reference.sum() + 1e-10
    ).all()
    assert (abs(detail.exposure - detail.reference) > 1e-9).sum() == int(name == "v20")


def test_tilts(monkeypatch):
    b = fund.universe("v20", fund.DATES[0]).iloc[:6].copy()
    b["weight"] = [0.04] * 5 + [0.0]
    b["matched"] = 1
    b["quality"] = 0

    def make(code, weight):
        return ReviewedTarget(weight=weight, reason="test", review_code=code)

    targets = [
        make("CASH_GAP", -1),
        make("CASH_COVER", 1),
        make("NONE", -1),
        make("CASH_GAP", 0.3),
        make("BUYER_DOWN", -0.3),
        make("CASH_COVER", 1),
    ]
    monkeypatch.setattr(allocation, "evidence", lambda _: {"CASH_COVER": "ok", "CASH_GAP": "ok"})
    w, labels = allocation.allocate("v20", b, targets, "review")
    assert labels == ["confirmed", "confirmed", "abstain", "disagree", "unsupported", "unselected"]
    assert w == pytest.approx([0.032, 0.048, 0.04, 0.04, 0.04, 0])
    edges = pd.DataFrame([{"ticker": b.ticker.iloc[1], "buyer": "test", "pct": 25}])
    w = allocation._project(b, np.array([-0.2, 0.2, 0, 0, 0, 0]), False, edges)
    assert w[1] == pytest.approx(0.04)
    flat, _ = allocation.allocate("v20", b, [make("CASH_GAP", 0)] * 6, "review")
    assert flat == pytest.approx(b.weight)


def test_mandate_hard_limits():
    b = fund.universe("v17b1", fund.DATES[0])
    w = dict.fromkeys(b.loc[b.weak.eq(1)].index[:11], 0.025)
    with pytest.raises(ValueError, match="Weak"):
        fund.check_weights("v17b1", b, w, 0.725)
    with pytest.raises(ValueError, match="ticker limit"):
        fund.check_weights("v17b1", b, {"AAPL": 0.05}, 0.95)
    with pytest.raises(ValueError, match="exactly"):
        fund.check_weights("v17b1", b, {}, 1, ["AAPL"])
    with pytest.raises(ValueError, match="Invalid holdings"):
        fund.check_weights("v17b1", b, {"UNKNOWN": 0.02}, 0.98)
    with pytest.raises(ValueError, match="cash"):
        fund.check_weights("v17b1", b, {"AAPL": 0.02}, 1)
    with pytest.raises(ValueError, match="Prior"):
        fund.account_on(fund.DATES[1], None)
    fund.check_weights("v17b1", b, {}, 1)


def test_confirmation_requires_a_second_manager_decision():
    b = fund.universe("v20", fund.DATES[0])
    request = fund.Mandate(
        leading_sectors=["a"],
        emerging_sectors=["b"],
        positions=[
            fund.Position(
                ticker="NVDA",
                target_weight=0.05,
                expected_return=0.03,
                downside=-0.04,
                thesis="a",
                invalidation="b",
            )
        ],
        cash_weight=0.91,
        cash_reason="old",
    )
    replies = iter(
        [
            request.model_dump_json(),
            '{"confirm_positions":true,"cash_weight":0.95,"cash_reason":"confirmed"}',
        ]
    )
    fake = SimpleNamespace(invoke=lambda _: SimpleNamespace(content=next(replies)))
    pm = fund_graph.decide(fake, "", {}, "v20", b, {"cash": 1}, None)
    assert pm.cash_reason == "confirmed" and pm.cash_weight == 0.95
    with pytest.raises(ValueError, match="Repeated"):
        fund.validate("v20", b, pm.model_copy(update={"positions": pm.positions * 2}))
    with pytest.raises(ValueError, match="five times"):
        fund_graph.decide(
            SimpleNamespace(invoke=lambda _: SimpleNamespace(content="{}")),
            "",
            {},
            "v20",
            b,
            {"cash": 1},
            None,
        )


@pytest.mark.parametrize("name", fund.NAMES)
def test_three_trials(name):
    trials = [load_trial(DATA / f"fund-{name}-{i}.json") for i in range(1, 4)]
    d, nav, metrics = compare(name, trials)
    assert len(d) == 550 and len(nav) == 41 and len(metrics) == 14
    assert d.weight.min() >= 0 and d.weight.max() <= 0.08 + 1e-9
    assert d.groupby(["date", "arm"]).weight.sum().max() <= 1 + 1e-9
    result = stability(d)
    assert (
        result.jaccard.between(0, 1).all() and result.loc[result.arm == "D", "jaccard"].eq(1).all()
    )
    for _, g in d.groupby("date"):
        x = g.pivot(index="ticker", columns="arm", values="weight")
        for i in range(1, 4):
            assert x[f"C{i}"].gt(0).equals(x[f"E{i}"].gt(0))
            assert x.A.gt(0).equals(x[f"D{i}"].gt(0))
    for label, g in d.groupby("arm"):
        assert (1 + g.groupby("date").contribution.sum()).prod() == pytest.approx(
            nav[label].iloc[-1], abs=1e-12
        )
    from tradingagents.strategies.fund_replay import allocations

    second = next(r for r in trials[0] if r.date == fund.DATES[1])
    second.account["cash"] += 0.01
    with pytest.raises(ValueError, match="prior account"):
        allocations(name, trials[0])
