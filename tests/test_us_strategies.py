"""Cross-check frozen portfolios and native forecast paths without model or vendor access."""

import hashlib

import pandas as pd
import pytest

from tradingagents.forecast import probability_to_weight
from tradingagents.strategies import v17b1, v20
from tradingagents.strategies.prompts import brief
from tradingagents.strategies.supply_chain import supply_evidence


def test_reference_holdings():
    # Digests from independent research exports, rounded only for interchange.
    expected = [
        "659941ad6e95605126b9a0f271957560aba7e6fd8bd46fe2a9dccba9d20154df",
        "055a2bde0114763dca12c47a2bd4e974c9f0d2b4dbe8ffbaec4a31ca3871879c",
        "3cc39cd36b7b07fbb588e204d54358e05bf29b77b57acee4d0d9e4cdb4a9ca91",
    ]
    for picks, digest in zip(v17b1.books(v17b1.SNAPSHOT), expected, strict=True):
        assert len(picks) == 20
        assert picks.weight.sum() <= 1.00000001
        assert picks[picks.weak == 1].weight.sum() <= 0.25000001
        for field in ("bm", "end"):
            assert picks.groupby(field).weight.sum().max() <= 0.25000001
        rows = picks.sort_values("issuer")[["issuer", "ticker", "weight"]]
        blob = rows.to_csv(index=False, float_format="%.8f", lineterminator="\n")
        assert hashlib.sha256(blob.encode()).hexdigest() == digest
    picks = pd.concat(v20.books()).sort_values(["date", "issuer"])
    rows = picks[["date", "issuer", "ticker", "weight"]]
    blob = rows.to_csv(index=False, float_format="%.8f", lineterminator="\n")
    assert hashlib.sha256(blob.encode()).hexdigest() == (
        "0d583aaa046fa30dbc73c6e024d8f36e891236ce8c86885bd40a2f41dfb2ab3a"
    )
    daily = v20.screen()
    assert daily.ticker.iat[0] == "MU"
    assert daily.weight.iat[0] == pytest.approx(0.05591290184895635)
    assert daily.rev.count() == 17


def test_dated_evidence_without_position_or_outcomes():
    row = v20.screen().iloc[0].copy()
    original = brief("v20", row)
    row["weight"] = 0.999
    row["future_return"] = 1
    assert brief("v20", row) == original
    assert "AAPL (event, 2026-12-17)" in original.evidence
    assert "Customer proxy NVDA 2026-12-09" in original.evidence
    early = supply_evidence(row.issuer, "2026-11-30")
    assert "LRCX" in early and "NVDA" in early
    assert "AAPL" not in early and "static" not in early and "2026-12" not in early
    assert "2026-12-17" not in supply_evidence(row.issuer, "2026-12-17")
    with pytest.raises(ValueError):
        original.instrument("MU", "2026-10-30")
    with pytest.raises(ValueError):
        original.instrument("AMD", original.date)
    for strategy in [v20, v17b1]:
        with pytest.raises(ValueError):
            strategy.screen("2026-11-03")


@pytest.mark.parametrize("strategy,mode", [("v20", "research"), ("v17b1", "full")])
def test_strategy_graph_uses_only_bundled_evidence(strategy, mode, monkeypatch, tmp_path):
    from test_graph_end_to_end import STRUCTURED, ScriptedModel, _Client

    from tradingagents.agents import schemas
    from tradingagents.default_config import DEFAULT_CONFIG
    from tradingagents.graph import setup, trading_graph
    from tradingagents.strategies.agent import review

    def forbidden(*args, **kwargs):
        pytest.fail("Bundled mode requested an external data source")

    monkeypatch.setattr(setup, "get_sec_earnings", forbidden)
    monkeypatch.setattr(trading_graph, "resolve_instrument_identity", forbidden)
    monkeypatch.setattr(setup, "_analyst_graph", forbidden)
    model = ScriptedModel(structured=True)
    monkeypatch.setattr(trading_graph, "create_tier_client", lambda *a, **kw: _Client(model))
    from tradingagents.strategies.research import EvidenceForecast

    monkeypatch.setitem(
        STRUCTURED,
        EvidenceForecast,
        EvidenceForecast(**STRUCTURED[schemas.ResearchForecast].model_dump(), review_code="NONE"),
    )
    pm = schemas.PortfolioDecision
    monkeypatch.setitem(STRUCTURED, pm, STRUCTURED[pm].model_copy(update={"target_weight": 0.25}))
    row = next((v20 if strategy == "v20" else v17b1).books()).iloc[0]
    cfg = {
        **DEFAULT_CONFIG,
        "results_dir": str(tmp_path),
        "data_cache_dir": str(tmp_path / "cache"),
    }
    target, report = review(brief(strategy, row), cfg, mode=mode)
    assert target.weight == pytest.approx(
        probability_to_weight(0.6) if mode == "research" else 0.25
    )
    assert report.exists()


@pytest.mark.parametrize("name,total", [("v20", -0.036609), ("v17b1", -0.046279)])
def test_adjusted_open_books(name, total):
    from tradingagents.strategies.replay import evaluate, metrics

    detail, nav = evaluate(name)
    assert len(nav) == 41 and len(detail) == 40 and nav.index.is_unique
    assert list(detail.entry.unique()) == ["2026-11-02", "2026-12-01"]
    assert list(detail.exit.unique()) == ["2026-12-01", "2026-12-30"]
    result = metrics(nav)
    assert result.loc["portfolio", "cumulative"] == pytest.approx(total, abs=1e-6)
    assert result.loc["SPY", "cumulative"] == pytest.approx(-0.027163, abs=1e-6)
    assert result.loc["QQQ", "cumulative"] == pytest.approx(-0.025556, abs=1e-6)
    compounded = (1 + detail.groupby("date").contribution.sum()).prod()
    assert compounded == pytest.approx(nav.portfolio.iloc[-1])
    with pytest.raises(ValueError, match="one forecast"):
        evaluate(name, {})


def test_csv_round_trip_and_no_open_before_decisions(monkeypatch, tmp_path):
    from tradingagents.strategies import replay, runner
    from tradingagents.strategies.research import ReviewedTarget

    reviewed = []
    read = replay._read

    def check(name):
        assert name == "adjusted.csv.gz" and len(reviewed) == 40
        return read(name)

    def fake(evidence, config, *, mode, horizon):
        assert horizon == 20 and mode == "research"
        reviewed.append((evidence.date, evidence.ticker))
        return ReviewedTarget(weight=-1, probability_up=0, reason="Test"), None

    monkeypatch.setattr(replay, "_read", check)
    monkeypatch.setattr(runner, "review", fake)
    csv_path = tmp_path / "run.csv"
    messages = []
    runner.run("v20", {}, backtest=csv_path, emit=messages.append)
    assert len(set(reviewed)) == 40
    decisions = runner.read_forecasts(csv_path, "v20", "research")
    detail, nav = replay.evaluate("v20", decisions, allocation="legacy")
    assert nav.portfolio.eq(1).all() and detail.exposure.eq(0).all()
    assert (detail.signed_sleeve_return + detail.asset_return).abs().max() < 1e-9
    runner.run("v20", {}, forecasts=csv_path, emit=messages.append)
    assert messages[-4] == messages[-1] and len(reviewed) == 40
    with pytest.raises(FileExistsError):
        runner.run("v20", {}, backtest=csv_path)
    with pytest.raises(ValueError, match="Wrong"):
        runner.read_forecasts(csv_path, "v17b1", "research")
    data = csv_path.read_text()
    csv_path.write_text(data + data.splitlines()[1] + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        runner.read_forecasts(csv_path, "v20", "research")


def test_strategy_cli_offline(monkeypatch):
    from typer.testing import CliRunner

    from cli.main import app
    from tradingagents.strategies import runner

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected LLM call")

    monkeypatch.setattr(runner, "review", forbidden)
    cli = CliRunner()
    args = ["us-strategy", "v20"]
    result = cli.invoke(app, args)
    assert result.exit_code == 0 and "MU" in result.output
    result = cli.invoke(
        app,
        args
        + ["--ticker", "STAA", "--date", "2026-10-30", "--preview", "--forecast-horizon", "20"],
    )
    assert result.exit_code == 0 and "2026-11-02" in result.output and "2026-12-01" in result.output
    assert "V20" in result.output and "2026-12-30" not in result.output
    assert cli.invoke(app, args + ["--ticker", "XOM"]).exit_code != 0
    assert cli.invoke(app, args + ["--baseline", "--forecast-horizon", "5"]).exit_code != 0
    assert cli.invoke(app, args + ["--baseline", "--backtest", "new.csv"]).exit_code != 0


def test_ggroup_membership_and_point_in_time_links():
    from tradingagents.strategies import ggroup

    members = v20._read("ggroup.csv")
    history = v20._read("relations.csv.gz")
    updates = v20._read("ggroup-relations.csv")
    assert len(members) == 25 and members.v20_covered.sum() == 13
    assert len(updates) == 10 and updates.source.str.startswith("https://").all()
    assert "Deutsche Bank" not in ggroup.extra_evidence("CBRE", "2025-06-23")
    assert "Deutsche Bank" in ggroup.extra_evidence("CBRE", "2026-10-30")
    assert "Cambridge Mobile Telematics" in ggroup.extra_evidence("PGR", "2026-11-30")
    for day in ggroup.COUNTS:
        active = history[history.start.lt(day) & history.end.ge(day)]
        present = set(active.issuer) | set(active.customer_cik.dropna())
        missing = members[~members.issuer.isin(present)]
        assert len(missing) == 10
        assert all(ggroup.extra_evidence(t, day) for t in missing.ticker)
    pg = ggroup.screen("2026-10-30").set_index("ticker", drop=False).loc["PG"]
    assert "PG → WMT" in brief("v20-ggroup", pg).evidence
    assert "PG → WMT" not in brief("v20", pg).evidence


def test_ggroup_portfolio_and_equal_weight_benchmark():
    from tradingagents.strategies import ggroup
    from tradingagents.strategies.replay import evaluate, metrics

    first, second = ggroup.books()
    assert set(first.ticker) == {"AAPL", "AMZN", "KO", "MSFT", "PG", "TMUS", "UBER", "WMT"}
    assert set(second.ticker) == set(first.ticker) | {"GOOGL"}
    assert first.weight.sum() == pytest.approx(0.62)
    assert second.weight.sum() == pytest.approx(0.67)
    for book in (first, second):
        assert book.weight.max() <= 0.0800001
        assert book.groupby("end").weight.sum().max() <= 0.300001
    _, nav = evaluate("v20-ggroup")
    results = metrics(nav)
    assert results.loc["portfolio", "cumulative"] == pytest.approx(0.006573, abs=1e-6)
    assert results.loc["GGROUP25", "cumulative"] == pytest.approx(-0.013268, abs=1e-6)
    common = v20._read("adjusted.csv.gz")
    delta = v20._read("ggroup-adjusted.csv.gz")
    assert len(delta) == 24 * 42 and set(common.ticker).isdisjoint(delta.ticker)
    with pytest.raises(ValueError):
        ggroup.screen("2026-12-30")


def test_saved_v20_research():
    from tradingagents.strategies.replay import evaluate, metrics
    from tradingagents.strategies.runner import read_forecasts

    decisions = read_forecasts(v20.DATA / "v20-research.csv", "v20", "research")
    detail, nav = evaluate("v20", decisions)
    assert len(detail) == 40 and detail.ticker.nunique() == 34
    assert detail.groupby("date").exposure.sum().to_list() == pytest.approx(
        [0.03572085, 0.01164561], abs=1e-7
    )
    assert metrics(nav).loc["portfolio", "cumulative"] == pytest.approx(-0.002331, abs=1e-6)


def test_ggroup_factor_supplement():
    from tradingagents.strategies.ggroup_audit import verify

    assert verify() == (24, 33)


@pytest.mark.parametrize("name,counts", [("v20-ggroup25", [14, 15]), ("v17b1-ggroup25", [14, 16])])
def test_forecast_panel_and_position_gates(name, counts):
    from tradingagents.strategies.replay import STRATEGIES

    model = STRATEGIES[name]
    members = set(v20._read("ggroup.csv").ticker)
    for frame, count in zip(model.books(), counts, strict=True):
        assert len(frame) == len(members) == 25 and set(frame.ticker) == members
        assert frame.weight.gt(0).sum() == count
        assert frame.weight[frame.eligible.eq(0)].eq(0).all()
        assert frame.extended.sum() == 12
        assert frame.filed.lt(frame.date).all()
        assert frame.weight.sum() <= 1.00000001
        assert (
            frame.loc[frame.extended.eq(1), ["dy1", "accel", "lead", "sales"]].notna().all().all()
        )
        if name.startswith("v17b1"):
            assert frame.loc[frame.weak.eq(1), "weight"].sum() <= 0.250000001
        for _, row in frame.iterrows():
            changed = row.copy()
            changed["weight"] = 0.9432
            changed["eligible"] = 1 - row.eligible
            changed["asset_return"] = -45.679
            original = brief(name, row)
            assert original == brief(name, changed)
            assert row.filed in original.evidence
            assert "미래수익" not in original.evidence and "nan" not in original.evidence.lower()
    with pytest.raises(ValueError, match="Unknown"):
        model.screen("2026-12-01")


@pytest.mark.parametrize("name", ["v20-ggroup25", "v17b1-ggroup25"])
def test_ggroup25_recorded_evidence(name):
    from tradingagents.strategies.prompts import archived_brief
    from tradingagents.strategies.replay import STRATEGIES, evaluate
    from tradingagents.strategies.runner import read_forecasts

    path = v20.DATA / (name + "-research.csv")
    saved = v20._read(path.name).set_index(["date", "ticker"], verify_integrity=True)
    assert len(saved) == 50 and saved.calls.sum() == 250
    for frame in STRATEGIES[name].books():
        for _, row in frame.iterrows():
            digest = hashlib.sha256(archived_brief(name, row).evidence.encode()).hexdigest()
            assert digest == saved.loc[(row.date, row.ticker), "evidence_sha"]
    decisions = read_forecasts(path, name, "research")
    rows, nav = evaluate(name, decisions)
    assert len(rows) == 50 and len(nav) == 41
    assert (rows.exposure <= rows.reference).all()
    assert rows.groupby("date").ticker.nunique().eq(25).all()
    assert nav.GGROUP25.iloc[-1] == pytest.approx(0.986732, abs=1e-6)
    expected = (
        (1.000587579, 1.000295641) if name == "v20-ggroup25" else (0.999940034, 0.9997837301924547)
    )
    assert (nav.portfolio.iloc[-1], nav.agent25.iloc[-1]) == pytest.approx(expected, abs=1e-8)
    decisions.pop(next(iter(decisions)))
    with pytest.raises(ValueError, match="one forecast"):
        evaluate(name, decisions)
