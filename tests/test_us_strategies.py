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
    from tradingagents.weight_backtest import TargetWeight

    reviewed = []
    read = replay._read

    def check(name):
        assert name == "adjusted.csv.gz" and len(reviewed) == 40
        return read(name)

    def fake(evidence, config, *, mode, horizon):
        assert horizon == 20 and mode == "research"
        reviewed.append((evidence.date, evidence.ticker))
        return TargetWeight(weight=-1, probability_up=0, reason="Test"), None

    monkeypatch.setattr(replay, "_read", check)
    monkeypatch.setattr(runner, "review", fake)
    csv_path = tmp_path / "run.csv"
    messages = []
    runner.run("v20", {}, backtest=csv_path, emit=messages.append)
    assert len(set(reviewed)) == 40
    decisions = runner.read_forecasts(csv_path, "v20", "research")
    detail, nav = replay.evaluate("v20", decisions)
    assert nav.portfolio.eq(1).all() and detail.exposure.eq(0).all()
    assert (detail.signed_sleeve_return + detail.asset_return).abs().max() < 1e-9
    runner.run("v20", {}, forecasts=csv_path, emit=messages.append)
    assert messages[-3] == messages[-1] and len(reviewed) == 40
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
