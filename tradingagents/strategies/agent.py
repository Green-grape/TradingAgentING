"""Run a dated brief through dev's native forecast graph with no market-data tools."""

from pathlib import Path

from tradingagents.forecast import GraphMode, resolve_forecast_dates
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.llm_clients.factory import tier_provider
from tradingagents.portfolio import PortfolioContext
from tradingagents.weight_backtest import TargetWeight

from .prompts import bundled_analyst
from .research import EvidenceForecast, ReviewedTarget


class StrategyGraph(TradingAgentsGraph):
    def __init__(
        self,
        evidence,
        config,
        *,
        mode,
        horizon,
        callbacks=None,
        analyst_factory=bundled_analyst,
        forecast_type=EvidenceForecast,
    ):
        self.evidence = evidence
        folder = (
            Path(config["results_dir"])
            / evidence.strategy
            / GraphMode(mode).value
            / evidence.date
            / evidence.ticker
        )
        settings = {
            **config,
            "mode": GraphMode(mode).value,
            "forecast_horizon": horizon,
            "weight_backtest": True,
            "probability_sizing": False,
            "checkpoint_enabled": False,
            "results_dir": str(folder),
            "memory_log_path": str(folder / "decisions.md"),
        }
        super().__init__(
            selected_analysts=("market", "fundamentals"),
            config=settings,
            callbacks=callbacks,
            analyst_factory=analyst_factory,
            research_forecast=forecast_type,
        )

        if settings.get("openrouter_no_reasoning"):
            for tier, client in (
                ("deep", self.deep_thinking_llm),
                ("quick", self.quick_thinking_llm),
            ):
                if tier_provider(settings, tier) == "openrouter":
                    client.extra_body = {
                        **(client.extra_body or {}),
                        "reasoning": {"enabled": False},
                    }

    def resolve_instrument_context(self, ticker, asset_type="stock", trade_date=None):
        if asset_type != "stock":
            raise ValueError("US strategies require stocks")
        return self.evidence.instrument(ticker, trade_date)

    def run_settings(self):
        return {**super().run_settings(), "strategy": self.evidence.strategy}


def review(evidence, config, *, mode=GraphMode.RESEARCH, horizon=20, callbacks=None):
    """Forecast before opening any realized price file. Each sleeve starts in cash."""
    graph = StrategyGraph(evidence, config, mode=mode, horizon=horizon, callbacks=callbacks)
    dates = resolve_forecast_dates(evidence.ticker, evidence.date, horizon)
    portfolio = None
    if graph.mode is GraphMode.FULL:
        portfolio = PortfolioContext(
            cash=1.0, currency="USD", positions=[], equity=1.0, current_weight=0.0
        )
    state, rating = graph.propagate(
        evidence.ticker, evidence.date, portfolio=portfolio, forecast_dates=dates
    )
    if rating == "REVIEW" or state.get("final_target_weight") is None:
        raise ValueError(f"No structured decision for {evidence.ticker} on {evidence.date}")
    fields = {
        "weight": state["final_target_weight"],
        "probability_up": state.get("final_probability_up"),
        "reason": state["final_trade_decision"],
    }
    if graph.mode is GraphMode.RESEARCH:
        target = ReviewedTarget(**fields, review_code=state["review_code"])
    else:
        target = TargetWeight(**fields)
    return target, graph.save_reports(state, evidence.ticker)
