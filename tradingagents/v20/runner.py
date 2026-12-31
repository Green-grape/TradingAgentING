"""Opt-in agent review. No API calls for screening, prompt preview or replay."""

import re
from pathlib import Path

from .prompts import ROLES, comparison, prompt, signal_for
from .strategy import SNAPSHOT, books, screen


def review(signal, config, *, graph_factory=None):
    """Run the project's stock workflow, with its normal prompts plus V20 evidence."""
    if re.search(r"\.\d+$", signal["ticker"]):
        raise ValueError("Historical alias requires a verified symbol before vendor lookup")
    if graph_factory is None:
        from tradingagents.graph import TradingAgentsGraph

        graph_factory = TradingAgentsGraph
    folder = Path(config["results_dir"]) / "v20" / signal["date"]
    settings = {
        **config,
        "v20_signal": signal,
        "results_dir": str(folder),
        "memory_log_path": str(folder / "memory.md"),
    }
    graph = graph_factory(config=settings)
    ticker = signal["ticker"]
    state, rating = graph.propagate(ticker, signal["date"])
    path = graph.save_reports(state, ticker)
    return rating, state.get("final_target_weight"), path


def run(day=None, *, backtest=False, preview=None, agent=None, role="portfolio", config=None):
    """Single entry point for the Typer CLI and offline Python callers."""
    if preview and (agent or backtest):
        raise ValueError("Use --prompt by itself")
    if backtest and agent and agent.lower() != "all":
        raise ValueError("Use --date and --review TICKER to review just one selection")
    if backtest:
        if day:
            raise ValueError("--backtest covers November and December 2026")
        from .replay import metrics, monthly, replay

        decisions = {}
        if agent:
            # Finish dated reviews before reading any realized returns.
            if config is None:
                from tradingagents.default_config import DEFAULT_CONFIG

                config = DEFAULT_CONFIG
            for book in books():
                for _, row in book.iterrows():
                    signal = signal_for(row)
                    rating, target, report = review(signal, config)
                    if target is None:
                        raise ValueError(f"No structured target for {row.ticker} on {row.date}")
                    decisions[row.date, row.ticker] = target
                    weights = comparison(signal, target)
                    print(f"{row.date} {row.ticker} | {rating} | {weights} | {report}", flush=True)
        nav = replay()
        if agent:
            nav["Agent"] = replay(decisions=decisions)["Agent"]
        print(
            "V20 reference and benchmarks | 2026-11-02 to 2026-12-30 | 41 sessions | 10 bp one-way"
        )
        print(monthly(nav).to_string(float_format="{:+.2%}".format))
        print(metrics(nav).to_string(float_format="{:.6f}".format))
        return
    picks = screen(day or SNAPSHOT)
    if not (preview or agent):
        print(f"US V20 | {picks.date.iat[0]} | research targets")
        print(
            picks[["rank", "ticker", "bm", "D", "weight", "danger"]].to_string(
                index=False,
                formatters={
                    "weight": "{:.4%}".format,
                    "danger": "{:.1%}".format,
                    "D": "{:.2f}".format,
                },
            )
        )
        return
    ticker = (preview or agent).strip().upper()
    selected = picks[picks.ticker == ticker]
    if selected.empty:
        raise ValueError(f"{ticker} is outside the V20 top 20 on {picks.date.iat[0]}")
    signal = signal_for(selected.iloc[0])
    if preview:
        if role not in ROLES:
            raise ValueError(f"Choose a role from {', '.join(ROLES)}")
        print(prompt(signal, role))
        return
    if config is None:
        from tradingagents.default_config import DEFAULT_CONFIG

        config = DEFAULT_CONFIG
    rating, target, report = review(signal, config)
    weights = comparison(signal, target)
    print(f"{ticker} | {rating}\n{weights}\nReport {report}")
