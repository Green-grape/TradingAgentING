"""Portfolio Manager: synthesises the risk-analyst debate into the final decision.

Uses LangChain's ``with_structured_output`` so the LLM produces a typed
``PortfolioDecision`` directly, in a single call. Its rating is the run's
``final_rating``, and the decision is rendered to markdown as
``final_trade_decision`` for the memory log, CLI display and saved reports.
When a provider does not expose structured output, the agent falls back to
free-text generation and the rating is read from that text.
"""

from __future__ import annotations

from pydantic import ValidationError

from tradingagents.agents.context import (
    get_forecast_context_from_state,
    get_instrument_context_from_state,
    get_language_instruction,
    get_portfolio_context_from_state,
)
from tradingagents.agents.rating import parse_rating
from tradingagents.agents.schemas import (
    PortfolioDecision,
    UpsideForecast,
    render_pm_decision,
)
from tradingagents.agents.structured import (
    NO_EXTERNAL_TOOLS,
    bind_structured,
    invoke_structured,
)
from tradingagents.forecast import rating_from_probability


def create_portfolio_manager(
    llm, *, weight_backtest: bool = False, probability_sizing: bool = False
):
    if probability_sizing:
        return create_probability_forecaster(llm)
    structured_llm = bind_structured(llm, PortfolioDecision, "Portfolio Manager")

    def portfolio_manager_node(state) -> dict:
        instrument_context = get_instrument_context_from_state(state)
        portfolio_context = get_portfolio_context_from_state(state)

        history = state["risk_debate_state"]["history"]
        risk_debate_state = state["risk_debate_state"]
        research_plan = state["investment_plan"]
        trader_plan = state["trader_investment_plan"]

        past_context = state.get("past_context", "")
        execution_instructions = ""
        if weight_backtest:
            execution_instructions = """
The simulator uses only the structured target_weight to rebalance once at the next trading session's open.
The resulting exposure is evaluated through the exit specified in the forecast objective.
Set target_weight to a single number for the desired exposure after that rebalance. From an all-cash
portfolio, choose positive for a new long, zero to stay in cash, or negative for a new short.
The Target Weight line displays the exact value from target_weight. Describe the next-open decision
in the Executive Summary and explain its rationale in the Investment Thesis. Keep the direction consistent
with target_weight and the current portfolio. Do not repeat the numeric target in prose or give a range,
share or dollar quantities, separate orders, staged execution, or another execution time. Treat any
price levels or future events as evidence for reassessment at a later decision, not as order triggers.
"""
        sec_earnings = state.get("sec_earnings", "")
        earnings_context = ""
        if sec_earnings:
            earnings_context = f"""
Official SEC earnings evidence:
{sec_earnings}

Use the dated Item 2.02 exhibit to resolve conflicts about reported results or management guidance.
An earlier 10-Q does not invalidate a newer release. Distinguish reported results from adjusted
figures and forward guidance. Explain the release's effect on the decision when it is material.
"""
        lessons_line = (
            f"- Lessons from prior decisions and outcomes:\n{past_context}\n"
            if past_context
            else ""
        )

        prompt = f"""As the Portfolio Manager, synthesize the risk analysts' debate and deliver the final trading decision.

{instrument_context}

{get_forecast_context_from_state(state)}

{portfolio_context}

---

Choose a target signed position weight between -1 (full short) and 1 (full long), as a fraction of portfolio equity; 0 means flat. Base it on the current portfolio when provided. The target weight governs the position. Hold means retain the current exposure; Sell may include a short position.
{execution_instructions}

**Rating Scale** (use exactly one):
- **Buy**: Strong conviction to enter or add to position
- **Overweight**: Favorable outlook, increase exposure
- **Hold**: Maintain current position, no action needed
- **Underweight**: Reduce exposure, take partial profits
- **Sell**: Exit, avoid entry, or establish a short position

**Context:**
- Research Manager's investment plan: **{research_plan}**
- Trader's transaction proposal: **{trader_plan}**
{lessons_line}{earnings_context}
**Risk Analysts Debate History:**
{history}

---

Ground every conclusion in specific evidence from the analysts. The risk debate always contains conflicting stances; deciding which is stronger is the job, so conflict alone is not a reason to Hold. Commit to the stronger case, sized by how decisively it wins. Choose Hold only when the evidence is still balanced after that weighing, or too thin to support a call; do not force a direction to appear decisive. Weigh the analysts on their merits, independent of speaking order.

## Output

Write these sections, in this order, starting with the rating on its own line:

- **Rating**: exactly one of Buy / Overweight / Hold / Underweight / Sell
- **Executive Summary**: the call and how to act on it
- **Investment Thesis**: the evidence that decided it, and what would change it

{NO_EXTERNAL_TOOLS}{get_language_instruction(decision_labels="the Rating")}"""

        # The typed rating is the decision; the rendered text only carries it.
        # Read back from text, a rating the thesis quotes could replace it.
        decision = invoke_structured(structured_llm, prompt, "Portfolio Manager")
        if decision is not None:
            final_trade_decision = render_pm_decision(decision)
            final_rating = decision.rating.value
            final_target_weight = decision.target_weight
        else:
            final_trade_decision = llm.invoke(prompt).content
            final_rating = parse_rating(final_trade_decision)
            final_target_weight = None

        new_risk_debate_state = {
            "history": risk_debate_state["history"],
            "aggressive_history": risk_debate_state["aggressive_history"],
            "conservative_history": risk_debate_state["conservative_history"],
            "neutral_history": risk_debate_state["neutral_history"],
            "latest_speaker": "Judge",
            "current_aggressive_response": risk_debate_state[
                "current_aggressive_response"
            ],
            "current_conservative_response": risk_debate_state[
                "current_conservative_response"
            ],
            "current_neutral_response": risk_debate_state["current_neutral_response"],
            "count": risk_debate_state["count"],
        }

        return {
            "risk_debate_state": new_risk_debate_state,
            "final_trade_decision": final_trade_decision,
            "final_rating": final_rating,
            "final_target_weight": final_target_weight,
        }

    return portfolio_manager_node


def create_probability_forecaster(llm):
    structured_llm = bind_structured(
        llm, UpsideForecast, "Portfolio Manager upside forecast"
    )

    def forecast(state) -> dict:
        debate = state["risk_debate_state"]
        prompt = f"""Estimate a single probability for {state['company_of_interest']}.
{get_forecast_context_from_state(state)}
Estimate the probability that the exit adjusted open is strictly greater than the entry adjusted open.
Forecast the asset's return without conditioning on current holdings or risk preferences.
Return only probability_up as a number from 0 to 1. Use 0.5 when the evidence
supports equal odds. Synthesize the evidence without treating a trade proposal
or its position size as a probability.

{get_instrument_context_from_state(state)}
Research plan: {state['investment_plan']}
Trader proposal: {state['trader_investment_plan']}
Risk debate: {debate['history']}
Official SEC earnings evidence: {state.get('sec_earnings', '')}

{NO_EXTERNAL_TOOLS}"""
        parsed = invoke_structured(structured_llm, prompt, "Portfolio Manager upside forecast")
        try:
            decision = UpsideForecast.model_validate(parsed)
        except ValidationError as exc:
            raise ValueError(
                f"No valid PM upside probability for {state['trade_date']}; stopping"
            ) from exc
        probability = decision.probability_up
        rating = rating_from_probability(probability)
        return {
            "risk_debate_state": {**debate, "latest_speaker": "Judge"},
            "final_trade_decision": f"**Rating**: {rating}\n\n**Probability Up**: {probability}",
            "final_rating": rating,
            "final_probability_up": probability,
        }

    return forecast
