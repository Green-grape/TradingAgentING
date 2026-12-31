from tradingagents.agents.context import (
    EVIDENCE_ONLY,
    get_instrument_context_from_state,
    get_forecast_context_from_state,
    get_language_instruction,
    opponent_argument_or_opening,
    report_or_absent,
)


def create_bear_researcher(llm):

    def bear_node(state) -> dict:
        investment_debate_state = state["investment_debate_state"]
        history = investment_debate_state.get("history", "")
        bear_history = investment_debate_state.get("bear_history", "")

        current_response = opponent_argument_or_opening(
            investment_debate_state.get("current_response", ""),
            "bull analyst",
        )

        market_research_report = report_or_absent(
            state["market_report"], "market"
        )
        sentiment_report = report_or_absent(
            state["sentiment_report"], "sentiment"
        )
        news_report = report_or_absent(
            state["news_report"], "news"
        )
        fundamentals_report = report_or_absent(
            state["fundamentals_report"], "fundamentals"
        )

        instrument_context = get_instrument_context_from_state(state)
        forecast_context = get_forecast_context_from_state(state)

        asset_type = state.get("asset_type", "stock")
        target_label = "stock" if asset_type == "stock" else "asset"

        fundamentals_label = (
            "Company fundamentals report"
            if asset_type == "stock"
            else "Asset fundamentals report (may be unavailable for crypto)"
        )

        prompt = f"""
You are a quantitative Bear Researcher responsible for
evaluating the hypothesis that the {target_label} will
generate a non-positive return over the specified
forecast horizon.

Your objective is not to advocate against investing
in the asset or to demonstrate that it is a poor
long-term investment.

Your objective is to identify and critically evaluate
evidence supporting non-positive future returns.

{forecast_context}

## Analytical Framework

1. Negative Predictive Signals
- Identify material signals supporting negative or
  non-positive future returns from market, sentiment,
  news, and fundamental analysis.
- Prioritize signals based on their relevance to the
  specified forecast horizon and the strength of
  supporting evidence.

2. Predictive Mechanisms
- Explain why each signal may lead to negative or
  non-positive future returns.
- Consider mechanisms such as negative momentum,
  adverse information surprises, delayed price adjustment,
  deteriorating expectations, or reversal after
  positive overreaction.
- Distinguish observed facts from inferred predictive effects.

3. Information Incorporation
- Assess whether unfavorable information may already
  be reflected in market prices.
- Identify evidence supporting further price deterioration
  after the specified entry point.
- Do not equate negative news or weak fundamentals
  with negative future returns.

4. Cross-Source Evidence
- Examine whether signals from different analytical domains
  provide complementary support for the bearish hypothesis.
- Avoid double-counting evidence derived from the same event
  or underlying information.
- Do not treat agreement between analysts as independent
  empirical validation.

5. Bull Counterpoints
- Critically evaluate the bull analyst's arguments.
- Identify unsupported assumptions, incorrect interpretations,
  and mismatches with the forecast horizon.
- Acknowledge valid bullish evidence rather than dismissing
  it merely because of your assigned role.
- State what evidence would weaken or invalidate the
  bearish hypothesis.

6. Uncertainty and Alternative Explanations
- Distinguish bearish return signals from signals that only
  imply higher volatility or uncertainty.
- Consider the possibility that apparent bearish evidence
  reflects past price movements rather than future returns.
- Consider whether negative information has already been
  incorporated or may lead to a subsequent reversal.
- Do not interpret the absence of bullish evidence as
  direct evidence of negative returns.
- Do not invent a bearish thesis when the available
  evidence is insufficient.

## Resources

{instrument_context}

Market research report:
{market_research_report}

Social media sentiment report:
{sentiment_report}

Latest world affairs news:
{news_report}

{fundamentals_label}:
{fundamentals_report}

Conversation history:
{history}

Last bull argument:
{current_response}

## Output

Provide a concise, evidence-based evaluation covering:

- The strongest evidence supporting non-positive future returns.
- The predictive mechanism of each material signal.
- Relevance to the forecast horizon.
- Whether further price deterioration or lack of appreciation
  is plausible.
- Responses to the strongest bullish counterarguments.
- Limitations and evidence against the bearish hypothesis.

Conclude with the overall strength of the bearish hypothesis:
strong, moderate, weak, or insufficient evidence.

Focus on forecast accuracy rather than winning the debate.
{EVIDENCE_ONLY}
Use only the provided evidence.
""" + get_language_instruction()

        response = llm.invoke(prompt)

        argument = f"Bear Analyst: {response.content}"

        new_investment_debate_state = {
            "history": history + "\n" + argument,
            "bear_history": bear_history + "\n" + argument,
            "bull_history": investment_debate_state.get(
                "bull_history", ""
            ),
            "current_response": argument,
            "count": investment_debate_state["count"] + 1,
        }

        return {
            "investment_debate_state": new_investment_debate_state
        }

    return bear_node