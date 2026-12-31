from tradingagents.agents.context import (
    EVIDENCE_ONLY,
    get_instrument_context_from_state,
    get_forecast_context_from_state,
    get_language_instruction,
    opponent_argument_or_opening,
    report_or_absent,
)


def create_bull_researcher(llm):

    def bull_node(state) -> dict:
        investment_debate_state = state["investment_debate_state"]
        history = investment_debate_state.get("history", "")
        bull_history = investment_debate_state.get("bull_history", "")

        current_response = opponent_argument_or_opening(
            investment_debate_state.get("current_response", ""),
            "bear analyst",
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
You are a quantitative Bull Researcher responsible for
evaluating the hypothesis that the {target_label} will
generate a strictly positive return over the specified
forecast horizon.

Your objective is not to advocate for buying the asset
or to demonstrate that it is a good long-term investment.

Your objective is to identify and critically evaluate
evidence supporting positive future returns.

{forecast_context}

## Analytical Framework

1. Positive Predictive Signals
- Identify material signals supporting positive future
  returns from market, sentiment, news, and fundamental
  analysis.
- Prioritize signals based on their relevance to the
  specified forecast horizon and the strength of
  supporting evidence.

2. Predictive Mechanisms
- Explain why each signal may lead to positive future
  returns.
- Consider mechanisms such as momentum continuation,
  positive information surprises, delayed price adjustment,
  improving expectations, or recovery from negative
  overreaction.
- Distinguish observed facts from inferred predictive effects.

3. Information Incorporation
- Assess whether favorable information may already be
  reflected in market prices.
- Identify evidence supporting further price appreciation
  after the specified entry point.
- Do not equate positive news or strong fundamentals
  with positive future returns.

4. Cross-Source Evidence
- Examine whether signals from different analytical domains
  provide complementary support for the bullish hypothesis.
- Avoid double-counting evidence derived from the same event
  or underlying information.
- Do not treat agreement between analysts as independent
  empirical validation.

5. Bear Counterpoints
- Critically evaluate the bear analyst's arguments.
- Identify unsupported assumptions, incorrect interpretations,
  and mismatches with the forecast horizon.
- Acknowledge valid bearish evidence rather than dismissing
  it merely because of your assigned role.
- State what evidence would weaken or invalidate the
  bullish hypothesis.

6. Uncertainty and Alternative Explanations
- Distinguish bullish return signals from signals that only
  imply higher volatility or uncertainty.
- Consider the possibility that apparent bullish evidence
  reflects past price movements rather than future returns.
- Do not invent a bullish thesis when the available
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

Last bear argument:
{current_response}

## Output

Provide a concise, evidence-based evaluation covering:

- The strongest evidence supporting positive future returns.
- The predictive mechanism of each material signal.
- Relevance to the forecast horizon.
- Whether further price appreciation is plausible.
- Responses to the strongest bearish counterarguments.
- Limitations and evidence against the bullish hypothesis.

Conclude with the overall strength of the bullish hypothesis:
strong, moderate, weak, or insufficient evidence.

Focus on forecast accuracy rather than winning the debate.
{EVIDENCE_ONLY}
Use only the provided evidence.
""" + get_language_instruction()

        response = llm.invoke(prompt)

        argument = f"Bull Analyst: {response.content}"

        new_investment_debate_state = {
            "history": history + "\n" + argument,
            "bull_history": bull_history + "\n" + argument,
            "bear_history": investment_debate_state.get(
                "bear_history", ""
            ),
            "current_response": argument,
            "count": investment_debate_state["count"] + 1,
        }

        return {
            "investment_debate_state": new_investment_debate_state
        }

    return bull_node