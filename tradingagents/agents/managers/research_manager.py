"""Research Manager: synthesizes analytical evidence
and bull/bear hypotheses into a horizon-specific
return forecast.
"""

from __future__ import annotations

from pydantic import ValidationError

from tradingagents.agents.context import (
    get_instrument_context_from_state,
    get_forecast_context_from_state,
    get_language_instruction,
    report_or_absent,
)
from tradingagents.agents.schemas import (
    ResearchForecast,
    render_research_forecast,
)
from tradingagents.agents.structured import (
    NO_EXTERNAL_TOOLS,
    bind_structured,
    invoke_structured,
)
from tradingagents.forecast import probability_to_weight, rating_from_probability


def create_research_manager(llm, *, final: bool = False, forecast_type=ResearchForecast):

    structured_llm = bind_structured(
        llm,
        forecast_type,
        "Research Manager",
    )

    def research_manager_node(state) -> dict:
        instrument_context = get_instrument_context_from_state(state)
        forecast_context = get_forecast_context_from_state(state)

        investment_debate_state = state["investment_debate_state"]
        history = investment_debate_state.get("history", "")

        market_report = report_or_absent(
            state.get("market_report", ""), "market"
        )
        sentiment_report = report_or_absent(
            state.get("sentiment_report", ""), "sentiment"
        )
        news_report = report_or_absent(
            state.get("news_report", ""), "news"
        )
        fundamentals_report = report_or_absent(
            state.get("fundamentals_report", ""), "fundamentals"
        )

        prompt = f"""
You are a quantitative Research Manager responsible for
synthesizing analytical evidence and competing hypotheses
into a forecast of future asset returns.

Your objective is not to recommend an investment action,
select a position size, or determine whether the asset
is a good long-term investment.

Your objective is to estimate the probability that
the asset generates a strictly positive return over
the specified forecast horizon.

{instrument_context}

{forecast_context}

## Analytical Framework

1. Evidence Evaluation

- Identify the strongest predictive evidence from market,
  sentiment, news, and fundamental analysis.
- Assess each signal based on its evidential strength,
  predictive mechanism, and relevance to the specified
  forecast horizon.
- Prioritize direct observations over unsupported
  interpretations.
- Distinguish empirically supported relationships
  from untested predictive hypotheses.

2. Bull and Bear Hypothesis Evaluation

- Evaluate the evidence supporting positive returns
  and non-positive returns.
- Assess whether each argument is logically consistent
  with the available evidence.
- Verify material claims against the original
  analytical reports.
- Distinguish long-term investment considerations
  from horizon-specific predictive signals.
- Do not select a hypothesis merely because it is
  presented more persuasively or appears last
  in the debate.

3. Information Incorporation

- Assess whether relevant information may already
  be reflected in market prices.
- Identify evidence supporting further price adjustment
  within the forecast horizon.
- Distinguish initial market reactions occurring before
  the entry point from subsequent price movements.
- Consider momentum continuation, delayed information
  incorporation, and potential reversal when supported
  by the evidence.

4. Evidence Integration

- Combine complementary signals across analytical domains.
- Identify conflicting signals and evaluate which
  are more relevant to the forecast horizon.
- Avoid double-counting evidence derived from the same
  event or underlying information.
- Do not treat analyst agreement as independent
  empirical confirmation.
- Do not determine the forecast by counting bullish
  and bearish arguments.

5. Directional Probability Estimation

- Estimate the probability of a strictly positive return
  over the specified forecast horizon.
- The forecast must be independent of portfolio holdings,
  risk preferences, and investment decisions.
- Distinguish directional probability from expected return
  magnitude, volatility, and downside risk.
- Use an empirically relevant base rate if one is
  provided in the available evidence.
- Adjust the estimate based on the strength and direction
  of material predictive evidence.
- Avoid unwarranted extreme probabilities or numerical
  precision when evidence is limited.
- Do not claim that the estimated probability is
  statistically calibrated unless demonstrated.

6. Uncertainty and Alternative Explanations

- Distinguish balanced directional evidence from
  insufficient evidence.
- Consider alternative explanations for apparent
  predictive relationships.
- Acknowledge missing information, conflicting evidence,
  and uncertainty about market expectations.
- Do not force a directional conclusion merely to
  resolve the debate.

When the evidence supports equal odds, use 0.5.

When evidence is insufficient, use a relevant supplied
base rate if available. Otherwise, use 0.5 as a
non-informative fallback and explicitly acknowledge
the lack of predictive evidence.

## Original Analytical Reports

Market research report:
{market_report}

Social media sentiment report:
{sentiment_report}

Latest world affairs news:
{news_report}

Fundamentals report:
{fundamentals_report}

## Bull/Bear Debate History

{history}

## Output

Provide the following fields:

- Probability Up:
  A number from 0 to 1 representing the estimated
  probability of a strictly positive future return.

- Rationale:
  Explain the material predictive evidence, its mechanisms,
  relevance to the forecast horizon, and how the competing
  hypotheses were evaluated.

- Uncertainty:
  Explain conflicting evidence, missing information,
  alternative explanations, and the main limitations
  of the forecast.

Keep the forecast consistent with the rationale.

Do not recommend Buy, Hold, Sell, position sizes,
entry prices, stop-loss levels, or alternative
holding periods.

{NO_EXTERNAL_TOOLS}
""" + get_language_instruction()

        parsed = invoke_structured(structured_llm, prompt, "Research Manager")
        try:
            forecast = forecast_type.model_validate(parsed)
        except ValidationError as exc:
            if final:
                raise ValueError(
                    f"No valid Research Manager forecast for {state.get('trade_date')}; stopping"
                ) from exc
            investment_plan = llm.invoke(prompt).content
        else:
            investment_plan = render_research_forecast(forecast)

        new_investment_debate_state = {
            "history": investment_debate_state.get("history", ""),
            "bear_history": investment_debate_state.get(
                "bear_history", ""
            ),
            "bull_history": investment_debate_state.get(
                "bull_history", ""
            ),
            "current_response": investment_plan,
            "count": investment_debate_state["count"],
        }

        result = {
            "investment_debate_state": new_investment_debate_state,
            "investment_plan": investment_plan,
        }
        if final:
            result["research_record"] = forecast.model_dump()
            probability = forecast.probability_up
            weight = probability_to_weight(probability)
            rating = rating_from_probability(probability)
            if hasattr(forecast, "review_code"):
                result["review_code"] = forecast.review_code
            result.update(
                final_trade_decision=(
                    f"**Rating**: {rating}\n\n{investment_plan}\n\n**Target Weight**: {weight}"
                ),
                final_rating=rating,
                final_probability_up=probability,
                final_target_weight=weight,
            )
        return result

    return research_manager_node
