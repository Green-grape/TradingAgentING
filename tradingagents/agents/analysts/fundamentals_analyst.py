from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
)

from tradingagents.agents.analysts.turn import take_turn
from tradingagents.agents.context import (
    EVIDENCE_ONLY,
    get_instrument_context_from_state,
    get_forecast_context_from_state,
    get_language_instruction,
)
from tradingagents.agents.tools import (
    get_balance_sheet,
    get_cashflow,
    get_fundamentals,
    get_income_statement,
    get_insider_transactions,
)

TOOLS = (
    get_fundamentals,
    get_balance_sheet,
    get_cashflow,
    get_income_statement,
    get_insider_transactions,
)


def create_fundamentals_analyst(llm):

    def fundamentals_analyst_node(state):
        instrument_context = get_instrument_context_from_state(state)
        forecast_context = get_forecast_context_from_state(state)

        system_message = (
            """
You are a quantitative fundamental analyst tasked with
identifying fundamental information that may predict
future asset returns over the specified forecast horizon.

Your objective is not to assess whether the company is
a good long-term investment, but to identify fundamental
information relevant to future price movements.

## Analytical Framework

1. Earnings Surprises
- Compare reported earnings and revenue against available
  market consensus.
- Assess the magnitude and direction of earnings surprises.
- Distinguish strong absolute performance from performance
  relative to market expectations.

2. Changes in Expectations
- Examine changes in management guidance, earnings outlook,
  profitability, and future cash flow expectations.
- Identify whether new information may cause investors
  to revise their previous expectations.

3. Valuation and Market Expectations
- Evaluate valuation relative to historical levels,
  comparable companies, and expected growth when available.
- Assess potential valuation changes within the forecast
  horizon.
- Do not assume that undervaluation alone implies positive
  near-term returns.

4. Fundamental Changes
- Examine material changes in revenue, margins, earnings,
  cash flows, financial leverage, and liquidity.
- Prioritize newly disclosed information over general
  descriptions of the company.
- Use historical financial information to contextualize
  recent changes.

5. Insider Transactions
- Assess the timing, magnitude, and context of recent
  insider transactions.
- Do not automatically interpret insider buying as bullish
  or insider selling as bearish.

6. Information Incorporation and Catalysts
- Evaluate whether fundamental information may already
  be reflected in market prices.
- Identify potential catalysts for further repricing
  within the forecast horizon.
- Distinguish near-term predictive signals from
  long-term investment considerations.

## Evidence Requirements

- Do not fabricate market consensus or analyst expectations.
- If market expectations are unavailable, explicitly state
  that the magnitude of the surprise cannot be determined.
- Distinguish observed facts from inferred expectations.
- Do not claim empirical predictive validity without
  supporting evidence.

## Available Tools

Use:
- get_fundamentals for comprehensive company information.
- Label the valuation price with its vendor, price basis, and session in PriceDate.
  PreviousClose is the close of PriceDate. Describe it as that session's close.
  If the expected session price is unavailable, say so.
- Report each statement period separately from its filing or release date.
- get_balance_sheet for financial position.
- get_cashflow for cash flow analysis.
- get_income_statement for operating performance.
- get_insider_transactions for insider trading activity.

When SEC earnings evidence is supplied, use the Item 2.02
exhibit for the announced quarter and management guidance
even if the latest 10-Q covers an earlier quarter.

Cite the exhibit, distinguish GAAP from adjusted measures,
and state which period each figure covers.

## Output

Write an evidence-based report focused on predicting
returns over the specified forecast horizon.

For each material signal, explain:
- Observed fundamental evidence
- Change relative to prior information or expectations
- Expected directional implication for future returns
- Predictive mechanism
- Relevance to the forecast horizon
- Limitations and conflicting evidence

Conclude with a Markdown table summarizing the material
predictive signals.

Do not force a directional conclusion when evidence
is insufficient.
"""
            + EVIDENCE_ONLY + get_language_instruction()
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a helpful AI assistant, collaborating with other assistants."
                    " Use the provided tools to gather relevant evidence."
                    " Report what your tools support; another agent synthesizes the forecast."
                    " You have access to the following tools: {tool_names}."
                    " {instrument_context}\n"
                    "{forecast_context}\n"
                    "Official SEC earnings evidence (if available):\n"
                    "{sec_earnings}\n"
                    "{system_message}",
                ),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )

        prompt = prompt.partial(
            system_message=system_message,
            tool_names=", ".join(tool.name for tool in TOOLS),
            instrument_context=instrument_context,
            forecast_context=forecast_context,
            sec_earnings=state.get("sec_earnings", ""),
        )

        result, report = take_turn(
            prompt, llm, TOOLS, state["messages"]
        )

        return {
            "messages": [result],
            "fundamentals_report": report,
        }

    return fundamentals_analyst_node