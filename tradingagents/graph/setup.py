import logging
from collections import Counter
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from tradingagents.agents import (
    create_aggressive_debator,
    create_bear_researcher,
    create_bull_researcher,
    create_conservative_debator,
    create_fundamentals_analyst,
    create_market_analyst,
    create_neutral_debator,
    create_news_analyst,
    create_portfolio_manager,
    create_research_manager,
    create_sentiment_analyst,
    create_trader,
)
from tradingagents.agents.analysts.turn import WRAP_UP
from tradingagents.agents.state import AgentState
from tradingagents.dataflows.date_window import available_information_date
from tradingagents.dataflows.vendors.sec_earnings import get_sec_earnings
from tradingagents.forecast import GraphMode

from .analyst_execution import build_analyst_execution_plan
from .conditional_logic import ConditionalLogic

logger = logging.getLogger(__name__)

# Every target a shared conditional router can return. Each edge driven by the
# router maps all of them, so a fall-through return (e.g. under prompt/i18n/
# refactor drift in the speaker labels) can never hit a missing path_map entry
# and crash LangGraph mid-run (#1088).
DEBATE_PATH_MAP = {
    "Bull Researcher": "Bull Researcher",
    "Bear Researcher": "Bear Researcher",
    "Research Manager": "Research Manager",
}
RISK_ANALYSIS_PATH_MAP = {
    "Aggressive Analyst": "Aggressive Analyst",
    "Conservative Analyst": "Conservative Analyst",
    "Neutral Analyst": "Neutral Analyst",
    "Portfolio Manager": "Portfolio Manager",
}


def _tools_or_done(state) -> str:
    """Route an analyst's turn: run its tool calls, or finish with its report."""
    return "tools" if state["messages"][-1].tool_calls else END


def _analyst_graph(spec, agent, max_tool_rounds: int):
    """One analyst as a graph of its own: the model and its tools, on a private message history.
    => 각 analyst 별로 조회결과랑 도구 호출을 제각각으로 설계한다.

    It returns only its report, so analysts running side by side never write the
    same key, and its tool calls never reach the other analysts' messages. After
    ``max_tool_rounds`` rounds of tool calls it is told to write its report, and
    that turn ends it whatever it answers, so a model that keeps calling tools
    cannot run the graph into its recursion limit (#1420).
    """
    output = TypedDict(f"{spec.key.capitalize()}Report", {spec.report_key: str})
    graph = StateGraph(AgentState, output_schema=output)
    graph.add_node("agent", agent)
    graph.add_edge(START, "agent")
    if not spec.tools:
        graph.add_edge("agent", END)
        return graph.compile()

    def calls(messages):
        return [
            call["name"]
            for m in messages
            for call in (getattr(m, "tool_calls", None) or [])
        ]

    def rounds(messages) -> int:
        return sum(1 for m in messages if getattr(m, "tool_calls", None))

    def more_or_wrap_up(state) -> str:
        return "wrap_up" if rounds(state["messages"]) >= max_tool_rounds else "agent"

    def wrap_up(state):
        repeated = ", ".join(
            f"{name} x{n}"
            for name, n in Counter(calls(state["messages"])).most_common()
        )
        logger.warning(
            "%s used its %d tool rounds (%s); asking for its report",
            spec.agent_node,
            max_tool_rounds,
            repeated,
        )
        return agent({**state, "messages": [*state["messages"], HumanMessage(WRAP_UP)]})

    graph.add_node("tools", ToolNode(list(spec.tools)))
    graph.add_node("wrap_up", wrap_up)
    graph.add_conditional_edges("agent", _tools_or_done, ["tools", END])
    graph.add_conditional_edges("tools", more_or_wrap_up, ["agent", "wrap_up"])
    graph.add_edge("wrap_up", END)
    return graph.compile()


class GraphSetup:
    """Handles the setup and configuration of the agent graph."""

    def __init__(
        self,
        quick_thinking_llm: Any,
        deep_thinking_llm: Any,
        conditional_logic: ConditionalLogic,
        max_tool_rounds: int,
        *,
        weight_backtest: bool = False,
        probability_sizing: bool = False,
        mode: GraphMode = GraphMode.FULL,
    ):
        """Initialize with required components."""
        self.quick_thinking_llm = quick_thinking_llm
        self.deep_thinking_llm = deep_thinking_llm
        self.conditional_logic = conditional_logic
        self.max_tool_rounds = max_tool_rounds
        self.weight_backtest = weight_backtest
        self.probability_sizing = probability_sizing
        self.mode = GraphMode(mode)

    def setup_graph(
        self,
        selected_analysts=("market", "social", "news", "fundamentals"),
        memory_node=None,
        *, analyst_factory=None, research_forecast=None,
    ):
        """Set up and compile the agent workflow graph.

        Args:
            selected_analysts (list): List of analyst types to include. Options are:
                - "market": Market analyst
                - "social": Sentiment analyst
                - "news": News analyst
                - "fundamentals": Fundamentals analyst
            analyst_factory: Optional factory for tool-free reports from bundled
                evidence. Receives the analyst spec and the quick-thinking model.
            research_forecast: Optional schema for a final research forecast.
            memory_node: Node that settles past decisions and returns the run's
                ``past_context``. It runs alongside the analysts.
        """
        plan = build_analyst_execution_plan(selected_analysts)

        analyst_factories = {
            "market": lambda: create_market_analyst(self.quick_thinking_llm),
            "social": lambda: create_sentiment_analyst(self.quick_thinking_llm),
            "news": lambda: create_news_analyst(self.quick_thinking_llm),
            "fundamentals": lambda: create_fundamentals_analyst(
                self.quick_thinking_llm
            ),
        }

        bull_researcher_node = create_bull_researcher(self.quick_thinking_llm)
        bear_researcher_node = create_bear_researcher(self.quick_thinking_llm)
        workflow = StateGraph(AgentState)

        for spec in plan.specs:
            if analyst_factory is not None:
                workflow.add_node(spec.agent_node, analyst_factory(spec, self.quick_thinking_llm))
                continue
            workflow.add_node(
                spec.agent_node,
                _analyst_graph(
                    spec, analyst_factories[spec.key](), self.max_tool_rounds
                ),
            )

        workflow.add_node("Bull Researcher", bull_researcher_node)
        workflow.add_node("Bear Researcher", bear_researcher_node)

        # The analysts work at the same time; the research debate starts once
        # every one of them has filed its report. The memory log settles past
        # decisions alongside them: only the Portfolio Manager reads its lessons.
        first_steps = [spec.agent_node for spec in plan.specs]
        earnings_readers = {
            spec.agent_node for spec in plan.specs
            if analyst_factory is None and spec.key in {"news", "fundamentals"}
        }
        if earnings_readers:
            def load_sec_earnings(state):
                if state.get("asset_type", "stock") != "stock":
                    return {}
                return {"sec_earnings": get_sec_earnings(
                    state["company_of_interest"], available_information_date(state)
                )}

            workflow.add_node("SEC Earnings", load_sec_earnings)
            workflow.add_edge(START, "SEC Earnings")
        if memory_node is not None:
            workflow.add_node("Memory Log", memory_node)
            first_steps.append("Memory Log")
        for node in first_steps:
            workflow.add_edge("SEC Earnings" if node in earnings_readers else START, node)
        workflow.add_edge(first_steps, "Bull Researcher")

        # Both research-debate edges share the complete DEBATE_PATH_MAP (#1088).
        for debate_node in ("Bull Researcher", "Bear Researcher"):
            workflow.add_conditional_edges(
                debate_node,
                self.conditional_logic.should_continue_debate,
                DEBATE_PATH_MAP,
            )
        if self.mode == GraphMode.RESEARCH:
            self._add_research_path(workflow, research_forecast)
        else:
            self._add_full_path(workflow)
        return workflow

    def _add_research_path(self, workflow, schema=None):
        options = {"forecast_type": schema} if schema is not None else {}
        workflow.add_node("Research Manager", create_research_manager(self.deep_thinking_llm, final=True, **options))
        workflow.add_edge("Research Manager", END)

    def _add_full_path(self, workflow):
        workflow.add_node("Research Manager", create_research_manager(self.deep_thinking_llm))
        workflow.add_node("Trader", create_trader(self.quick_thinking_llm))
        workflow.add_node("Aggressive Analyst", create_aggressive_debator(self.quick_thinking_llm))
        workflow.add_node("Neutral Analyst", create_neutral_debator(self.quick_thinking_llm))
        workflow.add_node("Conservative Analyst", create_conservative_debator(self.quick_thinking_llm))
        workflow.add_node("Portfolio Manager", create_portfolio_manager(
            self.deep_thinking_llm,
            weight_backtest=self.weight_backtest,
            probability_sizing=self.probability_sizing,
        ))
        workflow.add_edge("Research Manager", "Trader")
        workflow.add_edge("Trader", "Aggressive Analyst")
        # All three risk edges share the complete RISK_ANALYSIS_PATH_MAP (#1088).
        for risk_node in (
            "Aggressive Analyst",
            "Conservative Analyst",
            "Neutral Analyst",
        ):
            workflow.add_conditional_edges(
                risk_node,
                self.conditional_logic.should_continue_risk_analysis,
                RISK_ANALYSIS_PATH_MAP,
            )

        workflow.add_edge("Portfolio Manager", END)
