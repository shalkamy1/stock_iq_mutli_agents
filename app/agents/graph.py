"""
graph.py — Builds and compiles the LangGraph multi-agent workflow.
"""
from langgraph.graph import StateGraph, START, END
from app.agents.state import AgentState
from app.agents.data_collector import data_collector_node
from app.agents.technical_analyst import technical_analyst_node
from app.agents.news_analyst import news_analyst_node
from app.agents.fair_value_analyst import fair_value_analyst_node
from app.agents.anomaly_analyst import anomaly_analyst_node
from app.agents.manipulation_analyst import manipulation_analyst_node
from app.agents.risk_guard import risk_guard_node
from app.agents.supervisor import supervisor_node

def check_validity(state: AgentState) -> str:
    """Conditional edge: if no price data fetched, short-circuit to END."""
    price_data = state.get("price_data", {})
    if not price_data or "history" not in price_data:
        return "end"
    return "risk_guard"

def build_graph():
    """
    Builds and compiles the LangGraph StateGraph.

    Pipeline:
        data_collector
            └── technical_analyst
                    ├── news_analyst ──────────────────────────────┐
                    ├── fair_value_analyst ─────────────────────────┤
                    ├── anomaly_analyst ───────► manipulation_analyst ─► risk_guard ─► supervisor ─► END
                    └── (anomaly feeds manipulation via state)
    """
    workflow = StateGraph(AgentState)

    workflow.add_node("data_collector",       data_collector_node)
    workflow.add_node("technical_analyst",    technical_analyst_node)
    workflow.add_node("news_analyst",         news_analyst_node)
    workflow.add_node("fair_value_analyst",   fair_value_analyst_node)
    workflow.add_node("anomaly_analyst",      anomaly_analyst_node)
    workflow.add_node("manipulation_analyst", manipulation_analyst_node)
    workflow.add_node("risk_guard",           risk_guard_node)
    workflow.add_node("supervisor",           supervisor_node)

    # Core pipeline
    workflow.add_edge(START,               "data_collector")
    workflow.add_edge("data_collector",    "technical_analyst")

    # Parallel analysis after technical
    workflow.add_edge("technical_analyst", "news_analyst")
    workflow.add_edge("technical_analyst", "fair_value_analyst")
    workflow.add_edge("technical_analyst", "anomaly_analyst")

    # Anomaly feeds manipulation, then both converge at risk_guard
    workflow.add_edge("anomaly_analyst",      "manipulation_analyst")
    workflow.add_edge("news_analyst",         "risk_guard")
    workflow.add_edge("fair_value_analyst",   "risk_guard")
    workflow.add_edge("manipulation_analyst", "risk_guard")

    # Conditional: skip to END if data collector found nothing
    workflow.add_conditional_edges(
        "data_collector",
        check_validity,
        {"risk_guard": "technical_analyst", "end": END}
    )

    workflow.add_edge("risk_guard",  "supervisor")
    workflow.add_edge("supervisor",  END)

    return workflow.compile()
