from langgraph.graph import StateGraph, START, END
from models.state import AgentState

from agents.data_collector import data_collector_node
from agents.technical_analyst import technical_analyst_node
from agents.news_analyst import news_analyst_node
from agents.fair_value_analyst import fair_value_analyst_node
from agents.risk_guard import risk_guard_node
from agents.supervisor import supervisor_node
from agents.notifier import notifier_node

def check_validity(state: AgentState) -> str:
    """
    Conditional edge function after risk_guard.
    If price_data is empty, skip to END. Otherwise, go to supervisor.
    """
    price_data = state.get("price_data", {})
    if not price_data or "history" not in price_data:
        return "end"
    return "supervisor"

def build_graph():
    """
    Builds and compiles the LangGraph StateGraph.

    Pipeline:
        data_collector
            └── technical_analyst
                    ├── news_analyst ────┐
                    └── fair_value_analyst ──► risk_guard ──► supervisor ──► notifier
    """
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("data_collector",      data_collector_node)
    workflow.add_node("technical_analyst",   technical_analyst_node)
    workflow.add_node("news_analyst",        news_analyst_node)
    workflow.add_node("fair_value_analyst",  fair_value_analyst_node)
    workflow.add_node("risk_guard",          risk_guard_node)
    workflow.add_node("supervisor",          supervisor_node)
    workflow.add_node("notifier",            notifier_node)

    # Edges: data → technical → [news + fair_value in parallel] → risk_guard
    workflow.add_edge(START,                "data_collector")
    workflow.add_edge("data_collector",     "technical_analyst")
    workflow.add_edge("technical_analyst",  "news_analyst")
    workflow.add_edge("technical_analyst",  "fair_value_analyst")
    workflow.add_edge("news_analyst",       "risk_guard")
    workflow.add_edge("fair_value_analyst", "risk_guard")

    # Conditional edge after risk_guard
    workflow.add_conditional_edges(
        "risk_guard",
        check_validity,
        {
            "supervisor": "supervisor",
            "end": END
        }
    )

    workflow.add_edge("supervisor", "notifier")
    workflow.add_edge("notifier",   END)

    # Compile graph
    app = workflow.compile()
    return app
