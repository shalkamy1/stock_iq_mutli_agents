"""
technical_analyst.py — Agent 2: Computes technical indicators and generates a signal.
"""
import logging
from app.agents.state import AgentState
from tools.ta_tools import compute_technical_signals, compute_risk_metrics

logger = logging.getLogger(__name__)

def technical_analyst_node(state: AgentState) -> dict:
    """Agent 2: Computes technical indicators using pandas-ta and generates a signal."""
    ticker = state["ticker"]
    logger.info(f"[{ticker}] Running Technical Analyst...")

    price_data = state.get("price_data", {})
    if not price_data or "history" not in price_data:
        logger.warning(f"[{ticker}] No price data available for technical analysis.")
        return {"indicators": {}, "technical_signal": 0.0}

    df = price_data["history"]
    ta_results = compute_technical_signals(df)

    return {
        "indicators": ta_results["details"],
        "technical_signal": ta_results["signal"]
    }
