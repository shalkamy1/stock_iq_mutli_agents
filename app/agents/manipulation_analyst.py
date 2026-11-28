"""
manipulation_analyst.py — Agent 4b: Runs hybrid rule-based manipulation risk scoring.
"""
import logging
import asyncio
from app.agents.state import AgentState
from app.services.manipulation_service import run_manipulation_scoring

logger = logging.getLogger(__name__)

def _run_manipulation_sync(df, ticker: str, anomaly_assessment: dict) -> dict:
    """Wraps the synchronous manipulation scoring for thread execution."""

    class _AnomalyProxy:
        """Adapter so run_manipulation_scoring can read anomaly_assessment dict."""
        def __init__(self, d: dict):
            self.contamination_rate = d.get("contamination_rate", 0.0)
            self.anomaly_dates = d.get("recent_anomalies", [])

    anomaly_proxy = _AnomalyProxy(anomaly_assessment) if anomaly_assessment else None
    report = run_manipulation_scoring(df=df, ticker=ticker, anomaly_report=anomaly_proxy)
    return report.to_dict()

async def manipulation_analyst_node(state: AgentState) -> dict:
    """Agent 4b: Runs manipulation risk scoring on price/volume data."""
    ticker = state["ticker"]
    logger.info(f"[{ticker}] Running Manipulation Analyst...")

    price_data = state.get("price_data", {})
    if not price_data or "history" not in price_data:
        return {"manipulation_assessment": {}, "manipulation_signal": 0.0}

    df = price_data["history"]
    anomaly_assessment = state.get("anomaly_assessment", {})

    result = await asyncio.to_thread(_run_manipulation_sync, df, ticker, anomaly_assessment)

    score = result.get("score", 0.0)
    # Convert 0-100 score to 0..-1 signal: higher score = more negative signal
    manipulation_signal = max(-1.0, -(score / 100.0))

    return {
        "manipulation_assessment": result,
        "manipulation_signal": round(manipulation_signal, 3)
    }
