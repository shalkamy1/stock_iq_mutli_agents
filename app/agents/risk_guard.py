"""
risk_guard.py — Agent 5: Volatility gate using ATR and 10-day standard deviation.
"""
import logging
from app.agents.state import AgentState
from tools.ta_tools import compute_risk_metrics

logger = logging.getLogger(__name__)

def risk_guard_node(state: AgentState) -> dict:
    """Agent 5: Calculates ATR and volatility to set the risk level and pass/fail gate."""
    ticker = state["ticker"]
    logger.info(f"[{ticker}] Running Risk Guard...")

    price_data = state.get("price_data", {})
    if not price_data or "history" not in price_data:
        return {"risk_assessment": {"level": "HIGH", "passes": False}}

    df = price_data["history"]
    metrics = compute_risk_metrics(df)
    volatility = metrics["volatility"]
    vol_pct = volatility * 100

    if vol_pct < 2.0:
        level = "LOW"
        passes = True
    elif 2.0 <= vol_pct <= 5.0:
        level = "MEDIUM"
        passes = True
    else:
        level = "HIGH"
        passes = False

    return {
        "risk_assessment": {
            "level": level,
            "volatility_pct": vol_pct,
            "atr": metrics["atr"],
            "passes": passes
        }
    }
