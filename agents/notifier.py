import logging
from models.state import AgentState
from tools.telegram_tools import send_telegram_message

logger = logging.getLogger(__name__)

async def notifier_node(state: AgentState) -> dict:
    """
    Agent 6: Sends the Telegram notification.
    """
    ticker = state["ticker"]
    logger.info(f"[{ticker}] Running Notifier...")
    
    price = state.get("price_data", {}).get("quote", {}).get("current_price", 0.0)
    recommendation = state.get("recommendation", "HOLD")
    confidence = state.get("confidence", 0)
    
    # Formatting technical details
    indicators = state.get("indicators", {})
    if isinstance(indicators, str):
        tech_details = f"Technical data unavailable ({indicators})"
    else:
        tech_details = f"RSI {indicators.get('RSI', 0):.1f} | MACD {indicators.get('MACD_signal', 'Neutral')} | {indicators.get('BB_signal', 'Neutral')}"
    
    sentiment_score = state.get("sentiment_signal", 0.0)
    risk_level = state.get("risk_assessment", {}).get("level", "UNKNOWN")
    reasoning = state.get("reasoning", "")
    
    sent = await send_telegram_message(
        ticker=ticker,
        price=price,
        recommendation=recommendation,
        confidence=confidence,
        technical_details=tech_details,
        sentiment_score=sentiment_score,
        risk_level=risk_level,
        reasoning=reasoning,
        fair_value=state.get("fair_value", {})
    )
    
    return {"notification_sent": sent}

