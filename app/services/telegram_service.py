"""
telegram_service.py — Telegram bot notification service.
"""
import logging
from datetime import datetime, timezone
from telegram import Bot
from app.config import settings

logger = logging.getLogger(__name__)

def _format_recommendation_message(state: dict) -> str:
    ticker = state["ticker"]
    
    price_data = state.get("price_data", {})
    price = 0.0
    if isinstance(price_data, dict):
        price = price_data.get("quote", {}).get("current_price") or price_data.get("close") or 0.0
    try:
        price = float(price)
    except (ValueError, TypeError):
        price = 0.0
        
    recommendation = state.get("recommendation", "HOLD")
    confidence = state.get("confidence", 0)
    
    # Formatting technical details
    indicators = state.get("indicators", {})
    if isinstance(indicators, str):
        tech_details = f"Technical data unavailable ({indicators})"
    else:
        rsi_val = indicators.get("RSI")
        if rsi_val is None:
            rsi_val = indicators.get("rsi", 0.0)
            
        macd_sig = indicators.get("MACD_signal")
        if macd_sig is None:
            macd_sig = indicators.get("macd_signal", "Neutral")
            
        bb_sig = indicators.get("BB_signal")
        if bb_sig is None:
            bb_sig = indicators.get("bb_signal", "Neutral")
            
        tech_details = f"RSI {rsi_val:.1f} | MACD {macd_sig} | {bb_sig}"
    
    sentiment_score = state.get("sentiment_signal", 0.0)
    risk_assessment = state.get("risk_assessment", {})
    risk_level = "UNKNOWN"
    if isinstance(risk_assessment, dict):
        risk_level = risk_assessment.get("level", "UNKNOWN")
        
    reasoning = state.get("reasoning", "")
    fair_value = state.get("fair_value", {})
    
    # Format recommendation color
    rec_color = "🟢" if recommendation == "BUY" else "🔴" if recommendation == "SELL" else "🟡"
    
    # Format Sentiment text
    sentiment_text = "Positive" if sentiment_score > 0.2 else "Negative" if sentiment_score < -0.2 else "Neutral"
    sentiment_sign = f"+{sentiment_score:.2f}" if sentiment_score > 0 else f"{sentiment_score:.2f}"

    # Format Fair Value block
    fv_block = ""
    if fair_value and isinstance(fair_value, dict) and fair_value.get("consensus"):
        consensus = fair_value["consensus"]
        upside_pct = fair_value.get("upside_pct", 0.0)
        estimates = fair_value.get("estimates", {})
        upside_icon = "🔺" if upside_pct > 0 else "🔻"
        est_lines = " | ".join(f"{k.split()[0]}: ${v}" for k, v in estimates.items())
        fv_block = (
            f"\n💎 *Fair Value*: ${consensus:.2f} "
            f"({upside_icon}{upside_pct:+.1f}%)\n"
            f"   _{est_lines}_"
        )

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    message = f"""📊 *{ticker}*
💰 Current Price: ${price:.2f}{fv_block}

{rec_color} *RECOMMENDATION: {recommendation}*
📈 Confidence: {confidence}%

📉 Technical: {tech_details}
📰 News Sentiment: {sentiment_text} ({sentiment_sign})
🛡️ Risk Level: {risk_level}

💬 _{reasoning}_

⏰ {now_utc}"""
    return message

async def _send_telegram_message(message: str) -> bool:
    bot_token = settings.telegram.bot_token
    chat_id = settings.telegram.chat_id
    
    if not bot_token or not chat_id:
        logger.warning("Telegram credentials not configured. Skipping notification.")
        return False
        
    try:
        bot = Bot(token=bot_token)
        await bot.send_message(
            chat_id=chat_id,
            text=message,
            parse_mode="Markdown"
        )
        return True
    except Exception as e:
        logger.error(f"Failed to send Telegram message: {e}")
        return False

async def send_recommendation(state: dict) -> None:
    """
    Formats and sends a recommendation Telegram message.
    Called as a fire-and-forget background task from supervisor.
    Never raises — logs errors silently so it never blocks the agent graph.
    """
    try:
        message = _format_recommendation_message(state)
        await _send_telegram_message(message)
    except Exception as e:
        logger.error(f"Telegram send failed: {e}")
