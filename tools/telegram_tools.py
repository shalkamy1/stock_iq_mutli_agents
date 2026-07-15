from telegram import Bot
from config import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
import logging
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

async def send_telegram_message(
    ticker: str, price: float, recommendation: str, confidence: int,
    technical_details: str, sentiment_score: float, risk_level: str,
    reasoning: str
):
    """
    Sends a formatted notification to Telegram.
    """
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        logger.warning("Telegram credentials not configured. Skipping notification.")
        return False

    if recommendation == "HOLD" and confidence <= 70:
        logger.info(f"Skipping notification for {ticker} (HOLD with low confidence).")
        return False

    # Format recommendation color
    rec_color = "🟢" if recommendation == "BUY" else "🔴" if recommendation == "SELL" else "🟡"
    
    # Format Sentiment text
    sentiment_text = "Positive" if sentiment_score > 0.2 else "Negative" if sentiment_score < -0.2 else "Neutral"
    sentiment_sign = f"+{sentiment_score:.2f}" if sentiment_score > 0 else f"{sentiment_score:.2f}"

    # Current UTC time
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    message = f"""📊 *{ticker}*
💰 Current Price: ${price:.2f}

{rec_color} *RECOMMENDATION: {recommendation}*
📈 Confidence: {confidence}%

📉 Technical: {technical_details}
📰 News Sentiment: {sentiment_text} ({sentiment_sign})
🛡️ Risk Level: {risk_level}

💬 _{reasoning}_

⏰ {now_utc}"""

    try:
        bot = Bot(token=TELEGRAM_BOT_TOKEN)
        await bot.send_message(
            chat_id=TELEGRAM_CHAT_ID,
            text=message,
            parse_mode="Markdown"
        )
        logger.info(f"Sent Telegram notification for {ticker}.")
        return True
    except Exception as e:
        logger.error(f"Failed to send Telegram message for {ticker}: {e}")
        return False
