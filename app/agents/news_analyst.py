"""
news_analyst.py — Agent 3a: Fetches news headlines and uses Gemini Flash for sentiment.
"""
import logging
import json
import asyncio
import google.generativeai as genai
from app.agents.state import AgentState
from app.config import settings
import yfinance as yf

logger = logging.getLogger(__name__)

if settings.gemini_api_key:
    genai.configure(api_key=settings.gemini_api_key)
else:
    logger.warning("GEMINI_API_KEY not set. News Analyst will return neutral sentiment.")

yf_lock = asyncio.Lock()

def _fetch_news_sync(ticker: str) -> list[str]:
    try:
        stock = yf.Ticker(ticker)
        news = stock.news
        if not news:
            return []
        return [item.get("title", "") for item in news[:5] if "title" in item]
    except Exception as e:
        logger.error(f"Error fetching news for {ticker}: {e}")
        return []

async def fetch_stock_news(ticker: str) -> list[str]:
    """Asynchronously fetch the latest news headlines for a ticker."""
    async with yf_lock:
        return await asyncio.to_thread(_fetch_news_sync, ticker)

def _get_sentiment_sync(ticker: str, headlines: list[str]) -> dict:
    if not settings.gemini_api_key:
        return {"score": 0.0, "summary": "Gemini API key missing"}
    if not headlines:
        return {"score": 0.0, "summary": "No recent news found."}

    prompt = f"""You are a financial news sentiment analyzer.
Given these headlines about {ticker}, return a JSON object with:
- "score": float from -1.0 (very negative) to 1.0 (very positive)
- "summary": one sentence explaining the sentiment in English

Return ONLY valid JSON. No markdown, no explanation.

Headlines:
{chr(10).join(f"- {h}" for h in headlines)}
"""
    try:
        model = genai.GenerativeModel("gemini-3.5-flash")
        response = model.generate_content(prompt)
        text = response.text.strip()
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        data = json.loads(text.strip())
        return data
    except Exception as e:
        logger.error(f"[{ticker}] Gemini sentiment analysis failed: {e}")
        return {"score": 0.0, "summary": "Failed to analyze sentiment."}

async def news_analyst_node(state: AgentState) -> dict:
    """Agent 3a: Fetches recent news and uses Gemini Flash to determine sentiment."""
    ticker = state["ticker"]
    logger.info(f"[{ticker}] Running News Analyst...")

    headlines = await fetch_stock_news(ticker)
    sentiment_data = await asyncio.to_thread(_get_sentiment_sync, ticker, headlines)

    return {
        "news_sentiment": {
            "score": sentiment_data.get("score", 0.0),
            "summary": sentiment_data.get("summary", "")
        },
        "sentiment_signal": float(sentiment_data.get("score", 0.0))
    }
