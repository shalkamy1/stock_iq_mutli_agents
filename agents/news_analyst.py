import logging
import json
import asyncio
import google.generativeai as genai
from models.state import AgentState
from tools.yfinance_tools import fetch_stock_news
from config import GEMINI_API_KEY

logger = logging.getLogger(__name__)

# Configure Gemini
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
else:
    logger.warning("GEMINI_API_KEY not found. News Analyst will return neutral sentiment.")

def _get_sentiment_sync(ticker: str, headlines: list[str]) -> dict:
    if not GEMINI_API_KEY:
        return {"score": 0.0, "summary": "Gemini API key missing"}
    if not headlines:
        return {"score": 0.0, "summary": "لا توجد أخبار حديثة."}
        
    prompt = f"""You are a financial news sentiment analyzer.
Given these headlines about {ticker}, return a JSON object with:
- "score": float from -1.0 (very negative) to 1.0 (very positive)
- "summary": one sentence explaining the sentiment in Arabic

Return ONLY valid JSON. No markdown, no explanation.

Headlines:
{chr(10).join(f"- {h}" for h in headlines)}
"""

    try:
        model = genai.GenerativeModel("gemini-2.5-flash") # Using gemini-2.5-flash as requested by user prompt 'flash'
        response = model.generate_content(prompt)
        text = response.text.strip()
        
        # Remove markdown if the model hallucinated it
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
        return {"score": 0.0, "summary": "فشل في تحليل المشاعر."}

async def news_analyst_node(state: AgentState) -> dict:
    """
    Agent 3: Fetches recent news and uses Gemini Flash to determine sentiment.
    """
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
