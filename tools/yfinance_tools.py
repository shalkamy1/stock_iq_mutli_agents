import yfinance as yf
import asyncio
import logging
from config import LOOKBACK_DAYS

logger = logging.getLogger(__name__)

# Lock to prevent concurrent yfinance cache SQLite database lock errors
yf_lock = asyncio.Lock()

def _fetch_fundamentals_sync(ticker: str) -> dict:
    """Fetch fundamental data required for fair value calculation."""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        return {
            "eps":              info.get("trailingEps", None),
            "forward_eps":     info.get("forwardEps", None),
            "book_value":      info.get("bookValue", None),
            "pe_ratio":        info.get("trailingPE", None),
            "forward_pe":      info.get("forwardPE", None),
            "peg_ratio":       info.get("pegRatio", None),
            "earnings_growth": info.get("earningsGrowth", None),
            "revenue_growth":  info.get("revenueGrowth", None),
            "current_price":   info.get("currentPrice", None),
            "sector":          info.get("sector", "Unknown"),
            "industry":        info.get("industry", "Unknown"),
            "name":            info.get("shortName", ticker),
        }
    except Exception as e:
        logger.error(f"Error fetching fundamentals for {ticker}: {e}")
        return {}

async def fetch_fundamentals(ticker: str) -> dict:
    """Asynchronously fetch fundamental valuation data for a ticker."""
    async with yf_lock:
        return await asyncio.to_thread(_fetch_fundamentals_sync, ticker)

def _fetch_data_sync(ticker: str):
    """Synchronous function to fetch data using yfinance."""
    try:
        stock = yf.Ticker(ticker)
        # Fetch historical data
        hist = stock.history(period=f"{LOOKBACK_DAYS}d")
        
        if hist.empty:
            raise ValueError(f"No historical data found for {ticker}")
            
        # Get latest quote data
        info = stock.info
        current_price = info.get("currentPrice", hist["Close"].iloc[-1])
        volume = info.get("volume", hist["Volume"].iloc[-1])
        market_cap = info.get("marketCap", 0)
        
        return {
            "history": hist,
            "quote": {
                "current_price": current_price,
                "volume": volume,
                "market_cap": market_cap
            }
        }
    except Exception as e:
        logger.error(f"Error fetching data for {ticker}: {e}")
        return None

async def fetch_stock_data(ticker: str):
    """
    Asynchronously fetch OHLCV and real-time quote data for a ticker.
    Returns a dict with 'history' (DataFrame) and 'quote' (dict), or None if failed.
    """
    async with yf_lock:
        return await asyncio.to_thread(_fetch_data_sync, ticker)

def _fetch_news_sync(ticker: str):
    """Synchronous function to fetch recent news using yfinance."""
    try:
        stock = yf.Ticker(ticker)
        news = stock.news
        if not news:
            return []
        
        # Extract last 5 headlines
        headlines = [item.get("title", "") for item in news[:5] if "title" in item]
        return headlines
    except Exception as e:
        logger.error(f"Error fetching news for {ticker}: {e}")
        return []

async def fetch_stock_news(ticker: str):
    """Asynchronously fetch the latest news headlines for a ticker."""
    async with yf_lock:
        return await asyncio.to_thread(_fetch_news_sync, ticker)
