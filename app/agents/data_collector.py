"""
data_collector.py — Agent 1: Fetches OHLCV data and saves a price snapshot.
"""
import logging
from app.agents.state import AgentState
from app.database import save_price_snapshot
import yfinance as yf
import asyncio
import aiohttp
import urllib.parse
import re
from app.config import settings
from app.services.cache_service import cache_service

logger = logging.getLogger(__name__)

yf_lock = asyncio.Lock()

def _fetch_data_sync(ticker: str):
    """Synchronous yfinance data fetch."""
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period=f"{settings.agents.lookback_days}d")
        if hist.empty:
            raise ValueError(f"No historical data found for {ticker}")
        info = stock.info
        current_price = info.get("currentPrice", hist["Close"].iloc[-1])
        volume = info.get("volume", hist["Volume"].iloc[-1])
        market_cap = info.get("marketCap", 0)
        return {
            "history": hist,
            "quote": {
                "current_price": current_price,
                "volume": volume,
                "market_cap": market_cap,
                "info": info,
            }
        }
    except Exception as e:
        logger.error(f"Error fetching data for {ticker}: {e}")
        return None

async def fetch_stock_data(ticker: str):
    """Asynchronously fetch OHLCV and real-time quote data for a ticker with TTL caching."""
    cache_key = f"stock_data:{ticker.upper().strip()}"
    cached_data = await cache_service.get(cache_key)
    if cached_data is not None:
        return cached_data

    async with yf_lock:
        data = await asyncio.to_thread(_fetch_data_sync, ticker)
        if data is not None:
            await cache_service.set(cache_key, data, ttl_seconds=settings.agents.cache_ttl_seconds)
        return data

async def fetch_training_df(tickers: list[str], days: int = 60):
    """Fetches and concatenates historical data for anomaly model training."""
    import pandas as pd
    frames = []
    for ticker in tickers:
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period=f"{days}d")
            if not hist.empty:
                frames.append(hist[["Close", "Volume"]].rename(
                    columns={"Close": "close", "Volume": "volume"}
                ))
        except Exception as e:
            logger.warning(f"Could not fetch training data for {ticker}: {e}")
    if frames:
        return pd.concat(frames, ignore_index=True)
    return pd.DataFrame(columns=["close", "volume"])

async def resolve_ticker(query: str) -> str:
    """
    Resolves Arabic names or general stock search queries to Yahoo Finance ticker symbols.
    If it's already a clean ticker, returns it. Otherwise, translates if Arabic
    and queries Yahoo Finance autocomplete.
    """
    query = query.strip()
    if not query:
        return ""

    # Check if there are Arabic characters
    has_arabic = any('\u0600' <= char <= '\u06FF' for char in query)
    
    # If it is already a clean ticker, doesn't have Arabic, and contains no spaces
    if not has_arabic and re.match(r"^[A-Za-z0-9\.\-]+$", query):
        return query.upper()

    search_term = query
    if has_arabic:
        # Translate to English using free Google Translate web API
        try:
            encoded_q = urllib.parse.quote(query)
            url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl=ar&tl=en&dt=t&q={encoded_q}"
            headers = {"User-Agent": "Mozilla/5.0"}
            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=headers) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        translated = data[0][0][0]
                        logger.info(f"Translated Arabic query '{query}' to '{translated}'")
                        search_term = translated
        except Exception as e:
            logger.warning(f"Failed to translate Arabic query '{query}': {e}")

    # Search Yahoo Finance autocomplete
    try:
        encoded_search = urllib.parse.quote(search_term)
        url = f"https://query2.finance.yahoo.com/v1/finance/search?q={encoded_search}&newsCount=0"
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        async with aiohttp.ClientSession() as session:
            async with session.get(url, headers=headers) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    quotes = data.get("quotes", [])
                    for q in quotes:
                        if q.get("quoteType") in ("EQUITY", "ETF"):
                            symbol = q.get("symbol")
                            logger.info(f"Resolved search '{query}' to ticker '{symbol}'")
                            return symbol
    except Exception as e:
        logger.error(f"Failed to search Yahoo Finance for '{search_term}': {e}")

    # Local fallback map for common Egyptian/Saudi stocks in case search fails
    local_map = {
        "المصرية للاتصالات": "ETEL.CA",
        "البنك التجاري الدولي": "COMI.CA",
        "فوري": "FWRY.CA",
        "طلعت مصطفى": "TMGH.CA",
        "أرامكو": "2222.SR",
        "الراجحي": "1120.SR",
        "سابك": "2010.SR"
    }
    for k, v in local_map.items():
        if k in query:
            return v

    return query.upper()

async def data_collector_node(state: AgentState) -> dict:
    """Agent 1: Resolves input queries to tickers, fetches stock data, and saves snapshot."""
    original_ticker = state["ticker"]
    
    # Resolve input query (e.g. name) to actual symbol
    resolved_ticker = await resolve_ticker(original_ticker)
    logger.info(f"[{original_ticker}] Running Data Collector, resolved to ticker: {resolved_ticker}")

    data = await fetch_stock_data(resolved_ticker)

    if data is None:
        logger.error(f"[{resolved_ticker}] Data Collector failed to fetch data.")
        return {"ticker": resolved_ticker, "price_data": {}}

    df = data["history"]
    quote = data["quote"]

    try:
        last_row = df.iloc[-1]
        await save_price_snapshot(
            ticker=resolved_ticker,
            open_p=float(last_row["Open"]),
            high=float(last_row["High"]),
            low=float(last_row["Low"]),
            close=float(last_row["Close"]),
            volume=int(last_row["Volume"])
        )
    except Exception as e:
        logger.error(f"[{resolved_ticker}] Error saving price snapshot: {e}")

    return {"ticker": resolved_ticker, "price_data": {"history": df, "quote": quote}}
