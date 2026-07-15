import logging
from models.state import AgentState
from tools.yfinance_tools import fetch_stock_data
from tools.db_tools import save_price_snapshot

logger = logging.getLogger(__name__)

async def data_collector_node(state: AgentState) -> dict:
    """
    Agent 1: Fetches stock data from yfinance and saves a snapshot to the database.
    """
    ticker = state["ticker"]
    logger.info(f"[{ticker}] Running Data Collector...")
    
    data = await fetch_stock_data(ticker)
    
    if data is None:
        logger.error(f"[{ticker}] Data Collector failed to fetch data.")
        return {"price_data": {}}
    
    df = data["history"]
    quote = data["quote"]
    
    # Save snapshot to DB asynchronously
    try:
        last_row = df.iloc[-1]
        await save_price_snapshot(
            ticker=ticker,
            open_p=float(last_row["Open"]),
            high=float(last_row["High"]),
            low=float(last_row["Low"]),
            close=float(last_row["Close"]),
            volume=int(last_row["Volume"])
        )
    except Exception as e:
        logger.error(f"[{ticker}] Error saving price snapshot: {e}")

    return {
        "price_data": {
            "history": df,
            "quote": quote
        }
    }
