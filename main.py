import asyncio
import logging
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from config import WATCHED_STOCKS, CHECK_INTERVAL_MINUTES
from tools.db_tools import init_db
from graph import build_graph

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

async def process_ticker(ticker: str, app):
    """
    Processes a single ticker through the LangGraph workflow.
    """
    logger.info(f"--- Starting analysis for {ticker} ---")
    
    initial_state = {
        "ticker": ticker,
        "price_data": {},
        "indicators": {},
        "news_sentiment": {},
        "risk_assessment": {},
        "fair_value": {},
        "technical_signal": 0.0,
        "sentiment_signal": 0.0,
        "fair_value_signal": 0.0,
        "final_score": 0.0,
        "recommendation": "HOLD",
        "confidence": 0,
        "reasoning": "",
        "notification_sent": False
    }
    
    try:
        final_state = await app.ainvoke(initial_state)
        
        # Log result
        rec = final_state.get("recommendation")
        conf = final_state.get("confidence")
        logger.info(f"--- Finished {ticker} | Rec: {rec} | Confidence: {conf}% ---")
    except Exception as e:
        logger.error(f"Error processing {ticker}: {e}")

async def run_cycle():
    """
    Runs the complete cycle for all watched stocks concurrently.
    """
    logger.info(f"Starting cycle for {len(WATCHED_STOCKS)} stocks: {', '.join(WATCHED_STOCKS)}")
    app = build_graph()
    
    # Run all tickers concurrently
    tasks = [process_ticker(ticker, app) for ticker in WATCHED_STOCKS]
    await asyncio.gather(*tasks)
    
    logger.info("Cycle completed. Waiting for next interval...")

async def main():
    """
    Main entry point. Initializes DB, runs one cycle immediately, and starts scheduler.
    """
    logger.info("Initializing Stock Monitoring Agent...")
    
    # Initialize Database
    await init_db()
    
    # Run first cycle immediately
    await run_cycle()
    
    # Setup and start scheduler
    scheduler = AsyncIOScheduler()
    scheduler.add_job(run_cycle, 'interval', minutes=CHECK_INTERVAL_MINUTES)
    scheduler.start()
    
    logger.info(f"Scheduler started. Checking every {CHECK_INTERVAL_MINUTES} minutes.")
    
    # Keep the script running
    try:
        while True:
            await asyncio.sleep(3600)
    except (KeyboardInterrupt, SystemExit):
        logger.info("Shutting down gracefully...")

if __name__ == "__main__":
    # Required for Windows if there are issues with asyncio event loop
    import sys
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        
    asyncio.run(main())
