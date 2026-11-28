"""
scheduler.py — APScheduler background runner for periodic stock analysis.
"""
import logging
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from app.config import settings

logger = logging.getLogger(__name__)
scheduler = AsyncIOScheduler()

async def _run_analysis_for_ticker(ticker: str):
    """Runs the full LangGraph pipeline for a single ticker."""
    from app.agents.graph import build_graph
    try:
        logger.info(f"[Scheduler] Starting analysis for {ticker}")
        app_graph = build_graph()
        initial_state = {
            "ticker": ticker,
            "price_data": {},
            "indicators": {},
            "news_sentiment": {},
            "risk_assessment": {},
            "fair_value": {},
            "anomaly_assessment": {},
            "manipulation_assessment": {},
            "technical_signal": 0.0,
            "sentiment_signal": 0.0,
            "fair_value_signal": 0.0,
            "anomaly_signal": 0.0,
            "manipulation_signal": 0.0,
            "final_score": 0.0,
            "recommendation": "HOLD",
            "confidence": 0,
            "reasoning": "",
            "notification_sent": False
        }
        await app_graph.ainvoke(initial_state)
        logger.info(f"[Scheduler] Completed analysis for {ticker}")
    except Exception as e:
        logger.error(f"[Scheduler] Analysis failed for {ticker}: {e}")

async def _scheduled_job():
    """Runs analysis sequentially across all active watched stocks."""
    from app.database import AsyncSessionLocal
    from app.models.stock import WatchedStock
    from sqlalchemy import select

    # Try to get stocks from DB; fall back to config
    try:
        async with AsyncSessionLocal() as session:
            stmt = select(WatchedStock.ticker).where(WatchedStock.is_active == True)
            result = await session.execute(stmt)
            tickers = [row[0] for row in result.fetchall()]
    except Exception:
        tickers = []

    if not tickers:
        tickers = settings.agents.watched_stocks

    logger.info(f"[Scheduler] Running job for {len(tickers)} stock(s): {tickers}")
    for ticker in tickers:
        await _run_analysis_for_ticker(ticker)

async def start_scheduler():
    """Starts the APScheduler with the configured interval."""
    interval = settings.agents.check_interval_minutes
    scheduler.add_job(
        _scheduled_job,
        trigger="interval",
        minutes=interval,
        id="stock_analysis_job",
        replace_existing=True
    )
    scheduler.start()
    logger.info(f"[Scheduler] Started — running every {interval} minute(s).")

async def stop_scheduler():
    """Gracefully shuts down the APScheduler."""
    if scheduler.running:
        scheduler.shutdown(wait=False)
        logger.info("[Scheduler] Stopped.")
