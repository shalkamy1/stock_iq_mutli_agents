"""
main.py — FastAPI application entrypoint with lifespan orchestration.
"""
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.database import init_db
from app.scheduler import start_scheduler, stop_scheduler
from app.api.routes import router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle manager."""
    # 1. Initialize DB with WAL mode and create tables
    logger.info("Initializing database...")
    await init_db()

    # 2. Warm up the anomaly model on historical data
    from app.services.anomaly_service import anomaly_service
    try:
        from app.agents.data_collector import fetch_training_df
        logger.info(f"Fitting anomaly model on {settings.agents.watched_stocks}...")
        df = await fetch_training_df(tickers=settings.agents.watched_stocks, days=settings.agents.lookback_days)
        if not df.empty:
            anomaly_service.fit(df)
            logger.info("Anomaly model fitted successfully.")
        else:
            logger.warning("Anomaly model cold start skipped — no training data.")
    except Exception as e:
        logger.warning(f"Anomaly model cold start failed: {e}")

    # 3. Start background scheduler
    await start_scheduler()

    logger.info("StockIQ Backend is ready.")
    yield

    # Shutdown
    await stop_scheduler()
    logger.info("StockIQ Backend shut down.")


app = FastAPI(
    title="StockIQ Intelligence API",
    description="Unified FastAPI backend for the StockIQ multi-agent stock analysis platform.",
    version="2.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

@app.get("/", tags=["Health"])
async def root():
    """Health check endpoint."""
    return {"status": "ok", "service": "StockIQ Intelligence API", "version": "2.0.0"}

