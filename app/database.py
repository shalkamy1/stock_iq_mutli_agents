"""
database.py — Database session management and ORM integration.
"""
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker, DeclarativeBase
from sqlalchemy import text
from app.config import settings

engine = create_async_engine(
    f"sqlite+aiosqlite:///{settings.db.sqlite_path}",
    connect_args={"check_same_thread": False},
    echo=False,
)

AsyncSessionLocal = sessionmaker(
    engine, class_=AsyncSession, expire_on_commit=False
)

class Base(DeclarativeBase):
    pass

async def init_db():
    """Call this once at startup inside lifespan."""
    # Ensure all ORM models are registered on Base.metadata
    from app.models.user import User  # noqa: F401
    from app.models.stock import PriceHistory, WatchedStock  # noqa: F401
    from app.models.recommendation import Recommendation  # noqa: F401

    async with engine.begin() as conn:
        await conn.execute(text("PRAGMA journal_mode=WAL"))
        await conn.execute(text("PRAGMA synchronous=NORMAL"))
        await conn.execute(text("PRAGMA cache_size=-64000"))
        await conn.execute(text("PRAGMA temp_store=MEMORY"))
        await conn.run_sync(Base.metadata.create_all)

        # Auto-migration check for user_id column in recommendations table
        res_rec = await conn.execute(text("PRAGMA table_info(recommendations)"))
        rec_cols = [row[1] for row in res_rec.fetchall()]
        if "user_id" not in rec_cols:
            await conn.execute(text("ALTER TABLE recommendations ADD COLUMN user_id INTEGER REFERENCES users(id) ON DELETE CASCADE"))

        # Auto-migration check for user_id column in watched_stocks table
        res_ws = await conn.execute(text("PRAGMA table_info(watched_stocks)"))
        ws_cols = [row[1] for row in res_ws.fetchall()]
        if "user_id" not in ws_cols:
            await conn.execute(text("ALTER TABLE watched_stocks ADD COLUMN user_id INTEGER REFERENCES users(id) ON DELETE CASCADE"))

async def get_db():
    async with AsyncSessionLocal() as session:
        yield session

async def save_price_snapshot(ticker: str, open_p: float, high: float, low: float, close: float, volume: int):
    """Saves a price snapshot to the database using SQLAlchemy ORM."""
    from app.models.stock import PriceHistory
    async with AsyncSessionLocal() as session:
        async with session.begin():
            history_entry = PriceHistory(
                ticker=ticker,
                open=open_p,
                high=high,
                low=low,
                close=close,
                volume=volume
            )
            session.add(history_entry)

async def save_recommendation(
    ticker: str,
    recommendation: str,
    confidence: int,
    final_score: float,
    technical_signal: float,
    sentiment_signal: float,
    reasoning: str,
    fair_value_signal: float = 0.0,
    fair_value_consensus: float | None = None,
    valuation_signal: float = 0.0,
    anomaly_signal: float = 0.0,
    manipulation_signal: float = 0.0,
    risk_level: str = "LOW",
    user_id: int | None = None
):
    """Saves a recommendation to the database using SQLAlchemy ORM with user isolation."""
    from app.models.recommendation import Recommendation
    async with AsyncSessionLocal() as session:
        async with session.begin():
            rec_entry = Recommendation(
                user_id=user_id,
                ticker=ticker,
                recommendation=recommendation,
                confidence=confidence,
                final_score=final_score,
                technical_signal=technical_signal,
                sentiment_signal=sentiment_signal,
                valuation_signal=valuation_signal or fair_value_signal,
                anomaly_signal=anomaly_signal,
                manipulation_signal=manipulation_signal,
                risk_level=risk_level,
                reasoning=reasoning
            )
            session.add(rec_entry)
