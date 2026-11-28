import sqlite3
import asyncio
import logging
from config import DB_NAME

logger = logging.getLogger(__name__)

def _init_db_sync():
    """Synchronous function to initialize the SQLite database schema."""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    # Store price snapshots
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS price_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ticker TEXT NOT NULL,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        open REAL, high REAL, low REAL, close REAL, volume INTEGER
    )
    ''')
    
    # Store all recommendations for history/analytics
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS recommendations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ticker TEXT NOT NULL,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        recommendation TEXT,
        confidence INTEGER,
        final_score REAL,
        technical_signal REAL,
        sentiment_signal REAL,
        reasoning TEXT
    )
    ''')
    
    # Migration: add fair_value_signal & fair_value_consensus if not existing
    try:
        cursor.execute("ALTER TABLE recommendations ADD COLUMN fair_value_signal REAL DEFAULT 0.0")
    except sqlite3.OperationalError:
        pass
    try:
        cursor.execute("ALTER TABLE recommendations ADD COLUMN fair_value_consensus REAL")
    except sqlite3.OperationalError:
        pass
    
    conn.commit()
    conn.close()
    logger.info(f"Database {DB_NAME} initialized.")

async def init_db():
    """Asynchronously initialize the database schema."""
    await asyncio.to_thread(_init_db_sync)

def _save_price_snapshot_sync(ticker: str, open_p: float, high: float, low: float, close: float, volume: int):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO price_history (ticker, open, high, low, close, volume)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (ticker, open_p, high, low, close, volume))
    conn.commit()
    conn.close()

async def save_price_snapshot(ticker: str, open_p: float, high: float, low: float, close: float, volume: int):
    """Asynchronously save a price snapshot."""
    await asyncio.to_thread(_save_price_snapshot_sync, ticker, open_p, high, low, close, volume)

def _save_recommendation_sync(
    ticker: str, recommendation: str, confidence: int, final_score: float,
    technical_signal: float, sentiment_signal: float, reasoning: str,
    fair_value_signal: float = 0.0, fair_value_consensus: float | None = None
):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO recommendations (
            ticker, recommendation, confidence, final_score, 
            technical_signal, sentiment_signal, reasoning,
            fair_value_signal, fair_value_consensus
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        ticker, recommendation, confidence, final_score, 
        technical_signal, sentiment_signal, reasoning,
        fair_value_signal, fair_value_consensus
    ))
    conn.commit()
    conn.close()

async def save_recommendation(
    ticker: str, recommendation: str, confidence: int, final_score: float,
    technical_signal: float, sentiment_signal: float, reasoning: str,
    fair_value_signal: float = 0.0, fair_value_consensus: float | None = None
):
    """Asynchronously save a recommendation."""
    await asyncio.to_thread(
        _save_recommendation_sync, ticker, recommendation, confidence, 
        final_score, technical_signal, sentiment_signal, reasoning,
        fair_value_signal, fair_value_consensus
    )
