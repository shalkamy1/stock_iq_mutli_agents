"""
stock.py — SQLAlchemy ORM models for stock-related tables.
"""
from sqlalchemy import Column, String, Float, Integer, DateTime, Boolean, ForeignKey, UniqueConstraint
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.database import Base

class PriceHistory(Base):
    __tablename__ = "price_history"

    id        = Column(Integer, primary_key=True, autoincrement=True)
    ticker    = Column(String(20), nullable=False, index=True)
    timestamp = Column(DateTime, server_default=func.now(), index=True)
    open      = Column(Float)
    high      = Column(Float)
    low       = Column(Float)
    close     = Column(Float)
    volume    = Column(Integer)

class WatchedStock(Base):
    __tablename__ = "watched_stocks"
    __table_args__ = (
        UniqueConstraint("user_id", "ticker", name="uq_user_ticker"),
    )

    id        = Column(Integer, primary_key=True, autoincrement=True)
    user_id   = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    ticker    = Column(String(20), nullable=False)
    is_active = Column(Boolean, default=True)
    added_at  = Column(DateTime, server_default=func.now())

    # Relationship
    user      = relationship("User", back_populates="watched_stocks")
