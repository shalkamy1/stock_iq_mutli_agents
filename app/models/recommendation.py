"""
recommendation.py — SQLAlchemy ORM model for stock recommendations.
"""
from sqlalchemy import Column, String, Float, Integer, DateTime, Text, ForeignKey
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.database import Base

class Recommendation(Base):
    __tablename__ = "recommendations"

    id                 = Column(Integer, primary_key=True, autoincrement=True)
    user_id            = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True)
    ticker             = Column(String(20), nullable=False, index=True)
    timestamp          = Column(DateTime, server_default=func.now(), index=True)
    recommendation     = Column(String(10))   # BUY | SELL | HOLD
    confidence         = Column(Integer)       # 0-100
    final_score        = Column(Float)
    technical_signal   = Column(Float)
    sentiment_signal   = Column(Float)
    valuation_signal   = Column(Float)
    anomaly_signal     = Column(Float)
    manipulation_signal= Column(Float)
    risk_level         = Column(String(10))   # LOW | MEDIUM | HIGH
    reasoning          = Column(Text)

    # Relationship
    user               = relationship("User", back_populates="recommendations")
