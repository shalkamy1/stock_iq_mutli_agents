"""
schemas.py — Pydantic schemas for API request and response validation.
"""
from datetime import datetime
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any


# ── Authentication Schemas ──────────────────────────────────────────────────

class UserRegister(BaseModel):
    email: str = Field(..., description="User email address")
    password: str = Field(..., min_length=6, description="Password (min 6 characters)")
    full_name: Optional[str] = Field(None, description="Full name of user")


class UserLogin(BaseModel):
    email: str = Field(..., description="User email address")
    password: str = Field(..., description="Password")


class UserResponse(BaseModel):
    id: int
    email: str
    full_name: Optional[str] = None
    is_active: bool
    created_at: datetime

    class Config:
        from_attributes = True


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


class WatchedStockCreate(BaseModel):
    ticker: str = Field(..., description="The stock ticker symbol (e.g. AAPL, TSLA)")


class WatchedStockResponse(BaseModel):
    id: int
    ticker: str
    is_active: bool
    added_at: datetime

    class Config:
        from_attributes = True


class RecommendationResponse(BaseModel):
    id: int
    ticker: str
    timestamp: datetime
    recommendation: str
    confidence: int
    final_score: float
    technical_signal: float
    sentiment_signal: float
    valuation_signal: float
    anomaly_signal: float
    manipulation_signal: float
    risk_level: str
    reasoning: str

    class Config:
        from_attributes = True


class StatusResponse(BaseModel):
    scheduler_active: bool
    watched_stocks: List[str]
    check_interval_minutes: int


# ── Full Analysis Response (mirrors frontend StockAnalysis TypeScript type) ───

class CompanyOverviewSchema(BaseModel):
    ticker: str
    name: str
    exchange: str
    sector: str
    industry: str
    country: str
    currency: str
    description: str


class MarketValueSchema(BaseModel):
    model_config = {"populate_by_name": True}

    current_price:    float
    market_cap:       float
    enterprise_value: float
    week_52_high:     float = Field(serialization_alias="52_week_high")
    week_52_low:      float = Field(serialization_alias="52_week_low")
    average_volume:   float
    beta:             float


class FundamentalAnalysisSchema(BaseModel):
    pe_ratio: float
    forward_pe: float
    peg_ratio: float
    revenue_ttm: float
    revenue_growth_yoy: float
    gross_margin: float
    net_margin: float
    roe: float
    debt_to_equity: float
    current_ratio: float
    interpretation: str


class TechnicalAnalysisSchema(BaseModel):
    rsi_14: float
    macd: float
    macd_signal: float
    macd_histogram: float
    sma_20: float
    sma_50: float
    sma_200: float
    trend: str
    interpretation: str


class SentimentAnalysisSchema(BaseModel):
    overall_sentiment: str
    sentiment_score: float
    news_count_analyzed: int
    top_topics: List[str]
    interpretation: str


class ManipulationDetectionSchema(BaseModel):
    risk_score: float
    risk_level: str
    flags: List[str]
    volume_anomaly: bool
    price_spike_detected: bool
    unusual_options_activity: bool
    insider_pattern_score: float
    explanation: str


class AnalysisMetadataSchema(BaseModel):
    data_sources: List[str]
    analysis_timestamp: str
    timeframe: str
    keywords_extracted: List[str]
    confidence_score: float


class StockAnalysisResponse(BaseModel):
    """Full response mirroring the frontend StockAnalysis TypeScript type exactly."""
    company_overview:       CompanyOverviewSchema
    market_value:           MarketValueSchema
    fundamental_analysis:   FundamentalAnalysisSchema
    technical_analysis:     TechnicalAnalysisSchema
    sentiment_analysis:     SentimentAnalysisSchema
    manipulation_detection: ManipulationDetectionSchema
    metadata:               AnalysisMetadataSchema


class AnalyzeRequest(BaseModel):
    ticker: str
    text:   Optional[str] = None
