"""
state.py — AgentState TypedDict shared across all LangGraph nodes.
"""
from typing import TypedDict, Dict, Any, Optional

class AgentState(TypedDict):
    """
    Represents the shared state of the LangGraph multi-agent workflow for a single stock ticker.
    """
    ticker: str                       # e.g. "AAPL"
    user_id: Optional[int]            # ID of requesting user (for data isolation)
    price_data: Dict[str, Any]        # OHLCV history DataFrame + current quote
    indicators: Dict[str, Any]        # RSI, MACD, BB values
    news_sentiment: Dict[str, Any]    # score + summary string
    risk_assessment: Dict[str, Any]   # volatility level, pass/fail
    fair_value: Dict[str, Any]        # Graham / P/E / PEG estimates + consensus
    # New fields for anomaly and manipulation analysis
    anomaly_assessment: Dict[str, Any]       # isolation forest output
    manipulation_assessment: Dict[str, Any]  # rule-based manipulation scoring
    # Numeric signals (all -1.0 to 1.0)
    technical_signal:    float
    sentiment_signal:    float
    fair_value_signal:   float
    anomaly_signal:      float        # NEW: positive = normal, negative = anomalous
    manipulation_signal: float        # NEW: 0.0 = clean, -1.0 = critical risk
    final_score: float
    recommendation: str               # "BUY" | "SELL" | "HOLD"
    confidence: int                   # 0-100
    reasoning: str
    notification_sent: bool
