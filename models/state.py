from typing import TypedDict, Dict, Any, Optional

class AgentState(TypedDict):
    """
    Represents the state of the LangGraph agent workflow for a single stock ticker.
    """
    ticker: str                      # e.g. "AAPL"
    price_data: Dict[str, Any]       # OHLCV from yfinance and current quote info
    indicators: Dict[str, Any]       # RSI, MACD, BB values
    news_sentiment: Dict[str, Any]   # score + summary string
    risk_assessment: Dict[str, Any]  # volatility level, pass/fail
    fair_value: Dict[str, Any]       # Graham / P/E / PEG estimates + consensus
    technical_signal: float          # -1.0 to 1.0
    sentiment_signal: float          # -1.0 to 1.0
    fair_value_signal: float         # -1.0 to 1.0 (upside vs consensus)
    final_score: float               # weighted combination
    recommendation: str              # "BUY" | "SELL" | "HOLD"
    confidence: int                  # 0-100
    reasoning: str                   # human-readable explanation
    notification_sent: bool
