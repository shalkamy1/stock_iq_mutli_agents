"""
test_supervisor.py — Unit tests for the supervisor_node decision logic.
"""
import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from app.agents.state import AgentState

def make_state(**overrides) -> AgentState:
    base: AgentState = {
        "ticker": "AAPL",
        "price_data": {"quote": {"current_price": 189.0}},
        "indicators": {"RSI": 28.0, "MACD_signal": "Bullish"},
        "news_sentiment": {"score": 0.6, "summary": "Positive outlook"},
        "risk_assessment": {"level": "LOW", "passes": True, "volatility_pct": 1.5, "atr": 2.1},
        "fair_value": {"estimates": {}, "consensus": 200.0, "upside_pct": 5.8, "summary": "Fairly valued"},
        "anomaly_assessment": {"anomaly_count": 0, "contamination_rate": 0.0, "recent_anomalies": []},
        "manipulation_assessment": {"score": 0.0, "risk_level": "LOW", "triggered_rules": [], "explanation": ""},
        "technical_signal":    0.7,
        "sentiment_signal":    0.6,
        "fair_value_signal":   0.4,
        "anomaly_signal":      0.0,
        "manipulation_signal": 0.0,
        "final_score":         0.0,
        "recommendation":      "",
        "confidence":          0,
        "reasoning":           "",
        "notification_sent":   False,
    }
    base.update(overrides)
    return base

@pytest.mark.asyncio
async def test_strong_buy_signals_produce_buy():
    state = make_state(technical_signal=0.8, sentiment_signal=0.7, fair_value_signal=0.5)
    with patch("app.agents.supervisor.asyncio.to_thread", new_callable=AsyncMock) as mock_thread, \
         patch("app.agents.supervisor.save_recommendation", new_callable=AsyncMock), \
         patch("app.agents.supervisor.asyncio.create_task"):
        mock_thread.return_value = "تحليل إيجابي."
        result = await _get_supervisor_node()(state)
    assert result["recommendation"] == "BUY"

@pytest.mark.asyncio
async def test_strong_sell_signals_produce_sell():
    state = make_state(technical_signal=-0.8, sentiment_signal=-0.6, fair_value_signal=-0.5)
    with patch("app.agents.supervisor.asyncio.to_thread", new_callable=AsyncMock) as mock_thread, \
         patch("app.agents.supervisor.save_recommendation", new_callable=AsyncMock), \
         patch("app.agents.supervisor.asyncio.create_task"):
        mock_thread.return_value = "تحليل سلبي."
        result = await _get_supervisor_node()(state)
    assert result["recommendation"] == "SELL"

@pytest.mark.asyncio
async def test_mixed_signals_produce_hold():
    state = make_state(technical_signal=0.1, sentiment_signal=-0.1, fair_value_signal=0.0)
    with patch("app.agents.supervisor.asyncio.to_thread", new_callable=AsyncMock) as mock_thread, \
         patch("app.agents.supervisor.save_recommendation", new_callable=AsyncMock), \
         patch("app.agents.supervisor.asyncio.create_task"):
        mock_thread.return_value = "إشارات متعادلة."
        result = await _get_supervisor_node()(state)
    assert result["recommendation"] == "HOLD"

@pytest.mark.asyncio
async def test_high_manipulation_blocks_buy():
    state = make_state(
        technical_signal=0.9, sentiment_signal=0.8,
        manipulation_assessment={"score": 75.0, "risk_level": "HIGH", "triggered_rules": [], "explanation": ""}
    )
    with patch("app.agents.supervisor.asyncio.to_thread", new_callable=AsyncMock) as mock_thread, \
         patch("app.agents.supervisor.save_recommendation", new_callable=AsyncMock), \
         patch("app.agents.supervisor.asyncio.create_task"):
        mock_thread.return_value = "مخاطر تلاعب عالية."
        result = await _get_supervisor_node()(state)
    assert result["recommendation"] == "HOLD"

def _get_supervisor_node():
    from app.agents.supervisor import supervisor_node
    return supervisor_node
