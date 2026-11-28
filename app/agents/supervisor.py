"""
supervisor.py — Agent 6: Weighted aggregator, generates Gemini reasoning, fires Telegram as background task.
"""
import logging
import asyncio
import google.generativeai as genai
from app.agents.state import AgentState
from app.config import settings
from app.database import save_recommendation
from app.services.notification_service import send_recommendation

logger = logging.getLogger(__name__)

if settings.gemini_api_key:
    genai.configure(api_key=settings.gemini_api_key)

def _generate_reasoning_sync(
    ticker: str, recommendation: str, technical_signal: float,
    sentiment_signal: float, risk_passes: bool, news_summary: str,
    tech_details: dict, fair_value_data: dict,
    anomaly_assessment: dict, manipulation_assessment: dict
) -> str:
    """Calls Gemini synchronously to generate an English explanation for the recommendation."""
    if not settings.gemini_api_key:
        return f"{recommendation} recommendation based on technical, sentiment, fair value, anomaly, and manipulation analysis."

    consensus = fair_value_data.get("consensus")
    upside_pct = fair_value_data.get("upside_pct", 0.0)
    estimates = fair_value_data.get("estimates", {})

    fv_block = "N/A"
    if consensus:
        est_str = ", ".join(f"{k}: ${v}" for k, v in estimates.items())
        fv_block = f"Consensus=${consensus} (upside {upside_pct:+.1f}%) | Methods: {est_str}"

    manip_risk = manipulation_assessment.get("risk_level", "N/A")
    anomaly_count = anomaly_assessment.get("anomaly_count", 0)

    prompt = f"""You are an expert stock analyst.
Based on the following data for {ticker}, write a brief 2-3 sentence reasoning in English explaining why the recommendation is {recommendation}.

Technical Signal: {technical_signal:.2f} (scale -1 to 1)
Sentiment Signal: {sentiment_signal:.2f} (scale -1 to 1)
Risk Level acceptable: {risk_passes}
News Summary: {news_summary}
Fair Value Analysis: {fv_block}
Manipulation Risk: {manip_risk}
Anomaly Days Detected: {anomaly_count}
Key Technical Indicators: {tech_details}

Return ONLY the English text. No markdown, no introductions.
"""
    try:
        model = genai.GenerativeModel("gemini-3.5-flash")
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        logger.error(f"[{ticker}] Gemini reasoning generation failed: {e}")
        return "Could not generate reasoning report."

async def supervisor_node(state: AgentState) -> dict:
    """Agent 6: Combines all signals into a weighted recommendation, then fires Telegram alert."""
    ticker = state["ticker"]
    logger.info(f"[{ticker}] Running Supervisor...")

    technical_signal    = state.get("technical_signal",    0.0)
    sentiment_signal    = state.get("sentiment_signal",    0.0)
    fair_value_signal   = state.get("fair_value_signal",   0.0)
    anomaly_signal      = state.get("anomaly_signal",      0.0)
    manipulation_signal = state.get("manipulation_signal", 0.0)
    risk_assessment     = state.get("risk_assessment",     {"passes": True})
    fair_value_data     = state.get("fair_value",          {})

    risk_passes = risk_assessment.get("passes", True)
    risk_score  = 1.0 if risk_passes else -0.3

    # ── Weighted scoring (5 signals) ─────────────────────────────────────
    # Technical:    40%  — price action & momentum
    # Sentiment:    25%  — news & market mood
    # Fair Value:   20%  — intrinsic value upside
    # Anomaly:      10%  — ML anomaly detection (negative = suspicious)
    # Manipulation:  5%  — rule-based manipulation risk
    final_score = (
        technical_signal    * settings.agents.technical_weight    +
        sentiment_signal    * settings.agents.sentiment_weight    +
        fair_value_signal   * settings.agents.valuation_weight    +
        anomaly_signal      * settings.agents.anomaly_weight      +
        manipulation_signal * settings.agents.manipulation_weight
    )

    buy_threshold  = settings.agents.buy_threshold
    sell_threshold = settings.agents.sell_threshold

    if final_score >= buy_threshold:
        recommendation = "BUY"
    elif final_score <= sell_threshold:
        recommendation = "SELL"
    else:
        recommendation = "HOLD"

    # Block BUY if risk gate fails
    if not risk_passes and recommendation == "BUY":
        recommendation = "HOLD"
        final_score = 0.0

    # Block BUY if manipulation risk is HIGH or CRITICAL
    manip_level = state.get("manipulation_assessment", {}).get("risk_level", "LOW")
    if manip_level in ("HIGH", "CRITICAL") and recommendation == "BUY":
        recommendation = "HOLD"
        logger.warning(f"[{ticker}] BUY blocked — manipulation risk is {manip_level}")

    confidence = int(abs(final_score) * 100)
    if risk_assessment.get("level") == "MEDIUM":
        confidence = int(confidence * 0.8)
    confidence = min(100, max(0, confidence))

    news_summary = state.get("news_sentiment", {}).get("summary", "")
    tech_details = state.get("indicators", {})
    anomaly_assessment      = state.get("anomaly_assessment", {})
    manipulation_assessment = state.get("manipulation_assessment", {})

    reasoning = await asyncio.to_thread(
        _generate_reasoning_sync, ticker, recommendation, technical_signal,
        sentiment_signal, risk_passes, news_summary, tech_details, fair_value_data,
        anomaly_assessment, manipulation_assessment
    )

    # Save recommendation to DB via ORM
    user_id = state.get("user_id")
    try:
        await save_recommendation(
            ticker=ticker,
            recommendation=recommendation,
            confidence=confidence,
            final_score=final_score,
            technical_signal=technical_signal,
            sentiment_signal=sentiment_signal,
            reasoning=reasoning,
            fair_value_signal=fair_value_signal,
            fair_value_consensus=fair_value_data.get("consensus"),
            valuation_signal=fair_value_signal,
            anomaly_signal=anomaly_signal,
            manipulation_signal=manipulation_signal,
            risk_level=risk_assessment.get("level", "LOW"),
            user_id=user_id
        )
    except Exception as e:
        logger.error(f"[{ticker}] Failed to save recommendation to DB: {e}")

    # Fire WebSocket notification as a background task (never blocks the graph)
    asyncio.create_task(send_recommendation({**state, "recommendation": recommendation, "confidence": confidence, "reasoning": reasoning}))

    return {
        "final_score": final_score,
        "recommendation": recommendation,
        "confidence": confidence,
        "reasoning": reasoning,
        "notification_sent": True
    }
