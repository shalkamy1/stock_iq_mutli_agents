import logging
import asyncio
import google.generativeai as genai
from models.state import AgentState
from config import GEMINI_API_KEY
from tools.db_tools import save_recommendation

logger = logging.getLogger(__name__)

# Configure Gemini
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

def _generate_reasoning_sync(
    ticker: str, recommendation: str, technical_signal: float,
    sentiment_signal: float, risk_passes: bool, news_summary: str,
    tech_details: dict, fair_value_data: dict
) -> str:
    if not GEMINI_API_KEY:
        return f"{recommendation} recommendation based on technical, sentiment, and fair value analysis."

    consensus    = fair_value_data.get("consensus")
    upside_pct   = fair_value_data.get("upside_pct", 0.0)
    fv_summary   = fair_value_data.get("summary", "")
    estimates    = fair_value_data.get("estimates", {})

    fv_block = "N/A"
    if consensus:
        est_str = ", ".join(f"{k}: ${v}" for k, v in estimates.items())
        fv_block = f"Consensus=${consensus} (upside {upside_pct:+.1f}%) | Methods: {est_str}"

    prompt = f"""You are an expert stock analyst.
Based on the following data for {ticker}, write a brief 2-3 sentence reasoning in Arabic explaining why the recommendation is {recommendation}.

Technical Signal: {technical_signal} (scale -1 to 1)
Sentiment Signal: {sentiment_signal} (scale -1 to 1)
Risk Level acceptable: {risk_passes}
News Summary: {news_summary}
Fair Value Analysis: {fv_block}
Key Technical Indicators: {tech_details}

Return ONLY the Arabic text. No markdown, no introductions.
"""
    try:
        model = genai.GenerativeModel("gemini-3.5-flash")
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        logger.error(f"[{ticker}] Gemini reasoning generation failed: {e}")
        return "تعذر إنشاء التبرير."

async def supervisor_node(state: AgentState) -> dict:
    """
    Agent 5: Decision hub. Combines signals, determines recommendation, and generates reasoning.
    """
    ticker = state["ticker"]
    logger.info(f"[{ticker}] Running Supervisor...")
    
    technical_signal  = state.get("technical_signal", 0.0)
    sentiment_signal  = state.get("sentiment_signal", 0.0)
    fair_value_signal = state.get("fair_value_signal", 0.0)
    risk_assessment   = state.get("risk_assessment", {"passes": True})
    fair_value_data   = state.get("fair_value", {})

    risk_passes = risk_assessment.get("passes", True)
    risk_score  = 1.0 if risk_passes else -0.3

    # ── Weighted scoring (4 signals) ─────────────────────────────────────
    # Technical:   45%  — price action & momentum
    # Sentiment:   25%  — news & market mood
    # Risk:        15%  — volatility gate
    # Fair Value:  15%  — intrinsic value upside
    final_score = (
        technical_signal  * 0.45 +
        sentiment_signal  * 0.25 +
        risk_score        * 0.15 +
        fair_value_signal * 0.15
    )
    
    if final_score >= 0.35:
        recommendation = "BUY"
    elif final_score <= -0.35:
        recommendation = "SELL"
    else:
        recommendation = "HOLD"
        
    # Block BUY if risk is HIGH
    if not risk_passes and recommendation == "BUY":
        recommendation = "HOLD"
        final_score = 0.0 # Neutralize
        
    # Confidence score 0-100
    confidence = int(abs(final_score) * 100)
    
    # Reduce confidence if MEDIUM risk
    if risk_assessment.get("level") == "MEDIUM":
        confidence = int(confidence * 0.8)
        
    # Ensure confidence doesn't exceed 100
    confidence = min(100, max(0, confidence))
    
    # Generate reasoning
    news_summary = state.get("news_sentiment", {}).get("summary", "")
    tech_details = state.get("indicators", {})
    reasoning = await asyncio.to_thread(
        _generate_reasoning_sync, ticker, recommendation, technical_signal,
        sentiment_signal, risk_passes, news_summary, tech_details, fair_value_data
    )
    
    # Save recommendation to DB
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
            fair_value_consensus=fair_value_data.get("consensus")
        )
    except Exception as e:
        logger.error(f"[{ticker}] Failed to save recommendation to DB: {e}")
    
    return {
        "final_score": final_score,
        "recommendation": recommendation,
        "confidence": confidence,
        "reasoning": reasoning
    }
