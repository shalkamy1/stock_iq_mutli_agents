"""
full_analysis.py — Assembles a StockAnalysisResponse from yfinance fundamentals
and the agent state produced by the LangGraph pipeline.
"""
import logging
import asyncio
import pandas as pd
from app.services.ta_helper import (
    HAS_PANDAS_TA, compute_rsi, compute_macd, compute_sma
)
if HAS_PANDAS_TA:
    import pandas_ta as ta
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import yfinance as yf

from app.api.schemas import (
    StockAnalysisResponse,
    CompanyOverviewSchema,
    MarketValueSchema,
    FundamentalAnalysisSchema,
    TechnicalAnalysisSchema,
    SentimentAnalysisSchema,
    ManipulationDetectionSchema,
    AnalysisMetadataSchema,
)

from app.config import settings
from app.services.cache_service import cache_service

logger = logging.getLogger(__name__)

_yf_lock = asyncio.Lock()


def _safe_float(value, default: float = 0.0) -> float:
    """Coerces a value to float, returns default on failure."""
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value, default: int = 0) -> int:
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _fetch_full_info_sync(ticker: str) -> dict:
    """Synchronous yfinance full info fetch."""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info or {}
        hist = stock.history(period="60d")
        return {"info": info, "history": hist}
    except Exception as exc:
        logger.error(f"[{ticker}] yfinance full info fetch failed: {exc}")
        return {"info": {}, "history": pd.DataFrame()}


async def fetch_full_info(ticker: str) -> dict:
    """Fetches yfinance full info with TTL caching."""
    cache_key = f"full_info:{ticker.upper().strip()}"
    cached_info = await cache_service.get(cache_key)
    if cached_info is not None:
        return cached_info

    async with _yf_lock:
        res = await asyncio.to_thread(_fetch_full_info_sync, ticker)
        if res.get("info"):
            await cache_service.set(cache_key, res, ttl_seconds=settings.agents.cache_ttl_seconds)
        return res


def _compute_ta_extended(df: pd.DataFrame) -> dict:
    """Computes RSI, MACD, SMAs and derives trend."""
    result = {
        "rsi_14": 50.0, "macd": 0.0, "macd_signal": 0.0, "macd_histogram": 0.0,
        "sma_20": 0.0, "sma_50": 0.0, "sma_200": 0.0, "trend": "neutral",
    }
    if df is None or df.empty or len(df) < 26:
        return result

    df = df.copy()
    if HAS_PANDAS_TA:
        try:
            df.ta.rsi(length=14, append=True)
            rsi_cols = [c for c in df.columns if c.startswith("RSI_")]
            if rsi_cols:
                result["rsi_14"] = _safe_float(df[rsi_cols[0]].iloc[-1], 50.0)
        except Exception:
            pass

        try:
            df.ta.macd(fast=12, slow=26, signal=9, append=True)
            macd_cols   = [c for c in df.columns if c.startswith("MACD_12_26_9") and not c.startswith("MACDs") and not c.startswith("MACDh")]
            macds_cols  = [c for c in df.columns if c.startswith("MACDs_")]
            macdh_cols  = [c for c in df.columns if c.startswith("MACDh_")]
            if macd_cols:
                result["macd"]          = _safe_float(df[macd_cols[0]].iloc[-1])
            if macds_cols:
                result["macd_signal"]   = _safe_float(df[macds_cols[0]].iloc[-1])
            if macdh_cols:
                result["macd_histogram"] = _safe_float(df[macdh_cols[0]].iloc[-1])
        except Exception:
            pass

        try:
            df.ta.sma(length=20, append=True)
            df.ta.sma(length=50, append=True)
            df.ta.sma(length=200, append=True)
            sma20_cols  = [c for c in df.columns if c == "SMA_20"]
            sma50_cols  = [c for c in df.columns if c == "SMA_50"]
            sma200_cols = [c for c in df.columns if c == "SMA_200"]
            price = _safe_float(df["Close"].iloc[-1])

            sma20  = _safe_float(df[sma20_cols[0]].iloc[-1])  if sma20_cols  else 0.0
            sma50  = _safe_float(df[sma50_cols[0]].iloc[-1])  if sma50_cols  else 0.0
            sma200 = _safe_float(df[sma200_cols[0]].iloc[-1]) if sma200_cols else 0.0

            result["sma_20"]  = sma20
            result["sma_50"]  = sma50
            result["sma_200"] = sma200
        except Exception:
            pass

    # Pure pandas fallback for missing/failed values
    close = df["Close"]
    if result["rsi_14"] == 50.0:
        rsi_s = compute_rsi(close, 14)
        if not rsi_s.empty:
            result["rsi_14"] = _safe_float(rsi_s.iloc[-1], 50.0)

    if result["macd"] == 0.0 and result["macd_signal"] == 0.0:
        m, ms, mh = compute_macd(close, 12, 26, 9)
        if not m.empty:
            result["macd"] = _safe_float(m.iloc[-1])
            result["macd_signal"] = _safe_float(ms.iloc[-1])
            result["macd_histogram"] = _safe_float(mh.iloc[-1])

    if result["sma_20"] == 0.0:
        s20 = compute_sma(close, 20)
        if not s20.empty:
            result["sma_20"] = _safe_float(s20.iloc[-1])

    if result["sma_50"] == 0.0:
        s50 = compute_sma(close, 50)
        if not s50.empty:
            result["sma_50"] = _safe_float(s50.iloc[-1])

    if result["sma_200"] == 0.0:
        s200 = compute_sma(close, 200)
        if not s200.empty:
            result["sma_200"] = _safe_float(s200.iloc[-1])

    price = _safe_float(close.iloc[-1])
    sma20 = result["sma_20"]
    sma50 = result["sma_50"]
    if price and sma20 and sma50:
        if price > sma20 > sma50 and result["macd"] > result["macd_signal"]:
            result["trend"] = "bullish"
        elif price < sma20 < sma50 and result["macd"] < result["macd_signal"]:
            result["trend"] = "bearish"
        else:
            result["trend"] = "neutral"

    return result


def _build_technical_interpretation(ta_data: dict, info: dict) -> str:
    """Produces a concise English technical interpretation string."""
    rsi  = ta_data.get("rsi_14", 50)
    macd = ta_data.get("macd", 0)
    macd_sig = ta_data.get("macd_signal", 0)
    trend = ta_data.get("trend", "neutral")
    price = _safe_float(info.get("currentPrice") or info.get("regularMarketPrice"), 0)
    sma20  = ta_data.get("sma_20", 0)
    sma200 = ta_data.get("sma_200", 0)

    parts = []
    if rsi < 30:
        parts.append(f"RSI at {rsi:.1f} signals oversold conditions.")
    elif rsi > 70:
        parts.append(f"RSI at {rsi:.1f} signals overbought conditions.")
    else:
        parts.append(f"RSI at {rsi:.1f} is in neutral territory.")

    if macd > macd_sig:
        parts.append("MACD is bullish above its signal line.")
    else:
        parts.append("MACD is bearish below its signal line.")

    if price and sma20 and price > sma20:
        parts.append("Price is above the 20-day moving average.")
    elif price and sma20:
        parts.append("Price is below the 20-day moving average.")

    if sma200 and price:
        if price > sma200:
            parts.append("Long-term trend is constructive (above SMA 200).")
        else:
            parts.append("Price is below the 200-day average — long-term caution warranted.")

    return " ".join(parts) or f"Technical trend is {trend}."


def _build_fundamental_interpretation(info: dict) -> str:
    pe  = _safe_float(info.get("trailingPE"))
    peg = _safe_float(info.get("pegRatio"))
    gm  = _safe_float(info.get("grossMargins"))
    nm  = _safe_float(info.get("netMargins") or info.get("profitMargins"))
    parts = []
    if pe:
        parts.append(f"Trailing P/E of {pe:.1f}{'x, which is elevated.' if pe > 30 else 'x is within a reasonable range.'}")
    if peg:
        parts.append(f"PEG ratio of {peg:.2f} suggests {'fair value relative to growth.' if peg < 2 else 'the stock may be overvalued relative to its growth rate.'}")
    if gm:
        parts.append(f"Gross margins of {gm*100:.1f}% are {'strong.' if gm > 0.4 else 'moderate.'}")
    if nm:
        parts.append(f"Net margin of {nm*100:.1f}%.")
    return " ".join(parts) or "Fundamental data is limited for this ticker."


def _derive_manipulation_flags(manip_assessment: dict) -> list:
    """Extracts flag labels from the manipulation assessment evidence list."""
    flags = []
    triggered = manip_assessment.get("triggered_rules", [])
    if isinstance(triggered, list):
        for rule in triggered:
            if isinstance(rule, dict):
                flags.append(rule.get("rule", ""))
            elif isinstance(rule, str):
                flags.append(rule)
    return [f for f in flags if f]


def build_stock_analysis_response(
    ticker: str,
    agent_state: dict,
    yf_info: dict,
    hist_df: pd.DataFrame,
) -> StockAnalysisResponse:
    """
    Builds a StockAnalysisResponse from:
    - agent_state: the final LangGraph state dict
    - yf_info:     yfinance Ticker.info dict
    - hist_df:     60-day OHLCV DataFrame
    """
    info = yf_info or {}

    # ── Company Overview ────────────────────────────────────────────────────
    company = CompanyOverviewSchema(
        ticker=ticker.upper(),
        name=info.get("shortName") or info.get("longName") or ticker,
        exchange=info.get("exchange") or info.get("exchangeName") or "N/A",
        sector=info.get("sector") or "Unknown",
        industry=info.get("industry") or "Unknown",
        country=info.get("country") or "N/A",
        currency=info.get("currency") or "USD",
        description=(info.get("longBusinessSummary") or "No description available.")[:600],
    )

    # ── Market Value ────────────────────────────────────────────────────────
    current_price = _safe_float(
        info.get("currentPrice") or info.get("regularMarketPrice")
        or (hist_df["Close"].iloc[-1] if not hist_df.empty else 0)
    )
    market = MarketValueSchema(
        current_price=current_price,
        market_cap=_safe_float(info.get("marketCap")),
        enterprise_value=_safe_float(info.get("enterpriseValue")),
        week_52_high=_safe_float(info.get("fiftyTwoWeekHigh")),
        week_52_low=_safe_float(info.get("fiftyTwoWeekLow")),
        average_volume=_safe_float(info.get("averageVolume")),
        beta=_safe_float(info.get("beta"), 1.0),
    )

    # ── Fundamental Analysis ────────────────────────────────────────────────
    fundamental = FundamentalAnalysisSchema(
        pe_ratio=_safe_float(info.get("trailingPE")),
        forward_pe=_safe_float(info.get("forwardPE")),
        peg_ratio=_safe_float(info.get("pegRatio")),
        revenue_ttm=_safe_float(info.get("totalRevenue")),
        revenue_growth_yoy=_safe_float(info.get("revenueGrowth")),
        gross_margin=_safe_float(info.get("grossMargins")),
        net_margin=_safe_float(info.get("netMargins") or info.get("profitMargins")),
        roe=_safe_float(info.get("returnOnEquity")),
        debt_to_equity=_safe_float(info.get("debtToEquity")) / 100.0
            if _safe_float(info.get("debtToEquity")) > 10 else _safe_float(info.get("debtToEquity")),
        current_ratio=_safe_float(info.get("currentRatio")),
        interpretation=_build_fundamental_interpretation(info),
    )

    # ── Technical Analysis ──────────────────────────────────────────────────
    ta_data = _compute_ta_extended(hist_df)
    technical = TechnicalAnalysisSchema(
        rsi_14=ta_data["rsi_14"],
        macd=ta_data["macd"],
        macd_signal=ta_data["macd_signal"],
        macd_histogram=ta_data["macd_histogram"],
        sma_20=ta_data["sma_20"],
        sma_50=ta_data["sma_50"],
        sma_200=ta_data["sma_200"],
        trend=ta_data["trend"],
        interpretation=_build_technical_interpretation(ta_data, info),
    )

    # ── Sentiment Analysis ──────────────────────────────────────────────────
    news_sentiment  = agent_state.get("news_sentiment", {})
    sentiment_score = _safe_float(agent_state.get("sentiment_signal", 0.0))
    if sentiment_score > 0.2:
        overall_sentiment = "positive"
    elif sentiment_score < -0.2:
        overall_sentiment = "negative"
    else:
        overall_sentiment = "neutral"

    news_summary = news_sentiment.get("summary", "") if isinstance(news_sentiment, dict) else ""
    sentiment = SentimentAnalysisSchema(
        overall_sentiment=overall_sentiment,
        sentiment_score=round(sentiment_score, 3),
        news_count_analyzed=_safe_int(info.get("totalNewsArticles"), 5),
        top_topics=_extract_topics(info, news_summary),
        interpretation=news_summary or f"Market sentiment is {overall_sentiment} for {ticker}.",
    )

    # ── Manipulation Detection ──────────────────────────────────────────────
    manip_assessment = agent_state.get("manipulation_assessment", {})
    manip_score_raw  = _safe_float(manip_assessment.get("score", 0.0))
    manip_score_norm = min(1.0, manip_score_raw / 100.0)   # normalize 0-100 → 0-1
    manip_risk_level = manip_assessment.get("risk_level", "LOW").lower()
    manip_flags      = _derive_manipulation_flags(manip_assessment)

    anomaly = agent_state.get("anomaly_assessment", {})
    volume_anomaly    = anomaly.get("contamination_rate", 0.0) > 0.06 if isinstance(anomaly, dict) else False
    price_spike       = any("spike" in ev.lower() for ev in (manip_assessment.get("evidence") or []))
    unusual_options   = any("option" in ev.lower() for ev in (manip_assessment.get("evidence") or []))
    insider_score     = _safe_float(manip_assessment.get("insider_pattern_score"), 0.0)

    manipulation = ManipulationDetectionSchema(
        risk_score=round(manip_score_norm, 3),
        risk_level=manip_risk_level,
        flags=manip_flags,
        volume_anomaly=volume_anomaly,
        price_spike_detected=price_spike,
        unusual_options_activity=unusual_options,
        insider_pattern_score=insider_score,
        explanation=manip_assessment.get("explanation")
            or f"Manipulation risk is {manip_risk_level.upper()} (score {manip_score_raw:.1f}/100).",
    )

    # ── Metadata ────────────────────────────────────────────────────────────
    confidence_score = min(1.0, abs(agent_state.get("final_score", 0.0)))
    confidence_pct   = _safe_int(agent_state.get("confidence", 0))
    confidence_norm  = confidence_pct / 100.0

    keywords = _extract_keywords(info)
    metadata = AnalysisMetadataSchema(
        data_sources=["Yahoo Finance", "Gemini AI", "Isolation Forest ML"],
        analysis_timestamp=datetime.now(timezone.utc).isoformat(),
        timeframe="Last 60 days",
        keywords_extracted=keywords,
        confidence_score=round(confidence_norm, 3),
    )

    return StockAnalysisResponse(
        company_overview=company,
        market_value=market,
        fundamental_analysis=fundamental,
        technical_analysis=technical,
        sentiment_analysis=sentiment,
        manipulation_detection=manipulation,
        metadata=metadata,
    )


def _extract_topics(info: dict, summary: str) -> list:
    topics = []
    sector = info.get("sector", "")
    industry = info.get("industry", "")
    if sector:
        topics.append(sector.lower())
    if industry and industry != sector:
        topics.append(industry.lower())
    # crude keyword extraction from summary
    keywords_to_check = ["earnings", "revenue", "growth", "AI", "margin", "demand", "supply", "debt"]
    if summary:
        for kw in keywords_to_check:
            if kw.lower() in summary.lower() and kw.lower() not in topics:
                topics.append(kw.lower())
    return topics[:5] if topics else ["markets", "equities"]


def _extract_keywords(info: dict) -> list:
    parts = []
    for field in ["sector", "industry", "country"]:
        v = info.get(field)
        if v and isinstance(v, str):
            parts.append(v.lower())
    extra = ["earnings", "revenue", "growth"]
    return (parts + extra)[:8]
