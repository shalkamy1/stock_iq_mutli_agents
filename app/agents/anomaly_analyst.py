"""
anomaly_analyst.py — Agent 4a: Runs Isolation Forest anomaly detection on price/volume data.
"""
import logging
import asyncio
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from app.agents.state import AgentState
from app.services.anomaly_service import anomaly_service

logger = logging.getLogger(__name__)

def _build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Builds engineered features for anomaly detection."""
    feats = pd.DataFrame(index=df.index)
    close = df["Close"]
    volume = df["Volume"]

    feats["price_change_pct"] = close.pct_change()
    feats["price_range_pct"] = (df["High"] - df["Low"]) / close.shift(1).replace(0, np.nan)
    feats["gap_up_pct"] = (df["Open"] - close.shift(1)) / close.shift(1).replace(0, np.nan)

    vol_mean = volume.rolling(20).mean()
    vol_std = volume.rolling(20).std().replace(0, np.nan)
    feats["volume_zscore"] = (volume - vol_mean) / vol_std
    feats["close_vs_sma20"] = (close / close.rolling(20).mean()) - 1

    feats.replace([np.inf, -np.inf], np.nan, inplace=True)
    feats.dropna(inplace=True)
    return feats

def _run_anomaly_sync(df: pd.DataFrame, ticker: str) -> dict:
    """Synchronously run Isolation Forest on price/volume features."""
    if df is None or len(df) < 30:
        return {"anomaly_count": 0, "contamination_rate": 0.0, "recent_anomalies": [], "signal": 0.0}

    try:
        feats = _build_features(df)
        if feats.empty or len(feats) < 20:
            return {"anomaly_count": 0, "contamination_rate": 0.0, "recent_anomalies": [], "signal": 0.0}

        scaler = StandardScaler()
        X = scaler.fit_transform(feats)

        model = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
        predictions = model.fit_predict(X)
        scores = model.decision_function(X)

        anomaly_mask = predictions == -1
        anomaly_count = int(anomaly_mask.sum())
        contamination_rate = anomaly_count / len(predictions)
        anomaly_dates = [str(d.date() if hasattr(d, "date") else d) for d in feats.index[anomaly_mask]][-10:]

        # Signal: map contamination_rate to -1..0 range (more anomalies = more negative)
        anomaly_signal = max(-1.0, -(contamination_rate / 0.1))

        logger.info(f"[{ticker}] Anomaly: {anomaly_count} flagged days ({contamination_rate*100:.1f}%), signal={anomaly_signal:.2f}")
        return {
            "anomaly_count": anomaly_count,
            "contamination_rate": round(contamination_rate, 4),
            "recent_anomalies": anomaly_dates,
            "signal": round(anomaly_signal, 3),
        }
    except Exception as e:
        logger.error(f"[{ticker}] Anomaly detection failed: {e}")
        return {"anomaly_count": 0, "contamination_rate": 0.0, "recent_anomalies": [], "signal": 0.0}

async def anomaly_analyst_node(state: AgentState) -> dict:
    """Agent 4a: Runs ML anomaly detection on OHLCV data."""
    ticker = state["ticker"]
    logger.info(f"[{ticker}] Running Anomaly Analyst...")

    price_data = state.get("price_data", {})
    if not price_data or "history" not in price_data:
        return {"anomaly_assessment": {}, "anomaly_signal": 0.0}

    df = price_data["history"]
    result = await asyncio.to_thread(_run_anomaly_sync, df, ticker)

    return {
        "anomaly_assessment": result,
        "anomaly_signal": result.get("signal", 0.0)
    }
