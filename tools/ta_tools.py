import pandas as pd
from app.services.ta_helper import (
    HAS_PANDAS_TA, compute_rsi, compute_macd, compute_bbands, compute_sma, compute_atr
)
if HAS_PANDAS_TA:
    import pandas_ta as ta

def compute_technical_signals(df: pd.DataFrame) -> dict:
    """
    Computes technical indicators using pandas-ta and generates a combined signal.
    """
    if df is None or len(df) < 26:  # Need enough data for MACD
        return {"signal": 0.0, "details": "Not enough data"}

    # Ensure required columns are present and correctly named
    if "Close" not in df.columns or "Volume" not in df.columns:
        return {"signal": 0.0, "details": "Missing required columns"}

    signal_score = 0.0
    details = {}

    try:
        if HAS_PANDAS_TA:
            # RSI (14)
            df.ta.rsi(length=14, append=True)
            rsi = df["RSI_14"].iloc[-1]
            details["RSI"] = rsi
            if rsi < 30:
                signal_score += 0.3  # Bullish
                details["RSI_signal"] = "Bullish (Oversold)"
            elif rsi > 70:
                signal_score -= 0.3  # Bearish
                details["RSI_signal"] = "Bearish (Overbought)"
            else:
                details["RSI_signal"] = "Neutral"

            # MACD (12, 26, 9)
            df.ta.macd(fast=12, slow=26, signal=9, append=True)
            macd_line = df["MACD_12_26_9"].iloc[-1]
            macd_signal = df["MACDs_12_26_9"].iloc[-1]
            details["MACD"] = macd_line
            if macd_line > macd_signal:
                signal_score += 0.3
                details["MACD_signal"] = "Bullish"
            else:
                signal_score -= 0.3
                details["MACD_signal"] = "Bearish"

            # Bollinger Bands (20, 2)
            df.ta.bbands(length=20, std=2, append=True)
            bbl_cols = [c for c in df.columns if c.startswith("BBL_")]
            bbu_cols = [c for c in df.columns if c.startswith("BBU_")]
            if bbl_cols and bbu_cols:
                lower_band = df[bbl_cols[0]].iloc[-1]
                upper_band = df[bbu_cols[0]].iloc[-1]
                close_price = df["Close"].iloc[-1]
                details["BB_lower"] = lower_band
                details["BB_upper"] = upper_band
                if close_price < lower_band:
                    signal_score += 0.2
                    details["BB_signal"] = "Bullish (Below lower band)"
                elif close_price > upper_band:
                    signal_score -= 0.2
                    details["BB_signal"] = "Bearish (Above upper band)"
                else:
                    details["BB_signal"] = "Neutral"
            else:
                details["BB_signal"] = "Neutral"

            # SMA Crossover (20 vs 50)
            df.ta.sma(length=20, append=True)
            df.ta.sma(length=50, append=True)
            sma20 = df["SMA_20"].iloc[-1]
            sma50 = df["SMA_50"].iloc[-1]
            
            if pd.isna(sma50):
                details["SMA_signal"] = "Not enough data for SMA50"
            else:
                if sma20 > sma50:
                    signal_score += 0.2
                    details["SMA_signal"] = "Bullish (SMA20 > SMA50)"
                else:
                    signal_score -= 0.2
                    details["SMA_signal"] = "Bearish (SMA20 <= SMA50)"

            # Volume Confirmation
            df.ta.sma(close=df["Volume"], length=20, append=True, prefix="VOL")
            vol_sma_cols = [c for c in df.columns if c.startswith("VOL_SMA")]
            if vol_sma_cols:
                vol_sma = df[vol_sma_cols[0]].iloc[-1]
                current_vol = df["Volume"].iloc[-1]
                if current_vol > 1.5 * vol_sma:
                    if signal_score > 0:
                        signal_score += 0.1
                        details["Volume_signal"] = "Bullish Confirmation"
                    elif signal_score < 0:
                        signal_score -= 0.1
                        details["Volume_signal"] = "Bearish Confirmation"
                else:
                    details["Volume_signal"] = "Normal"
        else:
            # Pure Pandas Fallback
            close = df["Close"]
            rsi_s = compute_rsi(close, 14)
            rsi = rsi_s.iloc[-1] if not rsi_s.empty else 50.0
            details["RSI"] = rsi
            if rsi < 30:
                signal_score += 0.3
                details["RSI_signal"] = "Bullish (Oversold)"
            elif rsi > 70:
                signal_score -= 0.3
                details["RSI_signal"] = "Bearish (Overbought)"
            else:
                details["RSI_signal"] = "Neutral"

            m, ms, _ = compute_macd(close, 12, 26, 9)
            macd_line = m.iloc[-1] if not m.empty else 0.0
            macd_signal = ms.iloc[-1] if not ms.empty else 0.0
            details["MACD"] = macd_line
            if macd_line > macd_signal:
                signal_score += 0.3
                details["MACD_signal"] = "Bullish"
            else:
                signal_score -= 0.3
                details["MACD_signal"] = "Bearish"

            bbl_s, _, bbu_s = compute_bbands(close, 20, 2)
            lower_band = bbl_s.iloc[-1] if not bbl_s.empty else 0.0
            upper_band = bbu_s.iloc[-1] if not bbu_s.empty else 0.0
            close_price = close.iloc[-1]
            details["BB_lower"] = lower_band
            details["BB_upper"] = upper_band
            if close_price < lower_band:
                signal_score += 0.2
                details["BB_signal"] = "Bullish (Below lower band)"
            elif close_price > upper_band:
                signal_score -= 0.2
                details["BB_signal"] = "Bearish (Above upper band)"
            else:
                details["BB_signal"] = "Neutral"

            s20_s = compute_sma(close, 20)
            s50_s = compute_sma(close, 50)
            sma20 = s20_s.iloc[-1] if not s20_s.empty else 0.0
            sma50 = s50_s.iloc[-1] if not s50_s.empty else 0.0
            if pd.isna(sma50) or sma50 == 0.0:
                details["SMA_signal"] = "Not enough data for SMA50"
            else:
                if sma20 > sma50:
                    signal_score += 0.2
                    details["SMA_signal"] = "Bullish (SMA20 > SMA50)"
                else:
                    signal_score -= 0.2
                    details["SMA_signal"] = "Bearish (SMA20 <= SMA50)"

            vol_s = compute_sma(df["Volume"], 20)
            vol_sma = vol_s.iloc[-1] if not vol_s.empty else 0.0
            current_vol = df["Volume"].iloc[-1]
            if vol_sma > 0 and current_vol > 1.5 * vol_sma:
                if signal_score > 0:
                    signal_score += 0.1
                    details["Volume_signal"] = "Bullish Confirmation"
                elif signal_score < 0:
                    signal_score -= 0.1
                    details["Volume_signal"] = "Bearish Confirmation"
            else:
                details["Volume_signal"] = "Normal"

    except Exception as e:
        return {"signal": 0.0, "details": f"Error computing TA: {e}"}

    signal_score = max(-1.0, min(1.0, signal_score))
    
    return {
        "signal": signal_score,
        "details": details
    }

def compute_risk_metrics(df: pd.DataFrame) -> dict:
    """
    Computes ATR (14) and 10-day volatility.
    """
    if df is None or len(df) < 14:
        return {"atr": 0.0, "volatility": 0.0}
    
    try:
        if HAS_PANDAS_TA:
            df.ta.atr(length=14, append=True)
            atr_col = [c for c in df.columns if c.startswith("ATRr") or c.startswith("ATR")][0]
            atr = df[atr_col].iloc[-1]
        else:
            atr_s = compute_atr(df, 14)
            atr = atr_s.iloc[-1] if not atr_s.empty else 0.0
        
        returns = df["Close"].pct_change()
        volatility = returns.tail(10).std()
        
        return {
            "atr": float(atr),
            "volatility": float(volatility) if not pd.isna(volatility) else 0.0
        }
    except Exception:
        return {"atr": 0.0, "volatility": 0.0}
