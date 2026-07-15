import pandas as pd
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
        lower_band = df["BBL_20_2.0"].iloc[-1]
        upper_band = df["BBU_20_2.0"].iloc[-1]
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

        # SMA Crossover (20 vs 50)
        df.ta.sma(length=20, append=True)
        df.ta.sma(length=50, append=True)
        sma20 = df["SMA_20"].iloc[-1]
        sma50 = df["SMA_50"].iloc[-1]
        
        # Need to handle case if we don't have 50 days (e.g. lookback is 30)
        # We might not have sma50 if lookback is 30. The prompt says LOOKBACK_DAYS=30.
        # Oh, if lookback is 30, SMA50 will be NaN! Let's handle this.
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
        # Find the volume SMA column
        vol_sma_cols = [c for c in df.columns if c.startswith("VOL_SMA")]
        if vol_sma_cols:
            vol_sma = df[vol_sma_cols[0]].iloc[-1]
            current_vol = df["Volume"].iloc[-1]
            if current_vol > 1.5 * vol_sma:
                # Amplify the signal if volume is high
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

    # Cap signal between -1.0 and 1.0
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
        # ATR 14
        df.ta.atr(length=14, append=True)
        atr_col = [c for c in df.columns if c.startswith("ATRr") or c.startswith("ATR")][0]
        atr = df[atr_col].iloc[-1]
        
        # 10-day Volatility (std of daily returns)
        returns = df["Close"].pct_change()
        volatility = returns.tail(10).std()
        
        return {
            "atr": atr,
            "volatility": volatility
        }
    except Exception:
        return {"atr": 0.0, "volatility": 0.0}
