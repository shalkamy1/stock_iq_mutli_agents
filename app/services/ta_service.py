"""
ta_service.py — Technical analysis calculation service.
"""
import pandas as pd
from app.services.ta_helper import (
    HAS_PANDAS_TA, compute_rsi, compute_macd, compute_bbands
)
if HAS_PANDAS_TA:
    import pandas_ta as ta

class TAService:
    def compute(self, df: pd.DataFrame) -> dict:
        """Computes technical indicators using pandas-ta."""
        if df is None or len(df) < 26:
            return {
                "rsi": 50.0,
                "macd": 0.0,
                "macd_signal": 0.0,
                "bb_upper": 0.0,
                "bb_lower": 0.0
            }
        
        df = df.copy()
        
        if HAS_PANDAS_TA:
            try:
                # RSI (14)
                df.ta.rsi(length=14, append=True)
                rsi_col = [c for c in df.columns if c.startswith("RSI")][0]
                rsi = float(df[rsi_col].iloc[-1])
                
                # MACD (12, 26, 9)
                df.ta.macd(fast=12, slow=26, signal=9, append=True)
                macd_col = [c for c in df.columns if c.startswith("MACD_")][0]
                macds_col = [c for c in df.columns if c.startswith("MACDs_")][0]
                macd = float(df[macd_col].iloc[-1])
                macd_signal = float(df[macds_col].iloc[-1])
                
                # Bollinger Bands (20, 2)
                df.ta.bbands(length=20, std=2, append=True)
                bbl_col = [c for c in df.columns if c.startswith("BBL_")][0]
                bbu_col = [c for c in df.columns if c.startswith("BBU_")][0]
                bb_lower = float(df[bbl_col].iloc[-1])
                bb_upper = float(df[bbu_col].iloc[-1])
                
                return {
                    "rsi": rsi,
                    "macd": macd,
                    "macd_signal": macd_signal,
                    "bb_upper": bb_upper,
                    "bb_lower": bb_lower,
                }
            except Exception:
                pass

        # Fallback using pure pandas
        close = df["Close"]
        rsi_series = compute_rsi(close, 14)
        m, ms, _ = compute_macd(close, 12, 26, 9)
        bbl, _, bbu = compute_bbands(close, 20, 2)

        return {
            "rsi": float(rsi_series.iloc[-1]) if not rsi_series.empty else 50.0,
            "macd": float(m.iloc[-1]) if not m.empty else 0.0,
            "macd_signal": float(ms.iloc[-1]) if not ms.empty else 0.0,
            "bb_upper": float(bbu.iloc[-1]) if not bbu.empty else 0.0,
            "bb_lower": float(bbl.iloc[-1]) if not bbl.empty else 0.0,
        }
