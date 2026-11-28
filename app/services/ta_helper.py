"""
ta_helper.py — Safe pandas-ta wrapper with pure pandas fallback.
Allows technical analysis calculations on Python versions (like 3.14) where numba is unavailable.
"""
import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

HAS_PANDAS_TA = False
try:
    import pandas_ta as ta
    HAS_PANDAS_TA = True
except Exception as e:
    logger.warning(f"pandas_ta import unavailable ({e}). Using pure pandas fallback.")


def compute_rsi(series: pd.Series, length: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=length, min_periods=length).mean()
    avg_loss = loss.rolling(window=length, min_periods=length).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50.0)


def compute_macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    exp1 = series.ewm(span=fast, adjust=False).mean()
    exp2 = series.ewm(span=slow, adjust=False).mean()
    macd = exp1 - exp2
    macd_signal = macd.ewm(span=signal, adjust=False).mean()
    macd_hist = macd - macd_signal
    return macd, macd_signal, macd_hist


def compute_bbands(series: pd.Series, length: int = 20, std: float = 2.0):
    sma = series.rolling(window=length).mean()
    rolling_std = series.rolling(window=length).std()
    upper = sma + (rolling_std * std)
    lower = sma - (rolling_std * std)
    return lower, sma, upper


def compute_sma(series: pd.Series, length: int = 20) -> pd.Series:
    return series.rolling(window=length).mean()


def compute_atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(window=length).mean()
