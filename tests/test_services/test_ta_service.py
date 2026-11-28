"""
test_ta_service.py — Unit tests for the TAService technical analysis calculator.
"""
import pytest
import numpy as np
import pandas as pd
from app.services.ta_service import TAService

@pytest.fixture
def ohlcv_df():
    np.random.seed(42)
    close = 100 + np.cumsum(np.random.randn(40))
    return pd.DataFrame({
        "Open":   close - 0.5,
        "High":   close + 1,
        "Low":    close - 1,
        "Close":  close,
        "Volume": np.random.randint(1000, 5000, 40),
    })

def test_rsi_in_valid_range(ohlcv_df):
    svc = TAService()
    result = svc.compute(ohlcv_df)
    assert 0 <= result["rsi"] <= 100

def test_macd_keys_present(ohlcv_df):
    svc = TAService()
    result = svc.compute(ohlcv_df)
    assert "macd" in result
    assert "macd_signal" in result

def test_bollinger_keys_present(ohlcv_df):
    svc = TAService()
    result = svc.compute(ohlcv_df)
    assert "bb_upper" in result
    assert "bb_lower" in result

def test_insufficient_data_returns_defaults():
    svc = TAService()
    small_df = pd.DataFrame({"Open": [100], "High": [101], "Low": [99], "Close": [100], "Volume": [1000]})
    result = svc.compute(small_df)
    assert result["rsi"] == 50.0
