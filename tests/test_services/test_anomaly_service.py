"""
test_anomaly_service.py — Unit tests for the AnomalyService Isolation Forest wrapper.
"""
import pytest
import pandas as pd
from app.services.anomaly_service import AnomalyService

@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "close":  [100, 102, 98, 101, 250, 99, 103, 101, 100, 102,
                   98, 101, 99, 103, 102, 100, 98, 101, 99, 103],
        "volume": [1000, 1100, 950, 1050, 50000, 1000, 1100, 1050, 1000, 1100,
                   950, 1050, 1000, 1100, 1050, 1000, 950, 1050, 1000, 1100],
        "rsi":    [55, 57, 48, 52, 95, 51, 56, 53, 55, 57,
                   48, 52, 51, 56, 54, 55, 48, 52, 51, 56],
        "macd":   [0.5, 0.6, 0.3, 0.4, 5.0, 0.4, 0.5, 0.4, 0.5, 0.6,
                   0.3, 0.4, 0.4, 0.5, 0.4, 0.5, 0.3, 0.4, 0.4, 0.5],
    })

def test_fit_sets_fitted_flag(sample_df):
    svc = AnomalyService()
    assert not svc._fitted
    svc.fit(sample_df)
    assert svc._fitted

def test_anomaly_detected_on_spike(sample_df):
    svc = AnomalyService()
    svc.fit(sample_df)
    spike_row = {"close": 250, "volume": 50000, "rsi": 95, "macd": 5.0}
    assert svc.is_anomaly(spike_row)

def test_normal_row_not_anomaly(sample_df):
    svc = AnomalyService()
    svc.fit(sample_df)
    normal_row = {"close": 101, "volume": 1050, "rsi": 52, "macd": 0.4}
    assert not svc.is_anomaly(normal_row)

def test_predict_returns_neutral_when_not_fitted():
    svc = AnomalyService()
    result = svc.predict({"close": 100, "volume": 1000, "rsi": 50, "macd": 0.5})
    assert result == 0.0

def test_fit_skips_when_insufficient_data():
    svc = AnomalyService()
    tiny_df = pd.DataFrame({"close": [100], "volume": [1000], "rsi": [50], "macd": [0.5]})
    svc.fit(tiny_df)
    assert not svc._fitted
