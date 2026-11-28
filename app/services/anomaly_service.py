"""
anomaly_service.py — Isolation Forest anomaly detection service.
"""
from datetime import datetime, timedelta
from sklearn.ensemble import IsolationForest
from app.config import settings
import pandas as pd

class AnomalyService:
    def __init__(self):
        self._model: IsolationForest | None = None
        self._last_fit: datetime | None = None
        self._fitted = False

    def _should_refit(self) -> bool:
        if not self._fitted or self._last_fit is None:
            return True
        refit_delta = timedelta(hours=settings.anomaly.refit_interval_hours)
        return datetime.now() - self._last_fit > refit_delta

    def fit(self, df: pd.DataFrame) -> None:
        """Fit the model on historical data. Call at startup and on schedule."""
        features = settings.anomaly.features
        # Ensure only requested features are used
        available_features = [f for f in features if f in df.columns]
        X = df[available_features].dropna()
        if len(X) < 20:
            return  # not enough data to fit
        self._model = IsolationForest(
            contamination=settings.anomaly.contamination,
            random_state=42,
            n_jobs=-1,
        )
        self._model.fit(X)
        self._fitted = True
        self._last_fit = datetime.now()

    def fit_if_needed(self, df: pd.DataFrame) -> None:
        """Call before predict — auto-refits based on schedule."""
        if self._should_refit():
            self.fit(df)

    def predict(self, row: dict) -> float:
        """Returns anomaly score. Negative = anomaly, positive = normal."""
        if not self._fitted or self._model is None:
            return 0.0  # neutral score if model not ready
        features = settings.anomaly.features
        X = [[row.get(f, 0.0) for f in features]]
        return float(self._model.decision_function(X)[0])

    def is_anomaly(self, row: dict, threshold: float = 0.0) -> bool:
        return self.predict(row) < threshold

# Singleton — import this instance everywhere
anomaly_service = AnomalyService()
