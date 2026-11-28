"""
config.py — Nested configuration settings utilizing pydantic-settings.
"""
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class AgentSettings(BaseModel):
    check_interval_minutes: int = 5
    watched_stocks: list[str] = ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN"]
    lookback_days: int = 60
    cache_ttl_seconds: int = 300
    # Supervisor weighted scoring
    technical_weight:    float = 0.40
    sentiment_weight:    float = 0.25
    valuation_weight:    float = 0.20
    anomaly_weight:      float = 0.10
    manipulation_weight: float = 0.05
    # Decision thresholds
    buy_threshold:  float = 0.35
    sell_threshold: float = -0.35

class DBSettings(BaseModel):
    sqlite_path: str = "stock_agent.db"
    wal_mode:    bool = True

class TelegramSettings(BaseModel):
    bot_token: str = Field("", validation_alias="TELEGRAM_BOT_TOKEN")
    chat_id:   str = Field("", validation_alias="TELEGRAM_CHAT_ID")
    # Only notify if signal != HOLD OR confidence > this threshold
    min_confidence_to_notify: int = 60

class AnomalySettings(BaseModel):
    contamination:       float = 0.05
    refit_interval_hours: int = 24
    features: list[str] = ["close", "volume", "rsi", "macd"]

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    gemini_api_key:    str = Field("", validation_alias="GEMINI_API_KEY")
    alpha_vantage_key: str = Field("", validation_alias="ALPHA_VANTAGE_KEY")
    cors_origins:      list[str] = Field(
        ["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:8000"],
        validation_alias="CORS_ORIGINS"
    )

    # JWT Authentication settings
    # Required: set JWT_SECRET in .env (never hardcode it here).
    jwt_secret:                 str = Field(..., min_length=32, validation_alias="JWT_SECRET")
    jwt_algorithm:              str = Field("HS256", validation_alias="JWT_ALGORITHM")
    access_token_expire_minutes: int = Field(1440, validation_alias="ACCESS_TOKEN_EXPIRE_MINUTES") # 24 hours

    agents:   AgentSettings   = AgentSettings()
    db:       DBSettings      = DBSettings()
    telegram: TelegramSettings = TelegramSettings()
    anomaly:  AnomalySettings  = AnomalySettings()

settings = Settings()
