import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Application configuration
WATCHED_STOCKS = ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN"]
CHECK_INTERVAL_MINUTES = 5
LOOKBACK_DAYS = 60  # days of history for indicators (needs >50 for SMA50)

# API Keys
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Database
DB_NAME = "stock_agent.db"
