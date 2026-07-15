# Multi-Agent Stock Monitoring System 📈

An automated stock monitoring system built with Python, LangGraph, yfinance, and Google Gemini Flash 2.0. This system watches your selected stocks 24/7, computes technical indicators, analyzes news sentiment, evaluates market risk, and sends BUY/SELL/HOLD recommendations via Telegram.

نظام آلي لمراقبة الأسهم مبني باستخدام بايثون، لانج جراف (LangGraph)، وجوجل جيميناي (Gemini Flash). يقوم النظام بمراقبة الأسهم المختارة على مدار الساعة، ويحلل المؤشرات الفنية، ويقيم المشاعر العامة من الأخبار ومستوى المخاطر في السوق، ثم يرسل توصيات بالبيع، الشراء، أو الاحتفاظ (BUY/SELL/HOLD) عبر تطبيق تيليجرام.

## Architecture

```
[ Scheduler (APScheduler) ] -> Triggers every 5 minutes
       |
       v
[ LangGraph Workflow ]
       |
       +--> 1. Data Collector (yfinance) -> Stores OHLCV to SQLite
       |
       +--> 2. Technical Analyst (pandas-ta) -> RSI, MACD, BB, SMA
       |
       +--> 3. News Analyst (Gemini Flash) -> Sentiment Analysis
       |
       +--> 4. Risk Guard (pandas-ta) -> Volatility & ATR checks
       |
       +--> 5. Supervisor (Gemini Flash) -> Weights signals & writes reasoning
       |
       +--> 6. Notifier (Telegram) -> Formats & sends notification
```

## Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone <repository_url>
   cd stock-agent
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Environment Variables:**
   Copy `.env.example` to `.env` and fill in your keys:
   ```bash
   cp .env.example .env
   ```

4. **Run the Application:**
   ```bash
   python main.py
   ```

## Getting API Keys

### 1. Telegram Bot Token & Chat ID
- Open Telegram and search for `@BotFather`.
- Send `/newbot` and follow the steps to create a bot.
- Copy the **HTTP API Token** and paste it as `TELEGRAM_BOT_TOKEN` in `.env`.
- To get your Chat ID, send a message to your new bot, then visit:
  `https://api.telegram.org/bot<YOUR_BOT_TOKEN>/getUpdates`
- Find your `chat` -> `id` in the JSON response and set `TELEGRAM_CHAT_ID`.

### 2. Google Gemini API Key
- Go to [Google AI Studio](https://aistudio.google.com/app/apikey).
- Create a new API key.
- Paste it as `GEMINI_API_KEY` in `.env`.

## Configuration

To add or remove stocks from the watchlist, edit `config.py`:
```python
WATCHED_STOCKS = ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN"]
```
You can also change `CHECK_INTERVAL_MINUTES` to adjust how often the script runs.

## Sample Output

*(Screenshot placeholder - A picture of a Telegram message with technical indicators, sentiment, and reasoning in Arabic)*
