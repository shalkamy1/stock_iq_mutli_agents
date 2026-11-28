"""
routes.py — FastAPI routes for StockIQ intelligence platform.
"""
from fastapi import APIRouter, Depends, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from typing import List, Optional

from app.database import get_db
from app.api.schemas import (
    WatchedStockCreate, WatchedStockResponse,
    RecommendationResponse, StatusResponse,
    StockAnalysisResponse, AnalyzeRequest,
)
from app.api.full_analysis import fetch_full_info, build_stock_analysis_response
from app.models.stock import WatchedStock
from app.models.recommendation import Recommendation
from app.models.user import User
from app.agents.graph import build_graph
from app.config import settings
from app.api.auth import auth_router
from app.api.deps import get_current_user, get_current_user_optional

router = APIRouter(prefix="/api")
router.include_router(auth_router)

@router.post("/analyze", response_model=RecommendationResponse)
async def analyze_ticker(
    ticker: str = Query(..., description="Stock ticker symbol"),
    current_user: Optional[User] = Depends(get_current_user_optional),
    db: AsyncSession = Depends(get_db)
):
    """Runs the LangGraph multi-agent workflow for a specific ticker on-demand and returns the recommendation."""
    app_graph = build_graph()
    user_id = current_user.id if current_user else None
    initial_state = {
        "ticker": ticker.upper().strip(),
        "user_id": user_id,
        "price_data": {},
        "indicators": {},
        "news_sentiment": {},
        "risk_assessment": {},
        "fair_value": {},
        "technical_signal": 0.0,
        "sentiment_signal": 0.0,
        "fair_value_signal": 0.0,
        "final_score": 0.0,
        "recommendation": "HOLD",
        "confidence": 0,
        "reasoning": "",
        "notification_sent": False
    }
    try:
        final_state = await app_graph.ainvoke(initial_state)
        actual_ticker = final_state.get("ticker", ticker.upper().strip())
        
        # Save or update recommendation with user_id association
        stmt = (
            select(Recommendation)
            .where(Recommendation.ticker == actual_ticker)
            .order_by(Recommendation.timestamp.desc())
            .limit(1)
        )
        result = await db.execute(stmt)
        rec = result.scalars().first()
        if rec and user_id and not rec.user_id:
            rec.user_id = user_id
            await db.commit()
            await db.refresh(rec)

        if not rec:
            raise HTTPException(status_code=500, detail="Analysis finished but recommendation was not saved.")
        return rec
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@router.post("/analyze/full", response_model=StockAnalysisResponse, response_model_by_alias=True)
async def analyze_ticker_full(
    request: Optional[AnalyzeRequest] = None,
    ticker: Optional[str] = Query(None, description="Stock ticker symbol (can also be provided in JSON body)"),
):
    """
    Runs the full LangGraph multi-agent pipeline and returns a rich StockAnalysisResponse
    that exactly matches the frontend StockAnalysis TypeScript type.

    Accepts the ticker via query param (?ticker=AAPL) OR via JSON body {"ticker": "AAPL"}.
    """
    # Resolve ticker from either source
    resolved_ticker = (ticker or (request.ticker if request else None) or "").upper().strip()
    if not resolved_ticker:
        raise HTTPException(status_code=422, detail="ticker is required as query param or in JSON body.")

    app_graph = build_graph()
    initial_state = {
        "ticker": resolved_ticker,
        "price_data": {},
        "indicators": {},
        "news_sentiment": {},
        "risk_assessment": {},
        "fair_value": {},
        "anomaly_assessment": {},
        "manipulation_assessment": {},
        "technical_signal": 0.0,
        "sentiment_signal": 0.0,
        "fair_value_signal": 0.0,
        "anomaly_signal": 0.0,
        "manipulation_signal": 0.0,
        "final_score": 0.0,
        "recommendation": "HOLD",
        "confidence": 0,
        "reasoning": "",
        "notification_sent": False,
    }
    try:
        final_state = await app_graph.ainvoke(initial_state)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent pipeline failed: {exc}")

    actual_ticker = final_state.get("ticker", resolved_ticker)

    # Fetch fresh yfinance info (may reuse cached data from data_collector)
    try:
        yf_data = await fetch_full_info(actual_ticker)
        yf_info = yf_data.get("info", {})
        hist_df = yf_data.get("history")
    except Exception:
        yf_info = {}
        hist_df = None

    # Also try to use price_data already in state (avoids a second yfinance call)
    price_data = final_state.get("price_data", {})
    if isinstance(price_data, dict) and "quote" in price_data:
        state_info = price_data.get("quote", {}).get("info", {})
        if state_info:
            yf_info = {**state_info, **yf_info}  # merge, prefer fresh
        if hist_df is None or (hasattr(hist_df, "empty") and hist_df.empty):
            hist_df = price_data.get("history")

    try:
        response = build_stock_analysis_response(
            ticker=actual_ticker,
            agent_state=final_state,
            yf_info=yf_info,
            hist_df=hist_df,
        )
        return response
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to assemble analysis response: {exc}")

@router.get("/recommendations", response_model=List[RecommendationResponse])
async def get_recommendations(
    ticker: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
    current_user: Optional[User] = Depends(get_current_user_optional),
    db: AsyncSession = Depends(get_db)
):
    """Fetches recommendation history from the database, isolated per user if authenticated."""
    stmt = select(Recommendation)
    if current_user:
        stmt = stmt.where(Recommendation.user_id == current_user.id)
    if ticker:
        stmt = stmt.where(Recommendation.ticker == ticker.upper().strip())
    stmt = stmt.order_by(Recommendation.timestamp.desc()).offset(offset).limit(limit)
    result = await db.execute(stmt)
    return result.scalars().all()

@router.get("/recommendations/{ticker}", response_model=List[RecommendationResponse])
async def get_ticker_recommendations(
    ticker: str,
    limit: int = 100,
    offset: int = 0,
    current_user: Optional[User] = Depends(get_current_user_optional),
    db: AsyncSession = Depends(get_db)
):
    """Fetches recommendation history for a specific ticker."""
    stmt = select(Recommendation).where(Recommendation.ticker == ticker.upper().strip())
    if current_user:
        stmt = stmt.where(Recommendation.user_id == current_user.id)
    stmt = stmt.order_by(Recommendation.timestamp.desc()).offset(offset).limit(limit)
    result = await db.execute(stmt)
    return result.scalars().all()

@router.get("/watched-stocks", response_model=List[WatchedStockResponse])
async def get_watched_stocks(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """Returns the list of active watched stocks for the authenticated user."""
    stmt = select(WatchedStock).where(
        WatchedStock.user_id == current_user.id,
        WatchedStock.is_active == True
    )
    result = await db.execute(stmt)
    return result.scalars().all()

@router.post("/watched-stocks", response_model=WatchedStockResponse)
async def add_watched_stock(
    payload: WatchedStockCreate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """Adds a ticker symbol to the user's watched list."""
    ticker = payload.ticker.upper().strip()
    stmt = select(WatchedStock).where(
        WatchedStock.user_id == current_user.id,
        WatchedStock.ticker == ticker
    )
    result = await db.execute(stmt)
    existing = result.scalars().first()
    if existing:
        if existing.is_active:
            raise HTTPException(status_code=400, detail="Stock is already watched in your list.")
        existing.is_active = True
        await db.commit()
        await db.refresh(existing)
        return existing
    
    new_stock = WatchedStock(user_id=current_user.id, ticker=ticker, is_active=True)
    db.add(new_stock)
    await db.commit()
    await db.refresh(new_stock)
    return new_stock

@router.delete("/watched-stocks/{ticker}", response_model=WatchedStockResponse)
async def remove_watched_stock(
    ticker: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """De-activates a ticker from the user's watched stocks list."""
    stmt = select(WatchedStock).where(
        WatchedStock.user_id == current_user.id,
        WatchedStock.ticker == ticker.upper().strip()
    )
    result = await db.execute(stmt)
    stock = result.scalars().first()
    if not stock or not stock.is_active:
        raise HTTPException(status_code=404, detail="Watched stock not found in your list.")
    
    stock.is_active = False
    await db.commit()
    await db.refresh(stock)
    return stock

@router.get("/status", response_model=StatusResponse)
async def get_status(
    current_user: Optional[User] = Depends(get_current_user_optional),
    db: AsyncSession = Depends(get_db)
):
    """Returns background scheduler state and list of watched stocks for current user."""
    from app.scheduler import scheduler
    if current_user:
        stmt = select(WatchedStock.ticker).where(
            WatchedStock.user_id == current_user.id,
            WatchedStock.is_active == True
        )
    else:
        stmt = select(WatchedStock.ticker).where(WatchedStock.is_active == True)
        
    result = await db.execute(stmt)
    stocks = result.scalars().all()
    
    watched = list(stocks) if stocks else settings.agents.watched_stocks
    
    return {
        "scheduler_active": scheduler.running if scheduler else False,
        "watched_stocks": watched,
        "check_interval_minutes": settings.agents.check_interval_minutes
    }

@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time stock notifications."""
    from app.services.notification_service import notification_service
    await notification_service.connect(websocket)
    try:
        while True:
            # Wait for any message from client (keeps connection alive and handles disconnects)
            await websocket.receive_text()
    except WebSocketDisconnect:
        notification_service.disconnect(websocket)
    except Exception as e:
        notification_service.disconnect(websocket)

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>StockIQ - لوحة مراقبة الأسهم</title>
    <link href="https://fonts.googleapis.com/css2?family=Cairo:wght@300;400;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-color: #0f172a;
            --card-bg: rgba(30, 41, 59, 0.7);
            --border-color: rgba(255, 255, 255, 0.1);
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --accent-buy: #10b981;
            --accent-sell: #ef4444;
            --accent-hold: #f59e0b;
            --glow-buy: rgba(16, 185, 129, 0.2);
            --glow-sell: rgba(239, 68, 68, 0.2);
            --glow-hold: rgba(245, 158, 11, 0.2);
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Cairo', sans-serif;
        }

        body {
            background-color: var(--bg-color);
            background-image: 
                radial-gradient(at 0% 0%, rgba(30, 58, 138, 0.3) 0px, transparent 50%),
                radial-gradient(at 50% 0%, rgba(109, 40, 217, 0.2) 0px, transparent 50%);
            color: var(--text-primary);
            min-height: 100vh;
            padding: 2rem;
            overflow-x: hidden;
        }

        header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 2rem;
            padding-bottom: 1rem;
            border-bottom: 1px solid var(--border-color);
        }

        h1 {
            font-size: 2rem;
            font-weight: 700;
            background: linear-gradient(135deg, #60a5fa, #c084fc);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        .status-badge {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            background: rgba(30, 41, 59, 0.8);
            padding: 0.5rem 1rem;
            border-radius: 9999px;
            font-size: 0.9rem;
            border: 1px solid var(--border-color);
            font-weight: 600;
        }

        .status-dot {
            width: 10px;
            height: 10px;
            border-radius: 50%;
            background-color: var(--accent-sell);
            box-shadow: 0 0 8px var(--accent-sell);
            transition: all 0.3s ease;
        }

        .status-dot.connected {
            background-color: var(--accent-buy);
            box-shadow: 0 0 8px var(--accent-buy);
        }

        .status-dot.connecting {
            background-color: var(--accent-hold);
            box-shadow: 0 0 8px var(--accent-hold);
            animation: pulse 1s infinite alternate;
        }

        @keyframes pulse {
            from { opacity: 0.4; }
            to { opacity: 1; }
        }

        .container {
            max-width: 1200px;
            margin: 0 auto;
        }

        .control-panel {
            background: var(--card-bg);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 1.5rem;
            margin-bottom: 2rem;
            display: flex;
            gap: 1rem;
            align-items: center;
            flex-wrap: wrap;
        }

        .input-group {
            display: flex;
            gap: 0.5rem;
            flex-grow: 1;
        }

        input {
            background: rgba(15, 23, 42, 0.6);
            border: 1px solid var(--border-color);
            padding: 0.75rem 1rem;
            border-radius: 8px;
            color: var(--text-primary);
            font-size: 1rem;
            outline: none;
            width: 100%;
            transition: border-color 0.2s;
        }

        input:focus {
            border-color: #3b82f6;
        }

        button {
            background: linear-gradient(135deg, #2563eb, #7c3aed);
            color: white;
            border: none;
            padding: 0.75rem 1.5rem;
            border-radius: 8px;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.1s, opacity 0.2s;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        button:hover {
            opacity: 0.9;
        }

        button:active {
            transform: scale(0.98);
        }

        button:disabled {
            background: #475569;
            cursor: not-allowed;
        }

        .cards-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(350px, 1fr));
            gap: 1.5rem;
        }

        .card {
            background: var(--card-bg);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 1.5rem;
            position: relative;
            overflow: hidden;
            transition: transform 0.3s cubic-bezier(0.4, 0, 0.2, 1), box-shadow 0.3s ease;
            animation: fadeIn 0.5s ease-out;
        }

        .card:hover {
            transform: translateY(-5px);
        }

        .card.buy {
            border-top: 4px solid var(--accent-buy);
            box-shadow: 0 4px 20px var(--glow-buy);
        }

        .card.sell {
            border-top: 4px solid var(--accent-sell);
            box-shadow: 0 4px 20px var(--glow-sell);
        }

        .card.hold {
            border-top: 4px solid var(--accent-hold);
            box-shadow: 0 4px 20px var(--glow-hold);
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .card-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 1rem;
        }

        .ticker {
            font-size: 1.5rem;
            font-weight: 700;
            letter-spacing: 0.5px;
        }

        .price {
            font-size: 1.25rem;
            font-weight: 600;
        }

        .recommendation-badge {
            padding: 0.25rem 0.75rem;
            border-radius: 9999px;
            font-weight: 700;
            font-size: 0.85rem;
            text-transform: uppercase;
        }

        .recommendation-badge.buy { background: rgba(16, 185, 129, 0.2); color: #34d399; }
        .recommendation-badge.sell { background: rgba(239, 68, 68, 0.2); color: #f87171; }
        .recommendation-badge.hold { background: rgba(245, 158, 11, 0.2); color: #fbbf24; }

        .metric {
            display: flex;
            justify-content: space-between;
            padding: 0.5rem 0;
            border-bottom: 1px solid rgba(255, 255, 255, 0.05);
            font-size: 0.95rem;
        }

        .metric-label {
            color: var(--text-secondary);
        }

        .metric-value {
            font-weight: 600;
            text-align: left;
        }

        .reasoning {
            margin-top: 1rem;
            padding-top: 1rem;
            border-top: 1px dashed rgba(255, 255, 255, 0.1);
            font-size: 0.9rem;
            line-height: 1.6;
            color: #cbd5e1;
            font-style: italic;
        }

        .fair-value-box {
            background: rgba(255, 255, 255, 0.03);
            border-radius: 8px;
            padding: 0.75rem;
            margin-top: 0.75rem;
            border: 1px solid rgba(255, 255, 255, 0.05);
        }

        .fair-value-title {
            font-size: 0.85rem;
            font-weight: 600;
            color: var(--text-secondary);
            margin-bottom: 0.25rem;
            display: flex;
            align-items: center;
            gap: 0.25rem;
        }

        .fair-value-details {
            display: flex;
            justify-content: space-between;
            font-size: 0.9rem;
        }

        .upside.positive { color: var(--accent-buy); }
        .upside.negative { color: var(--accent-sell); }

        .no-data {
            grid-column: 1 / -1;
            text-align: center;
            padding: 3rem;
            background: var(--card-bg);
            border-radius: 16px;
            border: 1px dashed var(--border-color);
            color: var(--text-secondary);
        }

        .timestamp {
            font-size: 0.75rem;
            color: var(--text-secondary);
            margin-top: 0.75rem;
            text-align: left;
        }

        .toast-container {
            position: fixed;
            bottom: 2rem;
            left: 2rem;
            display: flex;
            flex-direction: column;
            gap: 0.5rem;
            z-index: 9999;
        }

        .toast {
            background: rgba(30, 41, 59, 0.9);
            border: 1px solid var(--border-color);
            color: var(--text-primary);
            padding: 1rem 1.5rem;
            border-radius: 8px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.5);
            font-size: 0.95rem;
            animation: slideIn 0.3s ease-out;
            border-right: 4px solid var(--accent-buy);
            max-width: 350px;
        }

        @keyframes slideIn {
            from { transform: translateX(-100%); opacity: 0; }
            to { transform: translateX(0); opacity: 1; }
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>📊 StockIQ Intelligence</h1>
            <div class="status-badge">
                <div id="statusDot" class="status-dot"></div>
                <span id="statusText">جاري الاتصال...</span>
            </div>
        </header>

        <div class="control-panel">
            <div class="input-group">
                <input type="text" id="tickerInput" placeholder="أدخل رمز السهم (مثال: NVDA, AAPL)" uppercase>
            </div>
            <button id="analyzeBtn" onclick="runAnalysis()">
                <span>⚡ تشغيل التحليل الفوري</span>
            </button>
        </div>

        <div class="cards-grid" id="cardsGrid">
            <div class="no-data" id="noDataMessage">
                لا توجد تنبيهات نشطة حالياً. ابدأ بتشغيل تحليل فوري لأي سهم أو انتظر المجدول التلقائي.
            </div>
        </div>
    </div>

    <div class="toast-container" id="toastContainer"></div>

    <script>
        const cardsGrid = document.getElementById('cardsGrid');
        const noDataMessage = document.getElementById('noDataMessage');
        const statusDot = document.getElementById('statusDot');
        const statusText = document.getElementById('statusText');
        const analyzeBtn = document.getElementById('analyzeBtn');
        const tickerInput = document.getElementById('tickerInput');
        const toastContainer = document.getElementById('toastContainer');

        let ws;
        const recommendationsMap = new Map();

        function connectWebSocket() {
            statusDot.className = 'status-dot connecting';
            statusText.innerText = 'جاري الاتصال...';

            const loc = window.location;
            let wsUri = loc.protocol === "https:" ? "wss:" : "ws:";
            // Support both direct route prefix or root connection
            wsUri += "//" + loc.host + "/api/ws";

            ws = new WebSocket(wsUri);

            ws.onopen = () => {
                statusDot.className = 'status-dot connected';
                statusText.innerText = 'متصل بالبث المباشر';
                showToast("تم الاتصال بالخادم بنجاح", "success");
            };

            ws.onclose = () => {
                statusDot.className = 'status-dot';
                statusText.innerText = 'غير متصل';
                showToast("فقد الاتصال بالخادم، جاري المحاولة بعد 5 ثواني...", "error");
                setTimeout(connectWebSocket, 5000);
            };

            ws.onerror = (err) => {
                console.error("WebSocket error:", err);
            };

            ws.onmessage = (event) => {
                try {
                    const data = JSON.parse(event.data);
                    if (data.type === 'recommendation') {
                        handleRecommendation(data);
                    }
                } catch (e) {
                    console.error("Error parsing WS message:", e);
                }
            };
        }

        function showToast(message, type = "success") {
            const toast = document.createElement('div');
            toast.className = 'toast';
            if (type === 'error') {
                toast.style.borderRightColor = 'var(--accent-sell)';
            } else if (type === 'warning') {
                toast.style.borderRightColor = 'var(--accent-hold)';
            }
            toast.innerText = message;
            toastContainer.appendChild(toast);
            setTimeout(() => {
                toast.style.opacity = '0';
                toast.style.transition = 'opacity 0.5s';
                setTimeout(() => toast.remove(), 500);
            }, 4000);
        }

        function handleRecommendation(data) {
            recommendationsMap.set(data.ticker, data);
            renderCards();
            showToast(`تنبيه جديد لـ ${data.ticker}: توصية ${data.recommendation}`);
        }

        function renderCards() {
            if (recommendationsMap.size === 0) {
                noDataMessage.style.display = 'block';
                return;
            }
            noDataMessage.style.display = 'none';

            const sorted = Array.from(recommendationsMap.values()).sort((a, b) => new Date(b.timestamp) - new Date(a.timestamp));

            cardsGrid.innerHTML = '';
            sorted.forEach(item => {
                const card = document.createElement('div');
                const recClass = item.recommendation.toLowerCase();
                card.className = `card ${recClass}`;

                const rsiMacdText = item.technical_details || "N/A";
                const sentimentText = item.sentiment_score > 0.2 ? "إيجابي" : item.sentiment_score < -0.2 ? "سلبي" : "محايد";
                const sentimentValText = item.sentiment_score >= 0 ? `+${item.sentiment_score.toFixed(2)}` : `${item.sentiment_score.toFixed(2)}`;

                let fvHtml = '';
                if (item.fair_value && item.fair_value.consensus) {
                    const consensus = item.fair_value.consensus;
                    const upside = item.fair_value.upside_pct || 0.0;
                    const upsideClass = upside >= 0 ? 'positive' : 'negative';
                    const upsideSign = upside >= 0 ? '+' : '';
                    fvHtml = `
                        <div class="fair-value-box">
                            <div class="fair-value-title">💎 القيمة العادلة المتوافقة (Fair Value)</div>
                            <div class="fair-value-details">
                                <span>$${consensus.toFixed(2)}</span>
                                <span class="upside ${upsideClass}">${upsideSign}${upside.toFixed(1)}%</span>
                            </div>
                        </div>
                    `;
                }

                let riskAr = item.risk_level;
                if (riskAr === 'LOW') riskAr = 'منخفضة';
                else if (riskAr === 'MEDIUM') riskAr = 'متوسطة';
                else if (riskAr === 'HIGH') riskAr = 'مرتفعة';
                else if (riskAr === 'CRITICAL') riskAr = 'حرجة';

                const formattedTime = new Date(item.timestamp).toLocaleTimeString('ar-EG', { hour: '2-digit', minute: '2-digit', second: '2-digit' });

                card.innerHTML = `
                    <div class="card-header">
                        <span class="ticker">${item.ticker}</span>
                        <span class="recommendation-badge ${recClass}">${item.recommendation === 'BUY' ? 'شراء' : item.recommendation === 'SELL' ? 'بيع' : 'انتظار'}</span>
                    </div>
                    <div class="metric">
                        <span class="metric-label">السعر الحالي</span>
                        <span class="price">$${item.price.toFixed(2)}</span>
                    </div>
                    <div class="metric">
                        <span class="metric-label">مستوى الثقة</span>
                        <span class="metric-value">${item.confidence}%</span>
                    </div>
                    <div class="metric">
                        <span class="metric-label">المؤشرات الفنية</span>
                        <span class="metric-value" style="font-size:0.85rem;">${rsiMacdText}</span>
                    </div>
                    <div class="metric">
                        <span class="metric-label">معنويات الأخبار</span>
                        <span class="metric-value">${sentimentText} (${sentimentValText})</span>
                    </div>
                    <div class="metric">
                        <span class="metric-label">درجة المخاطرة</span>
                        <span class="metric-value">${riskAr}</span>
                    </div>
                    ${fvHtml}
                    <div class="reasoning">${item.reasoning}</div>
                    <div class="timestamp">تحديث: ${formattedTime}</div>
                `;
                cardsGrid.appendChild(card);
            });
        }

        async function runAnalysis() {
            const ticker = tickerInput.value.trim().toUpperCase();
            if (!ticker) {
                showToast("الرجاء إدخال رمز السهم أولاً", "warning");
                return;
            }

            analyzeBtn.disabled = true;
            const originalText = analyzeBtn.innerHTML;
            analyzeBtn.innerHTML = '<span>⏳ جاري التحليل...</span>';

            showToast(`بدء تحليل السهم ${ticker} في الخلفية...`);

            try {
                // Post to relative URL instead of hardcoded
                const response = await fetch(`/api/analyze?ticker=${ticker}`, { method: 'POST' });
                if (!response.ok) {
                    throw new Error("فشل طلب التحليل");
                }
                const data = await response.json();
                showToast(`اكتمل تحليل ${ticker}!`, "success");
            } catch (e) {
                showToast(`فشل تحليل ${ticker}: ${e.message}`, "error");
            } finally {
                analyzeBtn.disabled = false;
                analyzeBtn.innerHTML = originalText;
                tickerInput.value = '';
            }
        }

        connectWebSocket();
    </script>
</body>
</html>
"""

@router.get("/dashboard", response_class=HTMLResponse)
async def get_dashboard():
    """Serves the stock notification live dashboard."""
    return HTMLResponse(content=DASHBOARD_HTML)

