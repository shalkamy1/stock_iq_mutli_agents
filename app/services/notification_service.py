"""
notification_service.py — WebSocket notification service for real-time frontend delivery.
"""
import logging
from datetime import datetime, timezone
from fastapi import WebSocket
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

class NotificationService:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        """Accepts a new WebSocket connection and adds it to the active list."""
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(f"New WebSocket client connected. Total connections: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        """Removes a WebSocket connection from the active list."""
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
            logger.info(f"WebSocket client disconnected. Total connections: {len(self.active_connections)}")

    async def broadcast(self, message: Dict[str, Any]):
        """Broadcasts a JSON message to all active WebSocket clients."""
        logger.info(f"Broadcasting notification to {len(self.active_connections)} clients: {message.get('ticker')}")
        disconnected_connections = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception as e:
                logger.warning(f"Failed to send message to WebSocket client: {e}")
                disconnected_connections.append(connection)
        
        for connection in disconnected_connections:
            self.disconnect(connection)

# Global notification service instance
notification_service = NotificationService()

async def send_recommendation(state: dict) -> None:
    """
    Formats and sends a recommendation notification to all connected clients.
    Fires in the background from the supervisor node.
    """
    try:
        ticker = state["ticker"]
        price_data = state.get("price_data", {})
        price = 0.0
        if isinstance(price_data, dict):
            price = price_data.get("quote", {}).get("current_price") or price_data.get("close") or 0.0
        try:
            price = float(price)
        except (ValueError, TypeError):
            price = 0.0
            
        recommendation = state.get("recommendation", "HOLD")
        confidence = state.get("confidence", 0)
        
        # Formatting technical details
        indicators = state.get("indicators", {})
        if isinstance(indicators, str):
            tech_details = f"Technical data unavailable ({indicators})"
        else:
            rsi_val = indicators.get("RSI")
            if rsi_val is None:
                rsi_val = indicators.get("rsi", 0.0)
                
            macd_sig = indicators.get("MACD_signal")
            if macd_sig is None:
                macd_sig = indicators.get("macd_signal", "Neutral")
                
            bb_sig = indicators.get("BB_signal")
            if bb_sig is None:
                bb_sig = indicators.get("bb_signal", "Neutral")
                
            try:
                rsi_val = float(rsi_val)
                tech_details = f"RSI {rsi_val:.1f} | MACD {macd_sig} | {bb_sig}"
            except (ValueError, TypeError):
                tech_details = f"RSI {rsi_val} | MACD {macd_sig} | {bb_sig}"
        
        sentiment_score = state.get("sentiment_signal", 0.0)
        risk_assessment = state.get("risk_assessment", {})
        risk_level = "UNKNOWN"
        if isinstance(risk_assessment, dict):
            risk_level = risk_assessment.get("level", "UNKNOWN")
            
        reasoning = state.get("reasoning", "")
        fair_value = state.get("fair_value", {})
        
        # Format Fair Value details
        fv_consensus = None
        fv_upside_pct = 0.0
        fv_estimates = {}
        if fair_value and isinstance(fair_value, dict):
            fv_consensus = fair_value.get("consensus")
            fv_upside_pct = fair_value.get("upside_pct", 0.0)
            fv_estimates = fair_value.get("estimates", {})

        payload = {
            "type": "recommendation",
            "ticker": ticker,
            "price": price,
            "recommendation": recommendation,
            "confidence": confidence,
            "technical_details": tech_details,
            "sentiment_score": sentiment_score,
            "risk_level": risk_level,
            "reasoning": reasoning,
            "fair_value": {
                "consensus": fv_consensus,
                "upside_pct": fv_upside_pct,
                "estimates": fv_estimates
            },
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        
        await notification_service.broadcast(payload)
    except Exception as e:
        logger.error(f"Failed to broadcast notification: {e}")
