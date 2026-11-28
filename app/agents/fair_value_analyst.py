"""
fair_value_analyst.py — Agent 3b: Intrinsic value via Graham, Sector P/E, and PEG.
"""
import logging
import math
import asyncio
import yfinance as yf
from app.agents.state import AgentState

logger = logging.getLogger(__name__)

SECTOR_PE = {
    "Technology": 28.0, "Consumer Cyclical": 22.0,
    "Communication Services": 20.0, "Healthcare": 24.0,
    "Financial Services": 15.0, "Industrials": 20.0,
    "Consumer Defensive": 20.0, "Energy": 12.0,
    "Utilities": 16.0, "Real Estate": 18.0,
    "Basic Materials": 14.0, "Unknown": 20.0,
}

yf_lock = asyncio.Lock()

def _fetch_fundamentals_sync(ticker: str) -> dict:
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        return {
            "eps": info.get("trailingEps"),
            "forward_eps": info.get("forwardEps"),
            "book_value": info.get("bookValue"),
            "pe_ratio": info.get("trailingPE"),
            "forward_pe": info.get("forwardPE"),
            "peg_ratio": info.get("pegRatio"),
            "earnings_growth": info.get("earningsGrowth"),
            "revenue_growth": info.get("revenueGrowth"),
            "current_price": info.get("currentPrice"),
            "sector": info.get("sector", "Unknown"),
            "industry": info.get("industry", "Unknown"),
            "name": info.get("shortName", ticker),
        }
    except Exception as e:
        logger.error(f"Error fetching fundamentals for {ticker}: {e}")
        return {}

async def fetch_fundamentals(ticker: str) -> dict:
    async with yf_lock:
        return await asyncio.to_thread(_fetch_fundamentals_sync, ticker)

def _graham_number(eps: float, book_value: float) -> float | None:
    if eps is None or book_value is None or eps <= 0 or book_value <= 0:
        return None
    return math.sqrt(22.5 * eps * book_value)

def _pe_fair_value(eps: float, sector: str, forward_eps: float | None = None) -> float | None:
    best_eps = forward_eps if forward_eps and forward_eps > 0 else eps
    if best_eps is None or best_eps <= 0:
        return None
    return best_eps * SECTOR_PE.get(sector, 20.0)

def _peg_fair_value(eps: float, growth_rate: float | None) -> float | None:
    if eps is None or growth_rate is None or eps <= 0 or growth_rate <= 0:
        return None
    growth_pct = growth_rate * 100
    fair_pe = max(growth_pct, 5.0)
    return eps * fair_pe

async def fair_value_analyst_node(state: AgentState) -> dict:
    """Agent 3b: Estimates fair value via Graham, Sector P/E, and PEG."""
    ticker = state["ticker"]
    logger.info(f"[{ticker}] Running Fair Value Analyst...")

    fundamentals = await fetch_fundamentals(ticker)
    current_price = fundamentals.get("current_price") or (
        state.get("price_data", {}).get("quote", {}).get("current_price")
    )

    if not fundamentals or current_price is None or current_price <= 0:
        logger.warning(f"[{ticker}] Insufficient fundamental data for fair value.")
        return {
            "fair_value": {"estimates": {}, "consensus": None, "signal": 0.0, "upside_pct": 0.0, "summary": "Insufficient fundamental data to calculate fair value."},
            "fair_value_signal": 0.0,
        }

    eps = fundamentals.get("eps")
    forward_eps = fundamentals.get("forward_eps")
    book_value = fundamentals.get("book_value")
    growth_rate = fundamentals.get("earnings_growth")
    sector = fundamentals.get("sector", "Unknown")

    estimates: dict[str, float] = {}
    g = _graham_number(eps, book_value)
    if g:
        estimates["Graham Number"] = round(g, 2)
    p = _pe_fair_value(eps, sector, forward_eps)
    if p:
        estimates["P/E Sector Average"] = round(p, 2)
    peg = _peg_fair_value(eps, growth_rate)
    if peg:
        estimates["PEG-Based"] = round(peg, 2)

    consensus = round(sum(estimates.values()) / len(estimates), 2) if estimates else None

    if consensus and consensus > 0:
        upside_pct = ((consensus - current_price) / current_price) * 100
        fair_value_signal = max(-1.0, min(1.0, upside_pct / 50.0))
    else:
        upside_pct = 0.0
        fair_value_signal = 0.0

    if consensus is None:
        summary = "Could not calculate fair value due to missing fundamental data."
    elif upside_pct > 15:
        summary = f"Current price ${current_price:.2f} is undervalued compared to estimated fair value of ${consensus:.2f} ({upside_pct:+.1f}%)."
    elif upside_pct < -15:
        summary = f"Current price ${current_price:.2f} is overvalued compared to estimated fair value of ${consensus:.2f} ({upside_pct:+.1f}%)."
    else:
        summary = f"Current price ${current_price:.2f} is close to estimated fair value of ${consensus:.2f} ({upside_pct:+.1f}%)."

    logger.info(f"[{ticker}] Fair Value → consensus=${consensus}, upside={upside_pct:+.1f}%, signal={fair_value_signal:+.2f}")
    return {
        "fair_value": {"estimates": estimates, "consensus": consensus, "signal": fair_value_signal, "upside_pct": round(upside_pct, 2), "summary": summary},
        "fair_value_signal": fair_value_signal,
    }
