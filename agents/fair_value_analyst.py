import logging
import math
from models.state import AgentState
from tools.yfinance_tools import fetch_fundamentals

logger = logging.getLogger(__name__)

# ─── Sector-based average P/E multipliers (fallback benchmarks) ──────────────
SECTOR_PE = {
    "Technology":            28.0,
    "Consumer Cyclical":     22.0,
    "Communication Services":20.0,
    "Healthcare":            24.0,
    "Financial Services":    15.0,
    "Industrials":           20.0,
    "Consumer Defensive":    20.0,
    "Energy":                12.0,
    "Utilities":             16.0,
    "Real Estate":           18.0,
    "Basic Materials":       14.0,
    "Unknown":               20.0,
}

def _graham_number(eps: float, book_value: float) -> float | None:
    """
    Benjamin Graham's intrinsic value formula:
    √(22.5 × EPS × Book Value per Share)
    Returns None if inputs are invalid.
    """
    if eps is None or book_value is None:
        return None
    if eps <= 0 or book_value <= 0:
        return None
    return math.sqrt(22.5 * eps * book_value)

def _pe_fair_value(eps: float, sector: str, forward_eps: float | None = None) -> float | None:
    """
    Fair value = EPS × sector-average P/E.
    Prefers forward EPS if available.
    """
    best_eps = forward_eps if forward_eps and forward_eps > 0 else eps
    if best_eps is None or best_eps <= 0:
        return None
    sector_multiple = SECTOR_PE.get(sector, 20.0)
    return best_eps * sector_multiple

def _peg_fair_value(eps: float, growth_rate: float | None) -> float | None:
    """
    PEG-based fair value: P/E = Growth Rate (%) → Price = EPS × growth_rate.
    Growth rate here is annual earnings growth (0‒1 scale → convert to %).
    A PEG of 1 is considered fairly valued.
    """
    if eps is None or growth_rate is None:
        return None
    if eps <= 0 or growth_rate <= 0:
        return None
    growth_pct = growth_rate * 100          # convert 0.15 → 15
    fair_pe = max(growth_pct, 5.0)          # floor at 5× to avoid tiny multiples
    return eps * fair_pe

async def fair_value_analyst_node(state: AgentState) -> dict:
    """
    Agent 3b: Estimates fair value using three methods and produces:
      - fair_value_estimates  : dict of method → price
      - fair_value_consensus  : average of available estimates
      - fair_value_signal     : float -1.0 → 1.0 (upside vs current price)
      - fair_value_summary    : human-readable Arabic summary
    """
    ticker = state["ticker"]
    logger.info(f"[{ticker}] Running Fair Value Analyst...")

    # ── 1. Fetch fundamentals ────────────────────────────────────────────────
    fundamentals = await fetch_fundamentals(ticker)

    current_price = fundamentals.get("current_price") or (
        state.get("price_data", {}).get("quote", {}).get("current_price")
    )

    if not fundamentals or current_price is None or current_price <= 0:
        logger.warning(f"[{ticker}] Insufficient fundamental data for fair value.")
        return {
            "fair_value": {
                "estimates": {},
                "consensus": None,
                "signal": 0.0,
                "upside_pct": 0.0,
                "summary": "بيانات أساسية غير كافية لحساب القيمة العادلة.",
            },
            "fair_value_signal": 0.0,
        }

    eps         = fundamentals.get("eps")
    forward_eps = fundamentals.get("forward_eps")
    book_value  = fundamentals.get("book_value")
    growth_rate = fundamentals.get("earnings_growth")
    sector      = fundamentals.get("sector", "Unknown")

    # ── 2. Compute three estimates ───────────────────────────────────────────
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

    # ── 3. Consensus = simple average of available estimates ─────────────────
    if estimates:
        consensus = round(sum(estimates.values()) / len(estimates), 2)
    else:
        consensus = None

    # ── 4. Signal: how far current price is from consensus ──────────────────
    if consensus and consensus > 0:
        upside_pct = ((consensus - current_price) / current_price) * 100
        # Normalise to -1…1: cap at ±50 % → divide by 50
        raw_signal = upside_pct / 50.0
        fair_value_signal = max(-1.0, min(1.0, raw_signal))
    else:
        upside_pct = 0.0
        fair_value_signal = 0.0

    # ── 5. Arabic summary ────────────────────────────────────────────────────
    estimates_lines = "\n".join(f"  • {k}: ${v:.2f}" for k, v in estimates.items())

    if consensus is None:
        summary = "تعذّر احتساب القيمة العادلة بسبب نقص البيانات الأساسية."
    elif upside_pct > 15:
        direction = "مُقيَّم بأقل من قيمته الحقيقية"
        summary = (
            f"السعر الحالي ${current_price:.2f} يُعدّ {direction} مقارنةً "
            f"بالقيمة العادلة المُقدَّرة ${consensus:.2f} "
            f"(إمكانية ارتفاع {upside_pct:+.1f}٪)."
        )
    elif upside_pct < -15:
        direction = "مُقيَّم بأعلى من قيمته الحقيقية"
        summary = (
            f"السعر الحالي ${current_price:.2f} يُعدّ {direction} مقارنةً "
            f"بالقيمة العادلة المُقدَّرة ${consensus:.2f} "
            f"(احتمال هبوط {upside_pct:+.1f}٪)."
        )
    else:
        summary = (
            f"السعر الحالي ${current_price:.2f} قريب من القيمة العادلة "
            f"المُقدَّرة ${consensus:.2f} ({upside_pct:+.1f}٪)."
        )

    logger.info(
        f"[{ticker}] Fair Value → consensus=${consensus}, "
        f"upside={upside_pct:+.1f}%, signal={fair_value_signal:+.2f}"
    )

    return {
        "fair_value": {
            "estimates":   estimates,
            "consensus":   consensus,
            "signal":      fair_value_signal,
            "upside_pct":  round(upside_pct, 2),
            "summary":     summary,
        },
        "fair_value_signal": fair_value_signal,
    }
