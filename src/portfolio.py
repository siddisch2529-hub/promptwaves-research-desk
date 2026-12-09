"""Virtual paper-trading allocation and stop-loss rule engine."""

from __future__ import annotations

import math
from typing import Any, Dict

from src.config import RISK_PROFILES
from src.schemas import JudgeVerdict, PaperPortfolioPlan


def build_paper_portfolio_plan(
    virtual_capital_inr: float,
    risk_profile: str,
    metrics: Dict[str, Any],
    verdict: JudgeVerdict,
) -> PaperPortfolioPlan:
    """Compute a conservative educational paper-trading allocation and stop-loss rule."""
    profile = RISK_PROFILES.get(risk_profile, RISK_PROFILES["Balanced"])
    ltp = float(metrics["ltp"])
    atr_14_pct = metrics.get("atr_14_pct")
    vol_30d = metrics.get("vol_30d")
    prob = verdict.outperform_probability_pct

    # Scale allocation conservatively based on Judge probability & volatility.
    base_pct = profile["base_allocation_pct"]
    max_pct = profile["max_allocation_pct"]

    if prob >= 65:
        raw_alloc_pct = max_pct
    elif prob >= 55:
        raw_alloc_pct = (base_pct + max_pct) / 2.0
    elif prob >= 45:
        raw_alloc_pct = base_pct * 0.65
    else:
        # Bearish / underperform bias: keep paper position minimal (watchlist / tiny probe only)
        raw_alloc_pct = 0.0

    # Volatility haircut if 30D annualized volatility exceeds 32%
    if raw_alloc_pct > 0 and vol_30d is not None and vol_30d > 32.0:
        haircut = max(0.55, 32.0 / vol_30d)
        raw_alloc_pct *= haircut

    alloc_pct = round(min(max_pct, max(0.0, raw_alloc_pct)), 1)
    alloc_inr = round(virtual_capital_inr * (alloc_pct / 100.0), 2)
    shares = int(math.floor(alloc_inr / ltp)) if (alloc_inr > 0 and ltp > 0) else 0
    actual_alloc_inr = round(shares * ltp, 2)
    actual_alloc_pct = round((actual_alloc_inr / virtual_capital_inr) * 100.0, 1) if virtual_capital_inr > 0 else 0.0
    remaining_inr = round(max(0.0, virtual_capital_inr - actual_alloc_inr), 2)

    # Stop-loss anchored to 14-day ATR% and bounded by profile limits
    if atr_14_pct is not None and atr_14_pct > 0:
        computed_sl_pct = atr_14_pct * profile["stop_loss_atr_mult"]
    else:
        computed_sl_pct = (profile["min_stop_loss_pct"] + profile["max_stop_loss_pct"]) / 2.0

    stop_loss_pct = round(
        min(profile["max_stop_loss_pct"], max(profile["min_stop_loss_pct"], computed_sl_pct)),
        2,
    )
    stop_loss_price = round(ltp * (1.0 - stop_loss_pct / 100.0), 2)
    max_virtual_loss = round(shares * (ltp - stop_loss_price), 2)

    if shares == 0:
        rationale = (
            f"Because the Judge assigned a {prob}% probability of outperforming Nifty 50 "
            f"({verdict.stance_label}) or single-share price (₹{ltp:,.2f}) exceeds the risk-adjusted "
            f"allocation budget, the safest virtual paper action is 0% exposure (stay in virtual cash / Nifty 50 ETF)."
        )
        sl_rule = (
            f"No virtual entry triggered. If price stabilizes and probability rises above 55%, "
            f"use a {stop_loss_pct:.1f}% protective stop-loss (approx. ₹{stop_loss_price:,.2f} at current price)."
        )
    else:
        vol_note = f"30D volatility of {vol_30d:.1f}%" if vol_30d is not None else "current market conditions"
        rationale = (
            f"Sized at {actual_alloc_pct:.1f}% of your virtual ₹{virtual_capital_inr:,.0f} paper capital "
            f"({shares} virtual shares @ ₹{ltp:,.2f}) under the '{risk_profile}' profile. "
            f"This reflects a {prob}% outperform forecast adjusted for {vol_note}, keeping "
            f"₹{remaining_inr:,.0f} safely diversified in virtual cash/index reserves."
        )
        sl_rule = (
            f"Exit the virtual paper trade automatically if the daily close drops below ₹{stop_loss_price:,.2f} "
            f"(-{stop_loss_pct:.1f}% from ₹{ltp:,.2f}, capped at ~₹{max_virtual_loss:,.0f} virtual loss), "
            f"or re-evaluate at the 4-week horizon."
        )

    return PaperPortfolioPlan(
        virtual_capital_inr=virtual_capital_inr,
        risk_profile=risk_profile,
        suggested_allocation_pct=actual_alloc_pct,
        suggested_allocation_inr=actual_alloc_inr,
        remaining_cash_or_index_inr=remaining_inr,
        estimated_virtual_shares=shares,
        entry_reference_price_inr=round(ltp, 2),
        stop_loss_pct=stop_loss_pct,
        stop_loss_price_inr=stop_loss_price,
        max_virtual_loss_at_stop_inr=max_virtual_loss,
        review_horizon_days=28,
        position_rationale=rationale,
        stop_loss_rule_text=sl_rule,
    )
