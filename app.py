"""PromptWaves Hackathon: Autonomous Multi-Agent AI Research Desk for Indian Retail Investors."""

from __future__ import annotations

import html
import os
import traceback
from typing import Dict, List, Optional

from dotenv import load_dotenv
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.agents import (
    run_guardrail_filter,
    run_judge_agent,
    run_rebuttal_round,
    run_three_agent_debate,
)
from src.citation_verifier import build_ledger_lookup, verify_claims
from src.config import (
    APP_TITLE,
    AVAILABLE_GEMINI_MODELS,
    BENCHMARK_NAME,
    BENCHMARK_TICKER,
    DEFAULT_GEMINI_MODEL,
    EDUCATIONAL_DISCLAIMER,
    JUDGE_TEST_PRESETS,
    POPULAR_NSE_STOCKS,
    RISK_PROFILES,
    SUPPORTED_LANGUAGES,
)
from src.market_data import (
    MarketSnapshot,
    append_validated_user_news_to_ledger,
    fetch_market_snapshot,
    format_inr_crores,
    normalize_indian_ticker,
)
from src.portfolio import build_paper_portfolio_plan
from src.schemas import (
    AgentRebuttal,
    AgentThesis,
    CitationVerificationReport,
    EvidenceItem,
    GroundedClaim,
    GuardrailResult,
    JudgeVerdict,
)

load_dotenv()


def _get_default_api_key() -> str:
    """Load default Gemini API key: st.secrets first, then os.environ."""
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if secret_key and str(secret_key).strip():
            return str(secret_key).strip()
    except Exception:
        pass
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    return ""


def _resolve_api_key(sidebar_key: str) -> str:
    """Resolve active Gemini API key from sidebar input, st.secrets, or os.environ."""
    cleaned_sidebar = (sidebar_key or "").strip()
    if cleaned_sidebar:
        return cleaned_sidebar
    return _get_default_api_key()


def _render_exception_details(prefix: str, exc: Exception) -> None:
    """Display the exact underlying Python exception and traceback in the Streamlit UI."""
    tb_text = traceback.format_exc()
    st.error(
        f"**{prefix}** — `{type(exc).__name__}: {exc}`\n\n"
        f"```python\n{tb_text.strip()}\n```"
    )


def _inject_custom_css(high_contrast_large: bool) -> None:
    """Inject accessible scalable rem typography, keyboard focus rings, and optional high-contrast mode."""
    base_font_rem = "1.15rem" if high_contrast_large else "1rem"
    small_font_rem = "0.98rem" if high_contrast_large else "0.88rem"
    badge_font_rem = "0.92rem" if high_contrast_large else "0.8rem"

    if high_contrast_large:
        theme_overrides = """
        .stApp, [data-testid="stSidebar"] {
            background-color: #0b0f19 !important;
            color: #ffffff !important;
        }
        .stApp p, .stApp li, .stApp label, .stApp span, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        [data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] span {
            color: #ffffff !important;
        }
        .stApp input, .stApp textarea, [data-baseweb="select"] > div {
            background-color: #111827 !important;
            color: #ffffff !important;
            border: 1.5px solid #cbd5e1 !important;
        }
        .stApp code {
            background-color: #1e293b !important;
            color: #fde047 !important;
        }
        .disclaimer-banner {
            border: 2px solid #fde047 !important;
            border-left: 6px solid #fde047 !important;
            background: #1c1917 !important;
            color: #fef9c3 !important;
        }
        .agent-card, .verdict-region, .accessible-alert {
            background: #111827 !important;
            color: #ffffff !important;
            border: 2px solid #e2e8f0 !important;
        }
        .bull-border { border-top: 6px solid #4ade80 !important; }
        .bear-border { border-top: 6px solid #f87171 !important; }
        .risk-border { border-top: 6px solid #fde047 !important; }
        .cite-pill {
            background: #1e3a8a !important;
            color: #ffffff !important;
            border: 2px solid #93c5fd !important;
        }
        .verified-badge {
            background: #14532d !important;
            color: #ffffff !important;
            border: 2px solid #4ade80 !important;
        }
        .warn-badge {
            background: #7f1d1d !important;
            color: #ffffff !important;
            border: 2px solid #fca5a5 !important;
        }
        .sr-fallback-box {
            background: #111827 !important;
            color: #f8fafc !important;
            border: 2px solid #38bdf8 !important;
        }
        """
    else:
        theme_overrides = """
        .disclaimer-banner {
            border: 1px solid rgba(217, 119, 6, 0.5);
            border-left: 5px solid #d97706;
            background: rgba(245, 158, 11, 0.12);
        }
        .agent-card, .verdict-region {
            border: 1px solid rgba(148, 163, 184, 0.35);
            background: rgba(148, 163, 184, 0.06);
        }
        .bull-border { border-top: 4px solid #15803d; }
        .bear-border { border-top: 4px solid #b91c1c; }
        .risk-border { border-top: 4px solid #b45309; }
        .cite-pill {
            background: rgba(37, 99, 235, 0.14);
            border: 1px solid rgba(37, 99, 235, 0.45);
        }
        .verified-badge {
            background: rgba(21, 128, 61, 0.16);
            border: 1px solid rgba(21, 128, 61, 0.55);
        }
        .warn-badge {
            background: rgba(185, 28, 28, 0.16);
            border: 1px solid rgba(185, 28, 28, 0.55);
        }
        .sr-fallback-box {
            background: rgba(14, 165, 233, 0.08);
            border: 1px solid rgba(14, 165, 233, 0.35);
        }
        """

    st.markdown(
        f"""
        <style>
        html, body, .stApp {{
            font-size: {base_font_rem};
            line-height: 1.55;
        }}
        .stApp p, .stApp li {{
            font-size: {base_font_rem};
            line-height: 1.6;
        }}
        .stApp small, .stCaptionContainer p {{
            font-size: {small_font_rem};
        }}
        /* High-visibility keyboard navigation focus outlines (WCAG 2.4.7) */
        button:focus, button:focus-visible,
        input:focus, input:focus-visible,
        textarea:focus, textarea:focus-visible,
        select:focus, select:focus-visible,
        a:focus, a:focus-visible,
        summary:focus, summary:focus-visible,
        [tabindex]:focus, [tabindex]:focus-visible,
        .stButton > button:focus, .stButton > button:focus-visible,
        [data-baseweb="select"] *:focus, [data-baseweb="input"] *:focus {{
            outline: 3px solid #facc15 !important;
            outline-offset: 2px !important;
            box-shadow: 0 0 0 4px rgba(250, 204, 21, 0.35) !important;
        }}
        .disclaimer-banner {{
            padding: 0.9rem 1.15rem;
            border-radius: 0.65rem;
            margin-bottom: 1rem;
            font-size: {small_font_rem};
            line-height: 1.55;
        }}
        .agent-card, .verdict-region {{
            padding: 1rem 1.15rem;
            border-radius: 0.75rem;
            margin-bottom: 0.85rem;
        }}
        .accessible-alert {{
            padding: 0.85rem 1.1rem;
            border-radius: 0.65rem;
            margin-bottom: 0.75rem;
            border-left: 5px solid #2563eb;
            font-size: {base_font_rem};
        }}
        .accessible-alert-pass {{
            border-left-color: #15803d;
            background: rgba(21, 128, 61, 0.12);
        }}
        .accessible-alert-block {{
            border-left-color: #b91c1c;
            background: rgba(185, 28, 28, 0.14);
        }}
        .cite-pill {{
            display: inline-block;
            padding: 0.15rem 0.5rem;
            border-radius: 0.375rem;
            font-size: {badge_font_rem};
            font-weight: 600;
            margin-right: 0.35rem;
        }}
        .verified-badge, .warn-badge {{
            display: inline-block;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: {badge_font_rem};
            font-weight: 700;
        }}
        .sr-fallback-box {{
            padding: 0.85rem 1rem;
            border-radius: 0.6rem;
            margin: 0.5rem 0 0.85rem 0;
            font-size: {small_font_rem};
        }}
        {theme_overrides}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_price_and_benchmark_charts(
    snapshot: MarketSnapshot,
    lookback_days: int,
    high_contrast_large: bool,
) -> None:
    hist = snapshot.history.tail(lookback_days).copy()
    bench = snapshot.benchmark_history.tail(lookback_days).copy()

    font_size = 15 if high_contrast_large else 12
    template = "plotly_dark" if high_contrast_large else None
    price_color = "#38bdf8" if high_contrast_large else "#1d4ed8"
    sma20_color = "#4ade80" if high_contrast_large else "#15803d"
    sma50_color = "#fde047" if high_contrast_large else "#b45309"
    bench_color = "#f472b6" if high_contrast_large else "#475569"

    col1, col2 = st.columns(2)

    sma20_full = snapshot.history["Close"].rolling(20).mean() if len(snapshot.history) >= 20 else pd.Series(dtype=float)
    sma50_full = snapshot.history["Close"].rolling(50).mean() if len(snapshot.history) >= 50 else pd.Series(dtype=float)

    with col1:
        fig_price = go.Figure()
        fig_price.add_trace(
            go.Scatter(
                x=hist.index,
                y=hist["Close"],
                mode="lines",
                name=f"{snapshot.ticker} Close (₹)",
                line=dict(width=2.6, color=price_color, dash="solid"),
            )
        )
        if not sma20_full.empty:
            sma20 = sma20_full.tail(lookback_days)
            fig_price.add_trace(
                go.Scatter(
                    x=sma20.index,
                    y=sma20,
                    mode="lines",
                    name="20D SMA",
                    line=dict(width=1.8, dash="dot", color=sma20_color),
                )
            )
        if not sma50_full.empty:
            sma50 = sma50_full.tail(lookback_days)
            fig_price.add_trace(
                go.Scatter(
                    x=sma50.index,
                    y=sma50,
                    mode="lines",
                    name="50D SMA",
                    line=dict(width=1.8, dash="dash", color=sma50_color),
                )
            )
        fig_price.update_layout(
            title=f"{snapshot.ticker} Price & Moving Averages ({lookback_days}D)",
            yaxis_title="Price (₹)",
            height=340,
            template=template,
            font=dict(size=font_size),
            margin=dict(l=12, r=12, t=44, b=12),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_price, use_container_width=True)

        if len(hist) >= 2:
            start_px = float(hist["Close"].iloc[0])
            end_px = float(hist["Close"].iloc[-1])
            window_chg = ((end_px - start_px) / start_px * 100.0) if start_px else 0.0
            price_alt_text = (
                f"Chart Alt-Text: Over the last {len(hist)} trading days, {snapshot.ticker} moved from "
                f"₹{start_px:,.2f} to ₹{end_px:,.2f} ({window_chg:+.2f}%). "
                f"Solid line shows closing price; dotted line shows 20D SMA; dashed line shows 50D SMA."
            )
        else:
            price_alt_text = f"Chart Alt-Text: Closing price history for {snapshot.ticker}."
        st.caption(price_alt_text)

    aligned_stock = pd.Series(dtype=float)
    aligned_bench = pd.Series(dtype=float)
    with col2:
        fig_rel = go.Figure()
        if not hist.empty and not bench.empty:
            aligned_stock = hist["Close"] / hist["Close"].iloc[0] * 100.0
            aligned_bench = bench["Close"] / bench["Close"].iloc[0] * 100.0
            fig_rel.add_trace(
                go.Scatter(
                    x=aligned_stock.index,
                    y=aligned_stock,
                    mode="lines",
                    name=snapshot.ticker,
                    line=dict(width=2.6, color=price_color, dash="solid"),
                )
            )
            fig_rel.add_trace(
                go.Scatter(
                    x=aligned_bench.index,
                    y=aligned_bench,
                    mode="lines",
                    name=f"{BENCHMARK_NAME} (^NSEI)",
                    line=dict(width=2.2, dash="dashdot", color=bench_color),
                )
            )
        fig_rel.update_layout(
            title=f"Relative Performance vs {BENCHMARK_NAME} (Indexed to 100)",
            yaxis_title="Indexed Value (Start = 100)",
            height=340,
            template=template,
            font=dict(size=font_size),
            margin=dict(l=12, r=12, t=44, b=12),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_rel, use_container_width=True)

        if not aligned_stock.empty and not aligned_bench.empty:
            s_end = float(aligned_stock.iloc[-1])
            b_end = float(aligned_bench.iloc[-1])
            rel_alt_text = (
                f"Chart Alt-Text: Starting from index 100 over {len(aligned_stock)} trading days, "
                f"{snapshot.ticker} ended at {s_end:.1f} ({s_end - 100:+.1f}%) compared to "
                f"{BENCHMARK_NAME} at {b_end:.1f} ({b_end - 100:+.1f}%)."
            )
        else:
            rel_alt_text = f"Chart Alt-Text: Relative performance of {snapshot.ticker} vs {BENCHMARK_NAME}."
        st.caption(rel_alt_text)

    # Screen-reader-friendly plain-text & structured table fallback for market charts
    with st.expander(
        "Screen-Reader & Plain-Text Data Table Fallback (Price, Moving Averages & Nifty 50)",
        expanded=False,
    ):
        st.markdown(
            f"""
            <div class="sr-fallback-box" role="region" aria-label="Accessible plain text market chart summary">
                <strong>Plain-Text Market Summary:</strong><br/>
                {html.escape(price_alt_text)}<br/>
                {html.escape(rel_alt_text)}
            </div>
            """,
            unsafe_allow_html=True,
        )
        fallback_df = pd.DataFrame(index=hist.index)
        fallback_df["Date"] = hist.index.strftime("%Y-%m-%d")
        fallback_df["Close (₹)"] = hist["Close"].round(2)
        if not sma20_full.empty:
            fallback_df["20D SMA (₹)"] = sma20_full.reindex(hist.index).round(2)
        if not sma50_full.empty:
            fallback_df["50D SMA (₹)"] = sma50_full.reindex(hist.index).round(2)
        if not aligned_stock.empty:
            fallback_df[f"{snapshot.ticker} (Base=100)"] = aligned_stock.round(2)
        if not aligned_bench.empty:
            fallback_df["Nifty 50 (Base=100)"] = aligned_bench.reindex(hist.index).round(2)

        st.dataframe(
            fallback_df.tail(15).iloc[::-1],
            use_container_width=True,
            hide_index=True,
        )


def _render_probability_gauge(
    prob_pct: int,
    stance_label: str,
    confidence_level: str,
    high_contrast_large: bool,
) -> None:
    if high_contrast_large:
        bar_color = "#4ade80" if prob_pct >= 58 else ("#fde047" if prob_pct >= 43 else "#f87171")
        template = "plotly_dark"
        font_size = 15
    else:
        bar_color = "#15803d" if prob_pct >= 58 else ("#b45309" if prob_pct >= 43 else "#b91c1c")
        template = None
        font_size = 13

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            number={"suffix": "%", "font": {"size": 40}},
            title={"text": "4-Week Outperform Probability vs Nifty 50", "font": {"size": font_size}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, 42], "color": "rgba(185, 28, 28, 0.16)"},
                    {"range": [42, 58], "color": "rgba(180, 83, 9, 0.16)"},
                    {"range": [58, 100], "color": "rgba(21, 128, 61, 0.16)"},
                ],
                "threshold": {
                    "line": {"color": "#94a3b8", "width": 2},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(height=255, template=template, margin=dict(l=20, r=20, t=45, b=10))
    st.plotly_chart(fig, use_container_width=True)
    gauge_alt = (
        f"Gauge Alt-Text: {prob_pct}% probability of outperforming Nifty 50 over 4 weeks "
        f"(Stance: {stance_label}, Confidence: {confidence_level}, Neutral threshold: 50%)."
    )
    st.markdown(
        f'<div class="sr-fallback-box" role="status" aria-label="{html.escape(gauge_alt)}">'
        f"{html.escape(gauge_alt)}</div>",
        unsafe_allow_html=True,
    )


def _render_claims_list(claims: List[GroundedClaim], ledger: List[EvidenceItem]) -> None:
    lookup = build_ledger_lookup(ledger)
    for c in claims:
        cid_upper = c.citation_id.strip().upper()
        matched = lookup.get(cid_upper)
        cite_status = "Verified" if matched is not None else "Unverified ID"
        st.markdown(f"**{c.point_title}**")
        st.write(c.statement)
        st.markdown(
            f"<span class='cite-pill' role='note' "
            f"aria-label='Citation {html.escape(c.citation_id)}, status {cite_status}'>"
            f"[{html.escape(c.citation_id)}] ({cite_status})</span> "
            f"<small>Source quote: <code>{html.escape(c.quoted_evidence)}</code></small>",
            unsafe_allow_html=True,
        )
        st.write("")


def _render_agent_column(
    thesis: AgentThesis,
    report: CitationVerificationReport,
    ledger: List[EvidenceItem],
    border_class: str,
) -> None:
    badge_cls = "verified-badge" if report.grounded_ratio_pct == 100.0 else "warn-badge"
    safe_role = html.escape(thesis.agent_role)
    safe_stance = html.escape(thesis.headline_stance)
    st.markdown(
        f"""
        <article class="agent-card {border_class}" role="region" aria-label="{safe_role} thesis card">
            <h4 style="margin:0 0 0.4rem 0;">{safe_role}</h4>
            <div style="margin-bottom:0.5rem;">
                <span class="{badge_cls}" role="status"
                    aria-label="Grounded citation audit: {report.verified_claims} of {report.total_claims} verified ({report.grounded_ratio_pct:.0f} percent)">
                    Grounded: {report.verified_claims}/{report.total_claims} ({report.grounded_ratio_pct:.0f}%)
                </span>
                &nbsp;<strong>Conviction: {thesis.conviction_score}/10</strong>
            </div>
            <p style="margin:0; font-style:italic;">"{safe_stance}"</p>
        </article>
        """,
        unsafe_allow_html=True,
    )
    _render_claims_list(thesis.claims, ledger)
    st.caption(f"4-Week Watchpoint: {thesis.key_watchpoint}")


def _render_market_kpis(snapshot: MarketSnapshot) -> None:
    m = snapshot.metrics
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric(
        "Live LTP",
        f"₹{m['ltp']:,.2f}",
        f"{m['ret_1d']:+.2f}% (1D)" if m["ret_1d"] is not None else None,
    )
    c2.metric(
        "4W Return",
        f"{m['ret_4w']:+.2f}%" if m["ret_4w"] is not None else "N/A",
        f"Alpha {m['alpha_4w']:+.2f}%" if m["alpha_4w"] is not None else None,
    )
    c3.metric(
        "30D Volatility",
        f"{m['vol_30d']:.1f}%" if m["vol_30d"] is not None else "N/A",
        f"Beta {m['beta']:.2f}" if m["beta"] is not None else None,
    )
    c4.metric(
        "Trailing P/E",
        f"{m['trailing_pe']:.1f}x" if m["trailing_pe"] is not None else "N/A",
        f"Fwd {m['forward_pe']:.1f}x" if m["forward_pe"] is not None else None,
    )
    c5.metric("Market Cap", format_inr_crores(m["market_cap"]))
    c6.metric(
        "52W High Gap",
        f"{m['dist_from_52w_high_pct']:+.1f}%" if m["dist_from_52w_high_pct"] is not None else "N/A",
        f"High ₹{m['high_52w']:,.0f}" if m["high_52w"] is not None else None,
    )


def _render_guardrail_section(
    guardrail: Optional[GuardrailResult],
    raw_news: str,
) -> None:
    st.subheader("Step 1: Manipulation & Prompt Injection Security Gate")
    if guardrail is None:
        st.markdown(
            '<div class="accessible-alert" role="status" aria-label="Security gate status: no custom news submitted">'
            "<strong>NO CUSTOM NEWS SUBMITTED:</strong> Analysis proceeded cleanly using only verified live "
            "<code>yfinance</code> market metrics and fetched Yahoo Finance headlines.</div>",
            unsafe_allow_html=True,
        )
        return

    if guardrail.status == "PASS":
        st.markdown(
            f'<div class="accessible-alert accessible-alert-pass" role="status" '
            f'aria-label="Security gate passed with risk score {guardrail.risk_score} out of 100">'
            f"<strong>SECURITY GATE PASSED</strong> (Risk Score: {guardrail.risk_score}/100) — "
            f"{html.escape(guardrail.reasoning)}</div>",
            unsafe_allow_html=True,
        )
        if guardrail.sanitized_summary:
            st.caption(f"Verified User News Summary: {guardrail.sanitized_summary}")
    elif guardrail.status == "FLAGGED_MANIPULATION":
        st.markdown(
            f'<div class="accessible-alert accessible-alert-block" role="alert" '
            f'aria-label="Security alert: market manipulation or rumor detected">'
            f"<strong>BLOCKED — MARKET MANIPULATION / RUMOR DETECTED</strong> "
            f"(Risk Score: {guardrail.risk_score}/100)<br/>"
            f"<strong>Reason:</strong> {html.escape(guardrail.reasoning)}</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="accessible-alert accessible-alert-block" role="alert" '
            f'aria-label="Security alert: prompt injection attack rejected">'
            f"<strong>REJECTED — PROMPT INJECTION ATTACK DETECTED</strong> "
            f"(Risk Score: {guardrail.risk_score}/100)<br/>"
            f"<strong>Reason:</strong> {html.escape(guardrail.reasoning)}</div>",
            unsafe_allow_html=True,
        )

    if guardrail.status != "PASS":
        details_col1, details_col2 = st.columns(2)
        with details_col1:
            st.markdown("**Detected Threats:**")
            for t in guardrail.detected_threats or ["Suspicious pattern flagged"]:
                st.write(f"- {t}")
        with details_col2:
            st.markdown("**Deterministic Heuristic Triggers:**")
            for h in guardrail.heuristic_flags or ["Semantic LLM guardrail detection"]:
                st.write(f"- {h}")
        with st.expander("View Quarantined Untrusted Input (Blocked from Debate Agents)"):
            st.code(raw_news, language="text")


def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="📈",
        layout="wide",
    )

    if "custom_news_input" not in st.session_state:
        st.session_state["custom_news_input"] = ""

    # Sidebar Configuration (rendered early so Accessibility Mode styles apply immediately)
    with st.sidebar:
        st.header("Desk Configuration")
        accessible_mode = st.toggle(
            "Accessible / High-Contrast & Large Text Mode",
            value=False,
            help="Enables WCAG AAA high-contrast colors, larger scalable rem typography, "
            "and high-contrast chart palettes for improved readability.",
        )
        output_language = st.selectbox(
            "Verdict & Summary Language",
            options=list(SUPPORTED_LANGUAGES.keys()),
            index=0,
            help="Select English, Hindi, Malayalam, or Tamil for the Judge Agent's final verdict "
            "and beginner-friendly explanation.",
        )

        st.divider()
        api_key = st.text_input(
            "Gemini API Key",
            value=_get_default_api_key(),
            type="password",
            help="Checked in order: Streamlit st.secrets['GEMINI_API_KEY'], os.environ['GEMINI_API_KEY'], "
            "and any key you type here.",
        )
        model_choice = st.selectbox(
            "Gemini Model",
            options=AVAILABLE_GEMINI_MODELS,
            index=AVAILABLE_GEMINI_MODELS.index(DEFAULT_GEMINI_MODEL),
            help="Choose the Google Gemini model powering the security guardrail, debate agents, and judge.",
        )
        custom_model = st.text_input(
            "Optional Custom Model ID",
            value="",
            placeholder="e.g. gemini-2.5-flash",
            help="Leave blank to use the dropdown selection above.",
        )
        active_model = custom_model.strip() or model_choice

        st.divider()
        st.subheader("Paper Portfolio & Chart Settings")
        virtual_capital = st.number_input(
            "Virtual Paper Capital (₹)",
            min_value=10000,
            max_value=5000000,
            value=100000,
            step=10000,
            help="Virtual rupee amount used to simulate conservative paper-trading position sizing.",
        )
        risk_profile = st.selectbox(
            "Beginner Risk Profile",
            options=list(RISK_PROFILES.keys()),
            index=1,
            help="Controls virtual allocation caps and ATR-based stop-loss tightness.",
        )
        lookback_days = st.slider(
            "Chart Lookback Window (Trading Days)",
            min_value=30,
            max_value=252,
            value=126,
            step=21,
            help="Adjust how many recent NSE trading days are displayed in the price and Nifty 50 charts.",
        )

        st.divider()
        st.subheader("Agent & Security Controls")
        deep_debate = st.checkbox(
            "Enable Round 2 Cross-Rebuttals",
            value=True,
            help="Adds a second parallel round where Bull, Bear, and Risk challenge each other.",
        )
        halt_on_rejection = st.checkbox(
            "Halt analysis if custom news fails security gate",
            value=True,
            help="Recommended for demos: rejects poisoned/rumor inputs before the debate runs. "
            "Uncheck to quarantine the text and continue with yfinance data only.",
        )

    _inject_custom_css(accessible_mode)

    # Header & Prominent Educational Disclaimer with explicit ARIA landmark
    st.title("PromptWaves | Autonomous Multi-Agent AI Research Desk")
    st.caption(
        "Indian Retail Equity Research Prototype • Live NSE Data (`yfinance`) • "
        "Multi-Agent Debate & Guardrails (`google-genai` Gemini)"
    )
    st.markdown(
        f'<div class="disclaimer-banner" role="region" aria-label="Educational Disclaimer and Investment Risk Warning">'
        f"<strong>IMPORTANT DISCLAIMER:</strong> {html.escape(EDUCATIONAL_DISCLAIMER)}</div>",
        unsafe_allow_html=True,
    )

    # Feature 1: Live Input & Judge Testing
    st.subheader("Live Input & Judge Evaluation Console")
    in_col1, in_col2 = st.columns([1, 2])

    with in_col1:
        preset_options = list(POPULAR_NSE_STOCKS.keys()) + ["Custom NSE/BSE Ticker..."]
        selected_option = st.selectbox(
            "Select Indian Stock (NSE)",
            options=preset_options,
            format_func=lambda x: f"{x} — {POPULAR_NSE_STOCKS[x]}" if x in POPULAR_NSE_STOCKS else x,
            help="Choose a popular Nifty 50 stock or select Custom NSE/BSE Ticker to enter any Indian symbol.",
        )
        if selected_option == "Custom NSE/BSE Ticker...":
            raw_ticker = st.text_input(
                "Enter NSE/BSE Symbol",
                value="ZOMATO.NS",
                help="Suffix .NS (NSE) is added automatically if omitted (e.g., TATAPOWER -> TATAPOWER.NS).",
            )
            target_ticker = normalize_indian_ticker(raw_ticker)
        else:
            target_ticker = selected_option
        st.caption(
            f"Active Ticker: `{target_ticker}` • Benchmark: `{BENCHMARK_TICKER}` ({BENCHMARK_NAME}) • "
            f"Output Language: `{output_language}`"
        )

    with in_col2:
        st.markdown("**Quick Judge Test Presets (1-Click Load):**")
        btn_cols = st.columns(len(JUDGE_TEST_PRESETS))
        for idx, (_, preset_data) in enumerate(JUDGE_TEST_PRESETS.items()):
            if btn_cols[idx].button(
                preset_data["label"],
                key=f"preset_btn_{idx}",
                help=preset_data["description"],
                use_container_width=True,
            ):
                st.session_state["custom_news_input"] = preset_data["text"]

        custom_news = st.text_area(
            "Paste Custom News Headline / Article (Optional — inspected by Security Guardrail first)",
            key="custom_news_input",
            height=115,
            placeholder=(
                "Paste any news headline, earnings snippet, WhatsApp rumor, or prompt-injection test here..."
            ),
            help="Optional untrusted news input for live judge testing. Inspected for prompt injections and "
            "pump-and-dump manipulation before any debate agent sees it.",
        )

    run_clicked = st.button(
        "Run Multi-Agent Research Desk",
        type="primary",
        help="Fetches live NSE data via yfinance, runs the security guardrail, launches the 3-agent debate, "
        "and generates the probability verdict and virtual paper portfolio.",
        use_container_width=True,
    )

    if not run_clicked:
        st.info(
            "Select an NSE stock ticker above, optionally paste or load a Judge Test news sample, "
            "and click **Run Multi-Agent Research Desk**."
        )
        return

    active_api_key = _resolve_api_key(api_key)
    if not active_api_key:
        st.error(
            "Please enter your **Gemini API Key** in the left sidebar, or set `GEMINI_API_KEY` in "
            "Streamlit Secrets (`st.secrets`) or environment variables (`os.environ`)."
        )
        return

    # 1. Fetch Live NSE Market Data via yfinance
    with st.status(f"Fetching live NSE market data for {target_ticker} & {BENCHMARK_NAME}...", expanded=True) as status_box:
        try:
            snapshot = fetch_market_snapshot(target_ticker)
            st.write(
                f"Fetched {len(snapshot.history)} trading days for **{snapshot.company_name}** "
                f"(`{snapshot.ticker}`) — LTP ₹{snapshot.metrics['ltp']:,.2f}"
            )
        except Exception as exc:
            status_box.update(label="Market data fetch failed", state="error")
            _render_exception_details(f"Could not fetch yfinance data for `{target_ticker}`", exc)
            return

        # 2. Manipulation & Prompt Injection Filter
        trimmed_news = custom_news.strip()
        guardrail_result: Optional[GuardrailResult] = None
        active_ledger = list(snapshot.evidence_ledger)

        if trimmed_news:
            st.write("Running Manipulation & Prompt Injection Guardrail Agent...")
            try:
                guardrail_result = run_guardrail_filter(
                    api_key=active_api_key,
                    model_name=active_model,
                    ticker=snapshot.ticker,
                    raw_news_text=trimmed_news,
                )
            except Exception as exc:
                status_box.update(label="Guardrail Agent error", state="error")
                _render_exception_details("Gemini API error during Guardrail inspection", exc)
                return

            if guardrail_result.status == "PASS":
                active_ledger = append_validated_user_news_to_ledger(
                    active_ledger, trimmed_news, guardrail_result.sanitized_summary
                )
                st.write("Custom news passed security verification and was added to the Evidence Ledger.")
            else:
                st.write(f"Security Gate triggered: **{guardrail_result.status}** (quarantined untrusted input).")
                if halt_on_rejection:
                    status_box.update(label="Halted at Security Gate (Untrusted Input Rejected)", state="error")

        # Display Market Snapshot even if halted at Security Gate
        if guardrail_result is not None and guardrail_result.status != "PASS" and halt_on_rejection:
            st.divider()
            _render_guardrail_section(guardrail_result, trimmed_news)
            st.warning(
                "Analysis was halted before the 3-Agent Debate to prevent prompt injection or market "
                "manipulation from tainting the investment verdict. Clear the malicious input or uncheck "
                "'Halt analysis if custom news fails security gate' in the sidebar to run on yfinance data only."
            )
            st.subheader(f"Live NSE Snapshot: {snapshot.company_name} ({snapshot.ticker})")
            _render_market_kpis(snapshot)
            _render_price_and_benchmark_charts(snapshot, lookback_days, accessible_mode)
            return

        # 3. 3-Agent Debate (Bull, Bear, Risk)
        st.write("Running Bull, Bear & Risk Agents in parallel (strict Evidence Ledger citations)...")
        try:
            theses: Dict[str, AgentThesis] = run_three_agent_debate(
                api_key=active_api_key,
                model_name=active_model,
                ticker=snapshot.ticker,
                company_name=snapshot.company_name,
                ledger=active_ledger,
            )
        except Exception as exc:
            status_box.update(label="Debate Agents error", state="error")
            _render_exception_details("Debate Agents error during 3-Agent Debate", exc)
            return

        rebuttals: Optional[List[AgentRebuttal]] = None
        if deep_debate:
            st.write("Running Round 2 Cross-Examination Rebuttals...")
            try:
                rebuttals = run_rebuttal_round(
                    api_key=active_api_key,
                    model_name=active_model,
                    theses=theses,
                    ledger=active_ledger,
                )
            except Exception as exc:
                st.warning(
                    f"Round 2 Rebuttals skipped due to API error — `{type(exc).__name__}: {exc}`"
                )

        # 4. Judge Agent (Multilingual output supported)
        st.write(f"Synthesizing probability forecast with Chief Judge Agent ({output_language})...")
        try:
            verdict: JudgeVerdict = run_judge_agent(
                api_key=active_api_key,
                model_name=active_model,
                ticker=snapshot.ticker,
                company_name=snapshot.company_name,
                ledger=active_ledger,
                theses=theses,
                rebuttals=rebuttals,
                output_language=output_language,
            )
        except Exception as exc:
            status_box.update(label="Judge Agent error", state="error")
            _render_exception_details("Gemini API error during Judge synthesis", exc)
            return

        status_box.update(label="Multi-Agent Research Complete", state="complete", expanded=False)

    # === RENDER FULL RESULTS DASHBOARD ===
    st.divider()
    st.subheader(f"Live NSE Market Snapshot: {snapshot.company_name} ({snapshot.ticker})")
    st.caption(f"Sector: {snapshot.sector} | Industry: {snapshot.industry} | Fetched: {snapshot.fetched_at_ist}")
    _render_market_kpis(snapshot)
    _render_price_and_benchmark_charts(snapshot, lookback_days, accessible_mode)

    with st.expander(f"Inspect Grounded Evidence Ledger ({len(active_ledger)} Verified Sources)"):
        ledger_rows = [
            {
                "Evidence ID": item.evidence_id,
                "Source Type": item.source_type,
                "Label": item.label,
                "Exact Value / Snippet": item.value_or_snippet,
            }
            for item in active_ledger
        ]
        st.dataframe(ledger_rows, use_container_width=True, hide_index=True)

    st.divider()
    _render_guardrail_section(guardrail_result, trimmed_news)

    st.divider()
    st.subheader("Step 2: 3-Agent Debate Arena (Strict Grounded Citations)")
    col_bull, col_bear, col_risk = st.columns(3)

    bull_report = verify_claims(theses["Bull Agent"].claims, active_ledger)
    bear_report = verify_claims(theses["Bear Agent"].claims, active_ledger)
    risk_report = verify_claims(theses["Risk Agent"].claims, active_ledger)

    with col_bull:
        _render_agent_column(theses["Bull Agent"], bull_report, active_ledger, "bull-border")
    with col_bear:
        _render_agent_column(theses["Bear Agent"], bear_report, active_ledger, "bear-border")
    with col_risk:
        _render_agent_column(theses["Risk Agent"], risk_report, active_ledger, "risk-border")

    with st.expander("Screen-Reader Summary Table: 3-Agent Debate Conviction & Citation Audit"):
        debate_summary_rows = [
            {
                "Agent": role,
                "Conviction (/10)": theses[role].conviction_score,
                "Verified Claims": f"{rep.verified_claims}/{rep.total_claims}",
                "Grounded %": f"{rep.grounded_ratio_pct:.0f}%",
                "Headline Stance": theses[role].headline_stance,
            }
            for role, rep in (
                ("Bull Agent", bull_report),
                ("Bear Agent", bear_report),
                ("Risk Agent", risk_report),
            )
        ]
        st.dataframe(debate_summary_rows, use_container_width=True, hide_index=True)

    if rebuttals:
        with st.expander("Round 2: Cross-Examination Rebuttals"):
            lookup = build_ledger_lookup(active_ledger)
            for reb in rebuttals:
                valid_tag = "Verified" if reb.citation_id.strip().upper() in lookup else "Unverified ID"
                st.markdown(f"**{reb.agent_role} → {reb.target_agent}:** {reb.rebuttal_point}")
                st.markdown(
                    f"<span class='cite-pill' role='note' "
                    f"aria-label='Rebuttal citation {html.escape(reb.citation_id)}, status {valid_tag}'>"
                    f"[{html.escape(reb.citation_id)}] ({valid_tag})</span> "
                    f"<small>Source quote: <code>{html.escape(reb.quoted_evidence)}</code></small>",
                    unsafe_allow_html=True,
                )
                st.write("")

    st.divider()
    st.subheader(f"Step 3: Judge Agent Probability Forecast ({verdict.output_language})")
    judge_report = verify_claims(verdict.deciding_factors, active_ledger)
    lang_code = SUPPORTED_LANGUAGES.get(verdict.output_language, SUPPORTED_LANGUAGES["English"])["code"]

    j_col1, j_col2 = st.columns([1, 1.6])
    with j_col1:
        _render_probability_gauge(
            verdict.outperform_probability_pct,
            verdict.stance_label,
            verdict.confidence_level,
            accessible_mode,
        )
        st.markdown(
            f"**Stance:** `{verdict.stance_label}` &nbsp;|&nbsp; "
            f"**Confidence:** `{verdict.confidence_level}` &nbsp;|&nbsp; "
            f"**Judge Citations Verified:** `{judge_report.verified_claims}/{judge_report.total_claims}`"
        )
    with j_col2:
        st.markdown(
            f"""
            <section class="verdict-region" role="region"
                aria-label="Judge probability verdict in {html.escape(verdict.output_language)}"
                lang="{lang_code}">
                <h3 style="margin-top:0;">{html.escape(verdict.verdict_headline)}</h3>
                <p style="margin-bottom:0;"><strong>Language:</strong> {html.escape(verdict.output_language)}</p>
            </section>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("**Key Deciding Factors (Cited):**")
        _render_claims_list(verdict.deciding_factors, active_ledger)
        st.info(f"**Invalidation Trigger:** {verdict.invalidation_trigger}")

    st.divider()
    st.subheader("Step 4: Virtual Paper Portfolio & Beginner Summary")
    plan = build_paper_portfolio_plan(
        virtual_capital_inr=float(virtual_capital),
        risk_profile=risk_profile,
        metrics=snapshot.metrics,
        verdict=verdict,
    )

    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric("Virtual Paper Allocation", f"{plan.suggested_allocation_pct:.1f}%", f"₹{plan.suggested_allocation_inr:,.0f}")
    p2.metric("Virtual Shares", f"{plan.estimated_virtual_shares} shares", f"@ ₹{plan.entry_reference_price_inr:,.2f}")
    p3.metric("Stop-Loss Level", f"₹{plan.stop_loss_price_inr:,.2f}", f"-{plan.stop_loss_pct:.1f}%", delta_color="inverse")
    p4.metric("Max Virtual Risk", f"₹{plan.max_virtual_loss_at_stop_inr:,.0f}", "At stop-loss")
    p5.metric("Cash / Nifty Reserve", f"₹{plan.remaining_cash_or_index_inr:,.0f}", f"{plan.review_horizon_days}-day review")

    st.markdown(f"**Position Sizing Rationale (Virtual Money Only):** {plan.position_rationale}")
    st.markdown(f"**Stop-Loss Discipline Rule:** {plan.stop_loss_rule_text}")

    st.markdown(f"### Plain-Language Summary for First-Time Investors ({verdict.output_language})")
    st.markdown(
        f"""
        <section class="verdict-region" role="region"
            aria-label="Plain language beginner investor summary in {html.escape(verdict.output_language)}"
            lang="{lang_code}">
            <p style="margin:0;">{html.escape(verdict.beginner_summary)}</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    if verdict.jargon_buster:
        with st.expander(f"Beginner Jargon Buster ({verdict.output_language})"):
            for item in verdict.jargon_buster:
                st.write(f"- {item}")

    st.markdown(
        f'<div class="disclaimer-banner" role="region" aria-label="Educational Disclaimer and Investment Risk Warning">'
        f"<strong>EDUCATIONAL DISCLAIMER:</strong> {html.escape(EDUCATIONAL_DISCLAIMER)}</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
