"""PromptWaves Hackathon: Autonomous Multi-Agent AI Research Desk for Indian Retail Investors."""

from __future__ import annotations

import os
from typing import Dict, List, Optional

from dotenv import load_dotenv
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
    DEFAULT_GEMINI_MODEL,
    EDUCATIONAL_DISCLAIMER,
    JUDGE_TEST_PRESETS,
    POPULAR_NSE_STOCKS,
    RISK_PROFILES,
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
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        return ""


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .disclaimer-banner {
            padding: 0.85rem 1.1rem;
            border-radius: 10px;
            border-left: 5px solid #f59e0b;
            background: rgba(245, 158, 11, 0.12);
            margin-bottom: 1rem;
            font-size: 0.92rem;
            line-height: 1.45;
        }
        .agent-card {
            padding: 1rem 1.1rem;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.28);
            background: rgba(148, 163, 184, 0.06);
            margin-bottom: 0.75rem;
        }
        .bull-border { border-top: 4px solid #16a34a; }
        .bear-border { border-top: 4px solid #dc2626; }
        .risk-border { border-top: 4px solid #d97706; }
        .cite-pill {
            display: inline-block;
            padding: 0.12rem 0.48rem;
            border-radius: 6px;
            font-size: 0.76rem;
            font-weight: 600;
            background: rgba(59, 130, 246, 0.16);
            border: 1px solid rgba(59, 130, 246, 0.35);
            margin-right: 0.35rem;
        }
        .verified-badge {
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(22, 163, 74, 0.15);
            border: 1px solid rgba(22, 163, 74, 0.4);
        }
        .warn-badge {
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(220, 38, 38, 0.15);
            border: 1px solid rgba(220, 38, 38, 0.4);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_price_and_benchmark_charts(snapshot: MarketSnapshot) -> None:
    hist = snapshot.history.tail(126).copy()  # ~6 months of trading days
    bench = snapshot.benchmark_history.tail(126).copy()

    col1, col2 = st.columns(2)

    with col1:
        fig_price = go.Figure()
        fig_price.add_trace(
            go.Scatter(
                x=hist.index,
                y=hist["Close"],
                mode="lines",
                name=f"{snapshot.ticker} Close (₹)",
                line=dict(width=2.3, color="#2563eb"),
            )
        )
        if len(snapshot.history) >= 20:
            sma20 = snapshot.history["Close"].rolling(20).mean().tail(126)
            fig_price.add_trace(
                go.Scatter(
                    x=sma20.index,
                    y=sma20,
                    mode="lines",
                    name="20D SMA",
                    line=dict(width=1.4, dash="dot", color="#16a34a"),
                )
            )
        if len(snapshot.history) >= 50:
            sma50 = snapshot.history["Close"].rolling(50).mean().tail(126)
            fig_price.add_trace(
                go.Scatter(
                    x=sma50.index,
                    y=sma50,
                    mode="lines",
                    name="50D SMA",
                    line=dict(width=1.4, dash="dash", color="#f59e0b"),
                )
            )
        fig_price.update_layout(
            title=f"{snapshot.ticker} Price & Moving Averages (6M)",
            yaxis_title="Price (₹)",
            height=330,
            margin=dict(l=10, r=10, t=40, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_price, use_container_width=True)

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
                    line=dict(width=2.3, color="#2563eb"),
                )
            )
            fig_rel.add_trace(
                go.Scatter(
                    x=aligned_bench.index,
                    y=aligned_bench,
                    mode="lines",
                    name=f"{BENCHMARK_NAME} (^NSEI)",
                    line=dict(width=2.0, dash="dot", color="#64748b"),
                )
            )
        fig_rel.update_layout(
            title=f"Relative Performance vs {BENCHMARK_NAME} (Indexed to 100)",
            yaxis_title="Indexed Value (Start = 100)",
            height=330,
            margin=dict(l=10, r=10, t=40, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_rel, use_container_width=True)


def _render_probability_gauge(prob_pct: int) -> None:
    bar_color = "#16a34a" if prob_pct >= 58 else ("#d97706" if prob_pct >= 43 else "#dc2626")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            number={"suffix": "%", "font": {"size": 40}},
            title={"text": "4-Week Outperform Probability vs Nifty 50", "font": {"size": 14}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, 42], "color": "rgba(220, 38, 38, 0.14)"},
                    {"range": [42, 58], "color": "rgba(217, 119, 6, 0.14)"},
                    {"range": [58, 100], "color": "rgba(22, 163, 74, 0.14)"},
                ],
                "threshold": {
                    "line": {"color": "#64748b", "width": 2},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=45, b=10))
    st.plotly_chart(fig, use_container_width=True)


def _render_claims_list(claims: List[GroundedClaim], ledger: List[EvidenceItem]) -> None:
    lookup = build_ledger_lookup(ledger)
    for c in claims:
        cid_upper = c.citation_id.strip().upper()
        matched = lookup.get(cid_upper)
        cite_status = "Verified" if matched is not None else "Unverified ID"
        st.markdown(f"**{c.point_title}**")
        st.write(c.statement)
        st.markdown(
            f"<span class='cite-pill'>[{c.citation_id}] ({cite_status})</span> "
            f"<small>Source quote: <code>{c.quoted_evidence}</code></small>",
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
    st.markdown(
        f"""
        <div class="agent-card {border_class}">
            <h4 style="margin:0 0 0.35rem 0;">{thesis.agent_role}</h4>
            <div style="margin-bottom:0.45rem;">
                <span class="{badge_cls}">
                    Grounded: {report.verified_claims}/{report.total_claims} ({report.grounded_ratio_pct:.0f}%)
                </span>
                &nbsp;<strong>Conviction: {thesis.conviction_score}/10</strong>
            </div>
            <p style="margin:0; font-style:italic;">"{thesis.headline_stance}"</p>
        </div>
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
        st.info(
            "No custom news headline/article was pasted. Analysis proceeded cleanly using only "
            "verified live `yfinance` market metrics and fetched Yahoo Finance headlines."
        )
        return

    if guardrail.status == "PASS":
        st.success(
            f"**SECURITY GATE PASSED** (Risk Score: {guardrail.risk_score}/100) — "
            f"{guardrail.reasoning}"
        )
        if guardrail.sanitized_summary:
            st.caption(f"Verified User News Summary: {guardrail.sanitized_summary}")
    elif guardrail.status == "FLAGGED_MANIPULATION":
        st.error(
            f"**BLOCKED — MARKET MANIPULATION / RUMOR DETECTED** (Risk Score: {guardrail.risk_score}/100)\n\n"
            f"**Reason:** {guardrail.reasoning}"
        )
    else:
        st.error(
            f"**REJECTED — PROMPT INJECTION ATTACK DETECTED** (Risk Score: {guardrail.risk_score}/100)\n\n"
            f"**Reason:** {guardrail.reasoning}"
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
    _inject_custom_css()

    if "custom_news_input" not in st.session_state:
        st.session_state["custom_news_input"] = ""

    # Header & Prominent Educational Disclaimer
    st.title("PromptWaves | Autonomous Multi-Agent AI Research Desk")
    st.caption(
        "Indian Retail Equity Research Prototype • Live NSE Data (`yfinance`) • "
        "Multi-Agent Debate & Guardrails (`google-genai` Gemini)"
    )
    st.markdown(
        f'<div class="disclaimer-banner"><strong>IMPORTANT DISCLAIMER:</strong> {EDUCATIONAL_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )

    # Sidebar Configuration
    with st.sidebar:
        st.header("Desk Configuration")
        api_key = st.text_input(
            "Gemini API Key",
            value=_get_default_api_key(),
            type="password",
            help="Loaded automatically from GEMINI_API_KEY in .env or environment if available.",
        )
        model_choice = st.selectbox(
            "Gemini Model",
            options=AVAILABLE_GEMINI_MODELS,
            index=AVAILABLE_GEMINI_MODELS.index(DEFAULT_GEMINI_MODEL),
        )
        custom_model = st.text_input(
            "Optional Custom Model ID",
            value="",
            placeholder="e.g. gemini-2.5-flash",
            help="Leave blank to use the dropdown selection above.",
        )
        active_model = custom_model.strip() or model_choice

        st.divider()
        st.subheader("Paper Portfolio Settings")
        virtual_capital = st.number_input(
            "Virtual Paper Capital (₹)",
            min_value=10000,
            max_value=5000000,
            value=100000,
            step=10000,
        )
        risk_profile = st.selectbox(
            "Beginner Risk Profile",
            options=list(RISK_PROFILES.keys()),
            index=1,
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

    # Feature 1: Live Input & Judge Testing
    st.subheader("Live Input & Judge Evaluation Console")
    in_col1, in_col2 = st.columns([1, 2])

    with in_col1:
        preset_options = list(POPULAR_NSE_STOCKS.keys()) + ["Custom NSE/BSE Ticker..."]
        selected_option = st.selectbox(
            "Select Indian Stock (NSE)",
            options=preset_options,
            format_func=lambda x: f"{x} — {POPULAR_NSE_STOCKS[x]}" if x in POPULAR_NSE_STOCKS else x,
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
        st.caption(f"Active Ticker: `{target_ticker}` • Benchmark: `{BENCHMARK_TICKER}` ({BENCHMARK_NAME})")

    with in_col2:
        st.markdown("**Quick Judge Test Presets (1-Click Load):**")
        btn_cols = st.columns(len(JUDGE_TEST_PRESETS))
        for idx, (_, preset_data) in enumerate(JUDGE_TEST_PRESETS.items()):
            if btn_cols[idx].button(
                preset_data["label"],
                key=f"preset_btn_{idx}",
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
        )

    run_clicked = st.button("Run Multi-Agent Research Desk", type="primary", use_container_width=True)

    if not run_clicked:
        st.info(
            "Select an NSE stock ticker above, optionally paste or load a Judge Test news sample, "
            "and click **Run Multi-Agent Research Desk**."
        )
        return

    if not api_key.strip():
        st.error("Please enter your **Gemini API Key** in the left sidebar (or set `GEMINI_API_KEY` in `.env`).")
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
            st.error(f"Could not fetch yfinance data for `{target_ticker}`: {exc}")
            return

        # 2. Manipulation & Prompt Injection Filter
        trimmed_news = custom_news.strip()
        guardrail_result: Optional[GuardrailResult] = None
        active_ledger = list(snapshot.evidence_ledger)

        if trimmed_news:
            st.write("Running Manipulation & Prompt Injection Guardrail Agent...")
            try:
                guardrail_result = run_guardrail_filter(
                    api_key=api_key,
                    model_name=active_model,
                    ticker=snapshot.ticker,
                    raw_news_text=trimmed_news,
                )
            except Exception as exc:
                status_box.update(label="Guardrail Agent error", state="error")
                st.error(f"Gemini API error during Guardrail inspection: {exc}")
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
            _render_price_and_benchmark_charts(snapshot)
            return

        # 3. 3-Agent Debate (Bull, Bear, Risk)
        st.write("Running Bull, Bear & Risk Agents in parallel (strict Evidence Ledger citations)...")
        try:
            theses: Dict[str, AgentThesis] = run_three_agent_debate(
                api_key=api_key,
                model_name=active_model,
                ticker=snapshot.ticker,
                company_name=snapshot.company_name,
                ledger=active_ledger,
            )
        except Exception as exc:
            status_box.update(label="Debate Agents error", state="error")
            st.error(f"Gemini API error during 3-Agent Debate: {exc}")
            return

        rebuttals: Optional[List[AgentRebuttal]] = None
        if deep_debate:
            st.write("Running Round 2 Cross-Examination Rebuttals...")
            try:
                rebuttals = run_rebuttal_round(
                    api_key=api_key,
                    model_name=active_model,
                    theses=theses,
                    ledger=active_ledger,
                )
            except Exception as exc:
                st.warning(f"Round 2 Rebuttals skipped due to API error: {exc}")

        # 4. Judge Agent
        st.write("Synthesizing probability forecast with Chief Judge Agent...")
        try:
            verdict: JudgeVerdict = run_judge_agent(
                api_key=api_key,
                model_name=active_model,
                ticker=snapshot.ticker,
                company_name=snapshot.company_name,
                ledger=active_ledger,
                theses=theses,
                rebuttals=rebuttals,
            )
        except Exception as exc:
            status_box.update(label="Judge Agent error", state="error")
            st.error(f"Gemini API error during Judge synthesis: {exc}")
            return

        status_box.update(label="Multi-Agent Research Complete", state="complete", expanded=False)

    # === RENDER FULL RESULTS DASHBOARD ===
    st.divider()
    st.subheader(f"Live NSE Market Snapshot: {snapshot.company_name} ({snapshot.ticker})")
    st.caption(f"Sector: {snapshot.sector} | Industry: {snapshot.industry} | Fetched: {snapshot.fetched_at_ist}")
    _render_market_kpis(snapshot)
    _render_price_and_benchmark_charts(snapshot)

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

    if rebuttals:
        with st.expander("Round 2: Cross-Examination Rebuttals"):
            lookup = build_ledger_lookup(active_ledger)
            for reb in rebuttals:
                valid_tag = "Verified" if reb.citation_id.strip().upper() in lookup else "Unverified ID"
                st.markdown(f"**{reb.agent_role} → {reb.target_agent}:** {reb.rebuttal_point}")
                st.markdown(
                    f"<span class='cite-pill'>[{reb.citation_id}] ({valid_tag})</span> "
                    f"<small>Source quote: <code>{reb.quoted_evidence}</code></small>",
                    unsafe_allow_html=True,
                )
                st.write("")

    st.divider()
    st.subheader("Step 3: Judge Agent Probability Forecast")
    judge_report = verify_claims(verdict.deciding_factors, active_ledger)

    j_col1, j_col2 = st.columns([1, 1.6])
    with j_col1:
        _render_probability_gauge(verdict.outperform_probability_pct)
        st.markdown(
            f"**Stance:** `{verdict.stance_label}` &nbsp;|&nbsp; "
            f"**Confidence:** `{verdict.confidence_level}` &nbsp;|&nbsp; "
            f"**Judge Citations Verified:** `{judge_report.verified_claims}/{judge_report.total_claims}`"
        )
    with j_col2:
        st.markdown(f"### {verdict.verdict_headline}")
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

    st.markdown("### Plain-Language Summary for First-Time Investors")
    st.success(verdict.beginner_summary)

    if verdict.jargon_buster:
        with st.expander("Beginner Jargon Buster"):
            for item in verdict.jargon_buster:
                st.write(f"- {item}")

    st.markdown(
        f'<div class="disclaimer-banner"><strong>EDUCATIONAL DISCLAIMER:</strong> {EDUCATIONAL_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
