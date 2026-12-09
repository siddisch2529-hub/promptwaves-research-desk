"""Pydantic schemas for structured multi-agent outputs and verification."""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class EvidenceItem(BaseModel):
    """A single verifiable fact from yfinance or validated user news."""

    evidence_id: str = Field(description="Unique citation tag, e.g., YF-LTP or USER-NEWS-1.")
    source_type: Literal["yfinance_metric", "yfinance_news", "validated_user_news"]
    label: str = Field(description="Human-readable label of the metric or source.")
    value_or_snippet: str = Field(description="Exact formatted value or verbatim news snippet.")


class GuardrailResult(BaseModel):
    """Output from the Manipulation & Prompt Injection Filter agent."""

    status: Literal["PASS", "FLAGGED_MANIPULATION", "REJECTED_PROMPT_INJECTION"] = Field(
        description="PASS if safe/factual news; FLAGGED_MANIPULATION for pump/dump or unverified hype; REJECTED_PROMPT_INJECTION for prompt injection attempts."
    )
    risk_score: int = Field(
        ge=0,
        le=100,
        description="0 = completely clean, 100 = severe prompt injection or manipulation attempt.",
    )
    detected_threats: List[str] = Field(
        default_factory=list,
        description="Specific threats found (e.g., 'Instruction override attempt', 'Guaranteed return claim').",
    )
    reasoning: str = Field(
        description="Concise explanation of why the text passed or was flagged/rejected."
    )
    sanitized_summary: Optional[str] = Field(
        default=None,
        description="Only populated when status == PASS: concise factual summary of the user news.",
    )
    heuristic_flags: List[str] = Field(
        default_factory=list,
        description="Deterministic regex flags detected prior to LLM inspection.",
    )


class GroundedClaim(BaseModel):
    """A single analytical claim explicitly tied to an Evidence Ledger item."""

    point_title: str = Field(description="Short 3-6 word headline for this point.")
    statement: str = Field(
        description="Clear analytical claim grounded strictly in the cited evidence."
    )
    citation_id: str = Field(
        description="Exact evidence_id from the provided Evidence Ledger (e.g., YF-LTP, YF-4W-ALPHA)."
    )
    quoted_evidence: str = Field(
        description="Exact metric value or short verbatim phrase copied from the Evidence Ledger."
    )


class AgentThesis(BaseModel):
    """Structured thesis produced by Bull, Bear, or Risk agent."""

    agent_role: Literal["Bull Agent", "Bear Agent", "Risk Agent"]
    headline_stance: str = Field(description="One-sentence summary of this agent's thesis.")
    conviction_score: int = Field(
        ge=1,
        le=10,
        description="Strength of this agent's case from 1 (weak) to 10 (very strong).",
    )
    claims: List[GroundedClaim] = Field(
        min_length=3,
        max_length=5,
        description="3 to 5 strictly grounded claims, each citing an exact evidence_id.",
    )
    key_watchpoint: str = Field(
        description="One specific metric or catalyst to monitor over the next 4 weeks."
    )


class AgentRebuttal(BaseModel):
    """Round 2 cross-examination rebuttal from one agent against the others."""

    agent_role: Literal["Bull Agent", "Bear Agent", "Risk Agent"]
    target_agent: str = Field(description="Which agent's argument is being addressed.")
    rebuttal_point: str = Field(
        description="Concise counter-argument grounded in the Evidence Ledger."
    )
    citation_id: str = Field(description="Exact evidence_id supporting the rebuttal.")
    quoted_evidence: str = Field(description="Exact value or snippet from the Evidence Ledger.")


class JudgeVerdict(BaseModel):
    """Final probability forecast and beginner synthesis from the Judge Agent."""

    outperform_probability_pct: int = Field(
        ge=5,
        le=95,
        description="Estimated probability (5-95%) that the stock outperforms Nifty 50 over the next 4 weeks.",
    )
    horizon_label: str = Field(
        default="4 weeks",
        description="Forecast horizon, e.g., '4 weeks'.",
    )
    verdict_headline: str = Field(
        description="Clear headline such as '64% chance to outperform Nifty 50 over 4 weeks'."
    )
    stance_label: Literal["Outperform Bias", "Neutral / Range-Bound", "Underperform Bias"]
    confidence_level: Literal["Low", "Moderate", "High"]
    deciding_factors: List[GroundedClaim] = Field(
        min_length=3,
        max_length=4,
        description="Top 3-4 evidence-backed reasons driving the probability forecast.",
    )
    strongest_bull_point: str = Field(description="Summary of the most credible Bull point.")
    strongest_bear_or_risk_point: str = Field(
        description="Summary of the most credible Bear or Risk point."
    )
    invalidation_trigger: str = Field(
        description="What price action or news would invalidate this thesis."
    )
    beginner_summary: str = Field(
        description="Plain-language explanation (3-5 sentences) for a first-time Indian investor avoiding heavy jargon."
    )
    jargon_buster: List[str] = Field(
        default_factory=list,
        description="2-3 short definitions of key financial terms mentioned (e.g., 'Volatility: ...').",
    )
    output_language: str = Field(
        default="English",
        description="Language used for the verdict headline, deciding factor explanations, and beginner summary.",
    )


class CitationVerificationReport(BaseModel):
    """Result of deterministic Python audit of an agent's citations."""

    total_claims: int
    verified_claims: int
    unverified_ids: List[str] = Field(default_factory=list)
    mismatched_quotes: List[str] = Field(default_factory=list)
    grounded_ratio_pct: float


class PaperPortfolioPlan(BaseModel):
    """Virtual paper-trading allocation and risk management plan."""

    virtual_capital_inr: float
    risk_profile: str
    suggested_allocation_pct: float
    suggested_allocation_inr: float
    remaining_cash_or_index_inr: float
    estimated_virtual_shares: int
    entry_reference_price_inr: float
    stop_loss_pct: float
    stop_loss_price_inr: float
    max_virtual_loss_at_stop_inr: float
    review_horizon_days: int
    position_rationale: str
    stop_loss_rule_text: str
