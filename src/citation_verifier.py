"""Deterministic verification of agent claims against the Evidence Ledger."""

from __future__ import annotations

import re
from typing import Dict, List

from src.schemas import CitationVerificationReport, EvidenceItem, GroundedClaim


def build_ledger_lookup(ledger: List[EvidenceItem]) -> Dict[str, EvidenceItem]:
    """Map evidence_id -> EvidenceItem (case-insensitive normalized keys)."""
    return {item.evidence_id.strip().upper(): item for item in ledger}


def _extract_numbers(text: str) -> List[str]:
    """Extract numeric tokens (e.g., 1,234.56 or -4.2%) for spot-checking quote consistency."""
    return re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)


def verify_claims(
    claims: List[GroundedClaim],
    ledger: List[EvidenceItem],
) -> CitationVerificationReport:
    """Verify every claim's citation_id exists in the Evidence Ledger and check quote consistency."""
    lookup = build_ledger_lookup(ledger)
    total = len(claims)
    verified = 0
    unverified_ids: List[str] = []
    mismatched_quotes: List[str] = []

    for claim in claims:
        cid = claim.citation_id.strip().upper()
        item = lookup.get(cid)
        if item is None:
            unverified_ids.append(claim.citation_id)
            continue

        # Check that numeric figures quoted in quoted_evidence actually appear in the ledger entry
        # (unless the ledger says N/A or unavailable).
        source_text = item.value_or_snippet.replace(",", "")
        quoted_nums = [n.replace(",", "") for n in _extract_numbers(claim.quoted_evidence)]
        if quoted_nums and not all(num in source_text for num in quoted_nums):
            mismatched_quotes.append(f"{cid}: '{claim.quoted_evidence}'")
        else:
            verified += 1

    ratio = (verified / total * 100.0) if total > 0 else 0.0
    return CitationVerificationReport(
        total_claims=total,
        verified_claims=verified,
        unverified_ids=unverified_ids,
        mismatched_quotes=mismatched_quotes,
        grounded_ratio_pct=round(ratio, 1),
    )
