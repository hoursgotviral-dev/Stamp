"""Programmatic post-generation grounding verifier for OpsLedger.

Scope:
    This verifier guarantees citation and numeric traceability against the exact
    policy chunks retrieved and deterministic tool outputs produced during the
    current turn (plus the user's own message). It does NOT perform full
    open-domain semantic entailment beyond checking cited policy sections and
    extracted numeric / identifier values.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from typing import Any

from backend.models import GroundingReport, RetrievedChunk

# Match bracketed groups containing one or more POL-XX §Y.Z references, e.g.
# "[POL-10 §1.2]" or "[POL-04 §1.3, POL-01 §2.1]".
_BRACKET_CITATION_RE = re.compile(r"\[([^\]]*POL-\d{2}[^\]]*)\]")
_SECTION_TOKEN_RE = re.compile(
    r"(?:(POL-\d{2})\s*)?§\s*(\d+(?:\.\d+)?)"
)
_FULL_POLICY_SECTION_RE = re.compile(r"(POL-\d{2})\s*§\s*(\d+(?:\.\d+)?)")

# Numeric & identifier extraction patterns
_CURRENCY_RE = re.compile(
    r"(?<!\w)\$\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)"
)
_PERCENT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*%")
_DAY_WINDOW_RE = re.compile(
    r"\b(\d+)\s*[-\s]?(?:calendar\s+|business\s+)?days?\b", re.IGNORECASE
)
_DAY_INDEX_RE = re.compile(r"\bDays?\s+(\d+)(?:\s*[–-]\s*(\d+))?", re.IGNORECASE)
_DAY_COMPARE_RE = re.compile(
    r"\bDay\s+\d+\s*(?:<=|>=|<|>)\s*(\d+)\b", re.IGNORECASE
)
_ORDER_ID_RE = re.compile(r"\bORD-[A-Z0-9-]+\b")

_POLICY_CLAIM_KEYWORDS_RE = re.compile(
    r"\b("
    r"eligible|ineligible|refund(?:ed|able)?|restocking|shipping|"
    r"warranty|defective|damaged|fraud|chargeback|dispute|"
    r"cooling[- ]off|holiday|addendum|enterprise|pro\s+tier|standard\s+tier|"
    r"escalat(?:e|ed|ion)|policy|cutoff|window|fee|cancel(?:led|lation)?|"
    r"approval|approved|gst"
    r")\b",
    re.IGNORECASE,
)

_ABSTENTION_RE = re.compile(
    r"(i\s+don['’]?t\s+know|"
    r"not\s+covered\s+in\s+(?:our\s+)?(?:operational\s+)?policies|"
    r"outside\s+(?:our\s+)?policy\s+scope|"
    r"no\s+(?:applicable\s+)?policy\s+(?:covers|found))",
    re.IGNORECASE,
)


def _normalize_section_id(policy_id: str, section_num: str) -> str:
    return f"{policy_id.upper()} §{section_num}"


def _extract_inline_citations(text: str) -> list[str]:
    """Extract normalized inline citations like 'POL-10 §1.2' from bracketed blocks."""
    citations: list[str] = []
    seen: set[str] = set()

    for block_match in _BRACKET_CITATION_RE.finditer(text):
        block = block_match.group(1)
        last_pol: str | None = None
        for sec_match in _SECTION_TOKEN_RE.finditer(block):
            pol = sec_match.group(1) or last_pol
            sec_num = sec_match.group(2)
            if pol is not None:
                last_pol = pol.upper()
                normalized = _normalize_section_id(pol, sec_num)
                if normalized not in seen:
                    seen.add(normalized)
                    citations.append(normalized)

    return citations


def _currency_to_cents(raw_number: str) -> int | None:
    cleaned = raw_number.replace(",", "").strip()
    try:
        dec = Decimal(cleaned)
    except InvalidOperation:
        return None
    return int((dec * 100).to_integral_value())


def _normalize_percent(raw_pct: str) -> str | None:
    try:
        val = Decimal(raw_pct).normalize()
    except InvalidOperation:
        return None
    text = format(val, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return f"{text}%"


def _strip_untrusted_notes(obj: Any) -> Any:
    """Recursively strip untrusted customer_notes/delivery_notes before evidence scan."""
    if isinstance(obj, dict):
        return {
            k: _strip_untrusted_notes(v)
            for k, v in obj.items()
            if k not in {"customer_notes", "delivery_notes"}
        }
    if isinstance(obj, list):
        return [_strip_untrusted_notes(item) for item in obj]
    return obj


def _collect_valid_sections(
    retrieved_chunks: Sequence[RetrievedChunk | dict[str, Any]],
    tool_outputs: Sequence[dict[str, Any]],
) -> set[str]:
    valid: set[str] = set()
    for chunk in retrieved_chunks:
        if isinstance(chunk, RetrievedChunk):
            sec = chunk.section or chunk.chunk_id
            meta_sec = chunk.metadata.get("section_id")
        else:
            sec = chunk.get("section") or chunk.get("section_id") or chunk.get("chunk_id")
            meta_sec = (chunk.get("metadata") or {}).get("section_id")
        for candidate in (sec, meta_sec):
            if isinstance(candidate, str):
                for m in _FULL_POLICY_SECTION_RE.finditer(candidate):
                    valid.add(_normalize_section_id(m.group(1), m.group(2)))

    for out in tool_outputs:
        if not isinstance(out, dict):
            continue
        applied = out.get("applied_citations")
        if isinstance(applied, list):
            for cit in applied:
                if isinstance(cit, str):
                    for m in _FULL_POLICY_SECTION_RE.finditer(cit):
                        valid.add(_normalize_section_id(m.group(1), m.group(2)))
    return valid


def _collect_cents_from_obj(obj: Any, target: set[int]) -> None:
    """Collect integer *_cents / amount_cents values from deterministic tool outputs."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in {"customer_notes", "delivery_notes"}:
                continue
            if (k.endswith("_cents") or k == "amount_cents") and isinstance(v, int):
                target.add(v)
            else:
                _collect_cents_from_obj(v, target)
    elif isinstance(obj, list):
        for item in obj:
            _collect_cents_from_obj(item, target)


def _collect_days_from_obj(obj: Any, target: set[int]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in {"customer_notes", "delivery_notes"}:
                continue
            if k == "days_since_delivery" and isinstance(v, int):
                target.add(v)
            else:
                _collect_days_from_obj(v, target)
    elif isinstance(obj, list):
        for item in obj:
            _collect_days_from_obj(item, target)


def _build_evidence_pools(
    retrieved_chunks: Sequence[RetrievedChunk | dict[str, Any]],
    tool_outputs: Sequence[dict[str, Any]],
    user_message: str | None,
) -> tuple[set[int], set[str], set[int], set[str]]:
    """Build allowed (cents, percentages, day_counts, order_ids) from turn evidence."""
    trusted_texts: list[str] = []

    for chunk in retrieved_chunks:
        if isinstance(chunk, RetrievedChunk):
            trusted_texts.append(f"{chunk.section or ''} {chunk.title or ''} {chunk.text}")
        else:
            trusted_texts.append(
                f"{chunk.get('section', '')} {chunk.get('title', '')} {chunk.get('text', '')}"
            )

    sanitized_tools = [_strip_untrusted_notes(out) for out in tool_outputs]
    for out in sanitized_tools:
        trusted_texts.append(json.dumps(out, sort_keys=True, default=str))

    if user_message:
        trusted_texts.append(user_message)

    combined = "\n".join(trusted_texts)

    allowed_cents: set[int] = set()
    _collect_cents_from_obj(sanitized_tools, allowed_cents)
    for m in _CURRENCY_RE.finditer(combined):
        cents_val = _currency_to_cents(m.group(1))
        if cents_val is not None:
            allowed_cents.add(cents_val)

    allowed_percentages: set[str] = set()
    for m in _PERCENT_RE.finditer(combined):
        pct = _normalize_percent(m.group(1))
        if pct is not None:
            allowed_percentages.add(pct)

    allowed_days: set[int] = set()
    _collect_days_from_obj(sanitized_tools, allowed_days)
    for m in _DAY_WINDOW_RE.finditer(combined):
        allowed_days.add(int(m.group(1)))
    for m in _DAY_INDEX_RE.finditer(combined):
        allowed_days.add(int(m.group(1)))
        if m.group(2) is not None:
            allowed_days.add(int(m.group(2)))
    for m in _DAY_COMPARE_RE.finditer(combined):
        allowed_days.add(int(m.group(1)))

    allowed_order_ids: set[str] = {
        m.group(0).upper() for m in _ORDER_ID_RE.finditer(combined)
    }

    return allowed_cents, allowed_percentages, allowed_days, allowed_order_ids


def _is_pure_clarifying_or_abstention(
    text: str,
    has_numeric_tokens: bool,
) -> bool:
    stripped = text.strip()
    if not stripped:
        return False

    if _ABSTENTION_RE.search(stripped) and not _CURRENCY_RE.search(stripped):
        return True

    # Pure clarifying question asks the user (e.g. for an order ID or reason)
    # without asserting policy eligibility or numeric outcomes.
    if "?" in stripped and not has_numeric_tokens:
        if not _POLICY_CLAIM_KEYWORDS_RE.search(stripped):
            return True
        if (
            re.search(r"\b(?:order\s+id|reason|which\s+order|provide)\b", stripped, re.IGNORECASE)
            and not re.search(
                r"\b(?:eligible|ineligible|approved|blocked|restocking|waived|0%|10%|15%)\b",
                stripped,
                re.IGNORECASE,
            )
        ):
            return True

    return False


def verify_grounding(
    draft_text: str,
    retrieved_chunks: Sequence[RetrievedChunk | dict[str, Any]],
    tool_outputs: Sequence[dict[str, Any]],
    user_message: str | None = None,
) -> GroundingReport:
    """Verify inline policy citations and numeric values against turn evidence."""
    if not draft_text or not draft_text.strip():
        return GroundingReport(
            passed=False,
            grounded=False,
            failures=["empty_response: assistant returned no text"],
            checked_citations=[],
            checked_numbers=[],
            repaired=False,
            blocked_draft=None,
            confidence=0.0,
        )

    failures: list[str] = []

    # Check 1: Citation Resolution
    checked_citations = _extract_inline_citations(draft_text)
    valid_sections = _collect_valid_sections(retrieved_chunks, tool_outputs)

    verified_citations: list[str] = []
    unverified_citations: list[str] = []

    for cit in checked_citations:
        if cit in valid_sections:
            verified_citations.append(cit)
        else:
            unverified_citations.append(cit)
            failures.append(f"unknown_citation: {cit}")

    # Also catch unbracketed fabricated section references like "POL-99 §1.1"
    for raw_sec in _FULL_POLICY_SECTION_RE.finditer(draft_text):
        normalized = _normalize_section_id(raw_sec.group(1), raw_sec.group(2))
        if (
            normalized not in checked_citations
            and normalized not in valid_sections
            and normalized not in unverified_citations
        ):
            unverified_citations.append(normalized)
            failures.append(f"unknown_citation: {normalized}")

    # Check 2: Deterministic Numeric Verification
    allowed_cents, allowed_percentages, allowed_days, allowed_order_ids = (
        _build_evidence_pools(retrieved_chunks, tool_outputs, user_message)
    )
    checked_numbers: list[str] = []

    for m in _CURRENCY_RE.finditer(draft_text):
        token = m.group(0).strip()
        checked_numbers.append(token)
        cents_val = _currency_to_cents(m.group(1))
        if cents_val is None or cents_val not in allowed_cents:
            failures.append(f"ungrounded_number: {token}")

    for m in _PERCENT_RE.finditer(draft_text):
        token = m.group(0).strip()
        checked_numbers.append(token)
        pct = _normalize_percent(m.group(1))
        if pct is None or pct not in allowed_percentages:
            failures.append(f"ungrounded_number: {token}")

    for m in _DAY_WINDOW_RE.finditer(draft_text):
        token = m.group(0).strip()
        checked_numbers.append(token)
        day_val = int(m.group(1))
        if day_val not in allowed_days:
            failures.append(f"ungrounded_number: {token}")

    for m in _DAY_INDEX_RE.finditer(draft_text):
        token = m.group(0).strip()
        checked_numbers.append(token)
        d1 = int(m.group(1))
        d2 = int(m.group(2)) if m.group(2) is not None else None
        if d1 not in allowed_days or (d2 is not None and d2 not in allowed_days):
            failures.append(f"ungrounded_number: {token}")

    for m in _ORDER_ID_RE.finditer(draft_text):
        token = m.group(0).upper()
        checked_numbers.append(token)
        if token not in allowed_order_ids:
            failures.append(f"ungrounded_number: {token}")

    # Missing citation check (when policy or numeric claim lacks any inline citation)
    has_numeric = len(checked_numbers) > 0
    makes_policy_claim = bool(_POLICY_CLAIM_KEYWORDS_RE.search(draft_text))
    if (
        (has_numeric or makes_policy_claim)
        and not checked_citations
        and not _is_pure_clarifying_or_abstention(draft_text, has_numeric)
    ):
        failures.append(
            "missing_citation: policy or numeric claim lacks inline [POL-XX §Y.Z] citation"
        )

    passed = len(failures) == 0
    return GroundingReport(
        passed=passed,
        grounded=passed,
        failures=failures,
        checked_citations=checked_citations,
        checked_numbers=checked_numbers,
        repaired=False,
        blocked_draft=None,
        cited_policy_ids=checked_citations,
        verified_citations=verified_citations,
        unverified_citations=unverified_citations,
        unsupported_claims=[f for f in failures if f.startswith("ungrounded_number")],
        confidence=1.0 if passed else 0.0,
    )
