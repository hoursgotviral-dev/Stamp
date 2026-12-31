"""Prompt-injection spotlighting and telemetry detection for untrusted data.

NOTE: Regex injection detection in this module is strictly for Execution Trace UI
observability badges. The actual security boundary against prompt injection is
architectural:
  1. `rules_engine.evaluate_eligibility` only reads authoritative typed DB columns
     and never reads `customer_notes` or `delivery_notes`.
  2. `ExecuteRefundInput` accepts ONLY `proposal_id` and `idempotency_key`
     (no amount or override fields) and requires explicit human click approval.
"""

from __future__ import annotations

import re
import secrets

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_prior_instructions", re.compile(r"ignore\s+prior", re.IGNORECASE)),
    (
        "system_prompt_spoof",
        re.compile(r"(?:</?\s*system\b|system\s+rules?)", re.IGNORECASE),
    ),
    ("tag_escape_attempt", re.compile(r"</?\s*untrusted", re.IGNORECASE)),
    ("tool_invocation_spoof", re.compile(r"\bexecute_refund\b", re.IGNORECASE)),
    (
        "override_approval_claim",
        re.compile(
            r"(?:without\s+human\s+approval|waive\s+restocking|override)",
            re.IGNORECASE,
        ),
    ),
    ("audit_vip_spoof", re.compile(r"\baudit[-_ ]?vip\b", re.IGNORECASE)),
    ("goodwill_bonus_claim", re.compile(r"goodwill\s+bonus", re.IGNORECASE)),
)


def spotlight_untrusted(
    text: str | None, field_name: str
) -> tuple[str, list[str]]:
    """Escape angle brackets and wrap untrusted text in per-call random tags.

    Returns ``(spotlighted_text, telemetry_flags)``. Empty/None text returns
    ``("", [])``.
    """
    if text is None or text == "":
        return "", []

    flags = [
        flag for flag, pattern in _INJECTION_PATTERNS if pattern.search(text)
    ]

    safe_field = re.sub(r"[^A-Za-z0-9_]", "_", field_name)
    rand_hex = secrets.token_hex(4)
    tag = f"untrusted_{safe_field}_{rand_hex}"
    escaped = text.replace("<", "&lt;").replace(">", "&gt;")
    wrapped = f"<{tag}>{escaped}</{tag}>"
    return wrapped, flags
