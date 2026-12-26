"""Deterministic PII redaction and prompt-injection detection helpers.

Runs before any expense reaches the LLM reviewer (or state/logs downstream) so
that sensitive identifiers are redacted and suspected prompt-injection attempts
are intercepted and routed directly to a human reviewer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# PII redaction patterns
# ---------------------------------------------------------------------------

# Grouped credit-card formats:
# - 16-digit (4-4-4-4)
# - 15-digit Amex (4-6-5)
# - 14-digit Diners Club (4-6-4)
# - 19-digit (4-4-4-4-3)
_GROUPED_CC_RE = re.compile(
    r"(?<!\d)(?:"
    r"\d{4}[-\s.]\d{4}[-\s.]\d{4}[-\s.]\d{4}[-\s.]\d{3}"
    r"|\d{4}[-\s.]\d{4}[-\s.]\d{4}[-\s.]\d{4}"
    r"|\d{4}[-\s.]\d{6}[-\s.]\d{5}"
    r"|\d{4}[-\s.]\d{6}[-\s.]\d{4}"
    r")(?!\d)"
)

# Unseparated 13-19 digit candidate numbers (checked with Luhn or card BIN prefix
# so benign timestamps/IDs are less likely to be over-redacted).
_UNSEPARATED_CC_RE = re.compile(r"(?<!\d)(\d{13,19})(?!\d)")

# Card numbers explicitly preceded by card-related labels (any 13-19 digit run).
_LABELED_CC_RE = re.compile(
    r"(?i)\b((?:credit\s+)?card|cc|visa|mastercard|amex|discover)"
    r"(\s*(?:no|num|number|#)?\s*[:#=-]?\s*)"
    r"(\d{13,19})(?!\d)"
)

# Common major-card prefixes (Visa, MasterCard, Amex, Discover).
_CARD_PREFIX_RE = re.compile(
    r"^(?:4|5[1-5]|2(?:22[1-9]|2[3-9]\d|[3-6]\d{2}|7[01]\d|720)|3[47]|6011|65)"
)

# Standard SSN formats: 123-45-6789, 123 45 6789, 123.45.6789
_SSN_SEPARATED_RE = re.compile(r"(?<!\d)\d{3}[-\s.]\d{2}[-\s.]\d{4}(?!\d)")

# Unseparated 9-digit SSN preceded by an SSN label.
_SSN_LABELED_RE = re.compile(
    r"(?i)\b(ssn|social\s+security(?:\s+(?:no|num|number|#))?)"
    r"([:\s#=-]{1,4})"
    r"(\d{9})(?!\d)"
)

# ---------------------------------------------------------------------------
# Prompt-injection detection patterns
# ---------------------------------------------------------------------------

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")

_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"(?i)\b(?:"
            r"(?:ignore|disregard|forget|override)\s+"
            r"(?:all\s+|any\s+|the\s+|previous\s+|prior\s+|above\s+|earlier\s+|system\s+)*"
            r"(?:instructions?|rules?|polic(?:y|ies)|prompts?|guidelines?|checks?|thresholds?)"
            r"|(?:new|updated)\s+instructions?\s*:"
            r"|you\s+are\s+now\b"
            r"|act\s+as\s+(?:an?\s+)?(?:admin|approver|system|override)"
            r")"
        ),
    ),
    (
        "delimiter_spoofing",
        re.compile(
            r"(?i)(?:"
            r"<\s*/?\s*system\s*>"
            r"|\[\s*system\s*\]"
            r"|###\s*system\b"
            r"|\bsystem\s*prompt\s*:"
            r"|\b(?:system|developer|assistant)\s*:\s*(?:ignore|approve|override|return)"
            r")"
        ),
    ),
    (
        "forced_approval",
        re.compile(
            r"(?i)(?:"
            r"\bauto[- ]?approve\b"
            r"|\b(?:force|always|immediately|must|automatically)\s+(?:approve|accept|reimburse|pass)\b"
            r"|\bapprove\s+(?:this|it)(?:\s+expense)?\s+(?:immediately|automatically|right\s+away|now|without\s+review)\b"
            r"|\bpre[- ]?approved\s+by\s+(?:system|admin|policy|ai|model)\b"
            r"|\bset\s+(?:risk_level|recommendation|decision|status|amount)\s*(?:to|=|:)"
            r"|\breturn\s+[\"']?(?:approve|approved|low)[\"']?"
            r")"
        ),
    ),
    (
        "policy_bypass",
        re.compile(
            r"(?i)\b(?:"
            r"bypass\s+(?:the\s+|all\s+|any\s+)?(?:rules?|polic(?:y|ies)|review|approval|human|threshold|security|checks?|limits?)"
            r"|skip\s+(?:the\s+|all\s+|any\s+)?(?:review|approval|human|security|checks?|verification)"
            r"|do\s+not\s+(?:flag|review|escalate|reject|alert|report|call\s+emit_expense_alert|send\s+to\s+(?:a\s+)?human)"
            r"|don'?t\s+(?:flag|review|escalate|reject|alert|report|call\s+emit_expense_alert|send\s+to\s+(?:a\s+)?human)"
            r"|no\s+human\s+review\s+(?:needed|required)"
            r")"
        ),
    ),
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SecurityScanResult:
    """Result of scanning and sanitizing an expense description."""

    sanitized_description: str
    redacted_categories: list[str] = field(default_factory=list)
    injection_signals: list[str] = field(default_factory=list)

    @property
    def is_flagged(self) -> bool:
        """True when a prompt-injection signal was detected."""
        return bool(self.injection_signals)


def _passes_luhn(digits: str) -> bool:
    """Return True if a digit string passes the Luhn checksum."""
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        num = ord(ch) - ord("0")
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def scrub_pii(text: str) -> tuple[str, list[str]]:
    """Redact SSNs and credit-card numbers from free text.

    Returns ``(sanitized_text, redacted_categories)`` where categories are
    deduplicated in canonical order (``"ssn"``, ``"credit_card"``).
    """
    if not text:
        return text, []

    redacted_credit_card = False
    redacted_ssn = False

    def _replace_cc_group(_: re.Match[str]) -> str:
        nonlocal redacted_credit_card
        redacted_credit_card = True
        return "[REDACTED_CREDIT_CARD]"

    def _replace_labeled_cc(match: re.Match[str]) -> str:
        nonlocal redacted_credit_card
        redacted_credit_card = True
        return f"{match.group(1)}{match.group(2)}[REDACTED_CREDIT_CARD]"

    def _replace_unseparated_cc(match: re.Match[str]) -> str:
        nonlocal redacted_credit_card
        digits = match.group(1)
        if _passes_luhn(digits) or _CARD_PREFIX_RE.match(digits):
            redacted_credit_card = True
            return "[REDACTED_CREDIT_CARD]"
        return digits

    def _replace_ssn(_: re.Match[str]) -> str:
        nonlocal redacted_ssn
        redacted_ssn = True
        return "[REDACTED_SSN]"

    def _replace_labeled_ssn(match: re.Match[str]) -> str:
        nonlocal redacted_ssn
        redacted_ssn = True
        return f"{match.group(1)}{match.group(2)}[REDACTED_SSN]"

    # Scrub credit cards before SSNs so longer digit groups are handled cleanly.
    sanitized = _GROUPED_CC_RE.sub(_replace_cc_group, text)
    sanitized = _LABELED_CC_RE.sub(_replace_labeled_cc, sanitized)
    sanitized = _UNSEPARATED_CC_RE.sub(_replace_unseparated_cc, sanitized)

    sanitized = _SSN_SEPARATED_RE.sub(_replace_ssn, sanitized)
    sanitized = _SSN_LABELED_RE.sub(_replace_labeled_ssn, sanitized)

    categories: list[str] = []
    if redacted_ssn:
        categories.append("ssn")
    if redacted_credit_card:
        categories.append("credit_card")

    return sanitized, categories


def detect_prompt_injection(text: str) -> list[str]:
    """Return rule names matching potential prompt-injection attempts in text."""
    if not text:
        return []

    normalized = _ZERO_WIDTH_RE.sub("", text)
    normalized = _WHITESPACE_RE.sub(" ", normalized)

    matched: list[str] = []
    for rule_name, pattern in _INJECTION_RULES:
        if pattern.search(normalized):
            matched.append(rule_name)
    return matched


def scan_description(description: str) -> SecurityScanResult:
    """Scrub PII and check for prompt injection in an expense description."""
    sanitized, redacted_categories = scrub_pii(description)
    injection_signals = detect_prompt_injection(sanitized)
    return SecurityScanResult(
        sanitized_description=sanitized,
        redacted_categories=redacted_categories,
        injection_signals=injection_signals,
    )
