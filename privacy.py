"""Privacy guard: full Aadhaar / bank numbers are never stored, logged or rendered.

`mask_sensitive` runs on every user message before it enters graph state (and on
voice transcripts before they are logged). Only the last 4 digits survive.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# A run of 9-18 digits, optionally grouped with single spaces/hyphens.
LONG_NUMBER = re.compile(
    r"(?<![\d\u0966-\u096F])[\d\u0966-\u096F](?:[ \-]?[\d\u0966-\u096F]){8,17}(?![\d\u0966-\u096F])"
)
BANK_CONTEXT = re.compile(
    r"(account|a/c|acc\b|acct|khata|खाता|बैंक|bank|ifsc|passbook|पासबुक)", re.I
)
MASK = re.compile(r"X{2,}(?:[ \-]X{2,})*[ \-]?\d{4}")
DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

SENSITIVE_KEYS = ("aadhaar_last4", "bank_account_last4")
KIND_TO_KEY = {"aadhaar": "aadhaar_last4", "bank": "bank_account_last4"}


@dataclass
class Redaction:
    text: str
    findings: list[dict[str, str]] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return bool(self.findings)


def mask_aadhaar(last4: str) -> str:
    return f"XXXX XXXX {last4}"


def mask_account(last4: str, length: int = 10) -> str:
    return "X" * max(4, length - 4) + last4


def _classify(digits: str, before: str) -> str:
    if BANK_CONTEXT.search(before):
        return "bank"
    if len(digits) == 12:
        return "aadhaar"
    return "bank" if len(digits) >= 11 else "number"


def mask_sensitive(text: str) -> Redaction:
    """Replace Aadhaar-like / account-like numbers with masks keeping the last 4 digits."""
    findings: list[dict[str, str]] = []

    def _sub(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0).translate(DEVANAGARI_DIGITS))
        before = re.split(
            r"[\d\u0966-\u096F]",
            match.string[max(0, match.start() - 40):match.start()],
        )[-1]
        kind = _classify(digits, before)
        last4 = digits[-4:]
        findings.append({"kind": kind, "last4": last4})
        return mask_aadhaar(last4) if kind == "aadhaar" else mask_account(last4, len(digits))

    masked = LONG_NUMBER.sub(_sub, text or "")
    return Redaction(masked, findings)


def strip_masks(text: str) -> str:
    """Remove masked numbers before fact extraction so '1234' is never read as age/income."""
    return MASK.sub(" ", text or "")


def facts_from_findings(findings: list[dict[str, str]]) -> dict[str, str]:
    """Only the last 4 digits of Aadhaar / bank numbers are kept in the profile."""
    return {KIND_TO_KEY[f["kind"]]: f["last4"] for f in findings if f["kind"] in KIND_TO_KEY}


def scrub(value: Any) -> Any:
    """Recursively mask long numbers inside strings / lists / dicts (defence in depth)."""
    if isinstance(value, str):
        return mask_sensitive(value).text
    if isinstance(value, list):
        return [scrub(v) for v in value]
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items()}
    return value
