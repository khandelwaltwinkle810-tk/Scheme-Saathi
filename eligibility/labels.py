"""Bilingual display labels for profile fields, values, documents and statuses (from rules.json)."""
from __future__ import annotations

from typing import Any

from eligibility.rules import load_rules, text_for
from privacy import mask_aadhaar, mask_account

EXTRA_FIELD_LABELS: dict[str, dict[str, str]] = {
    "aadhaar_last4": {"en": "Aadhaar (last 4 digits)", "hi": "आधार (अंतिम 4 अंक)"},
    "bank_account_last4": {"en": "Bank account (last 4 digits)", "hi": "बैंक खाता (अंतिम 4 अंक)"},
}


def field_label(field: str, lang: str) -> str:
    label = load_rules().get("field_labels", {}).get(field) or EXTRA_FIELD_LABELS.get(field, field)
    return text_for(label, lang)


def value_label(value: Any, lang: str) -> str:
    labels = load_rules().get("value_labels", {})
    key = str(value).lower() if isinstance(value, bool) else str(value)
    for table in (labels.get(lang, {}), labels.get("en", {})):
        if key in table:
            return table[key]
    if isinstance(value, float):
        return f"{value:g}"
    return key.replace("_", " ").title() if key.isascii() else key


def doc_label(doc_id: str, lang: str) -> str:
    return text_for(load_rules().get("documents_catalog", {}).get(doc_id, doc_id), lang)


def status_label(status: str, lang: str) -> str:
    return text_for(load_rules().get("status_labels", {}).get(status, status), lang)


def display_value(field: str, value: Any, lang: str) -> str:
    """Human-readable value; sensitive fields are always shown masked."""
    if value is None or value == "":
        return "-"
    if field == "aadhaar_last4":
        return mask_aadhaar(str(value))
    if field == "bank_account_last4":
        return mask_account(str(value))
    if field == "documents":
        return ", ".join(doc_label(d, lang) for d in value) if value else "-"
    if field in {"state", "district"} and isinstance(value, str) and value.isascii():
        return value_label(value, lang) if lang == "hi" else value.title()
    return value_label(value, lang)
