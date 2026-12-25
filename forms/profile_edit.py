"""Review-and-edit helpers: turn the profile into editable text rows and parse edits back safely."""
from __future__ import annotations

from typing import Any

from agent.heuristics import BOOL_FIELDS, DOC_IDS, ENUMS, normalize_profile
from eligibility.labels import display_value, field_label
from eligibility.rules import load_rules
from forms.operator_view import SHEET_FIELDS
from privacy import SENSITIVE_KEYS, mask_sensitive, strip_masks

EDITABLE_FIELDS: list[str] = [
    key for key, _, _ in SHEET_FIELDS
    if key not in SENSITIVE_KEYS and key != "documents"
]


def editable_rows(profile: dict[str, Any], lang: str) -> list[dict[str, str]]:
    """One {field_key, Field, Value} row per editable field (blank if unknown)."""
    profile = profile or {}
    rows = []
    for key in EDITABLE_FIELDS:
        value = profile.get(key)
        text = "" if value in (None, "") else display_value(key, value, lang)
        rows.append({"field_key": key, "Field": field_label(key, lang), "Value": text})
    return rows


def _reverse_labels() -> dict[str, str]:
    """Display label (any language, lower-cased) -> stored value."""
    reverse: dict[str, str] = {}
    for values in ENUMS.values():
        for v in values:
            reverse[v.replace("_", " ")] = v
    for table in load_rules().get("value_labels", {}).values():
        for value, label in table.items():
            reverse[str(label).strip().lower()] = value
            for part in str(label).split("/"):
                reverse.setdefault(part.strip().lower(), value)
    return reverse


def _parse_value(key: str, text: str, reverse: dict[str, str]) -> Any:
    text = strip_masks(mask_sensitive(text).text).strip()
    if not text:
        return None
    lookup = reverse.get(text.lower(), text)
    if key in BOOL_FIELDS:
        return {"true": True, "false": False}.get(lookup, text)
    if key in ENUMS:
        return lookup.replace(" ", "_")
    if key == "state":
        return lookup
    return text


def parse_edits(
    rows: list[dict[str, Any]], documents: list[str], original: dict[str, Any],
) -> dict[str, Any]:
    """Validated profile from edited rows. Masked last-4 values are kept; full numbers never get in."""
    reverse = _reverse_labels()
    raw = {
        r["field_key"]: _parse_value(r["field_key"], str(r.get("Value") or ""), reverse)
        for r in rows if r.get("field_key") in EDITABLE_FIELDS
    }
    raw["documents"] = [d for d in documents if d in DOC_IDS]
    profile = normalize_profile(raw)
    for key in SENSITIVE_KEYS:
        if (original or {}).get(key):
            profile[key] = original[key]
    return profile
