"""Deterministic eligibility rules engine.

The LLM never decides eligibility. This module evaluates the structured
criteria in data/rules.json against the extracted profile and returns, per
scheme, a status of eligible / not_eligible / maybe plus the reasons.
"""
from __future__ import annotations

import json
import logging
from functools import lru_cache
from typing import Any, Literal

from config import RULES_PATH

log = logging.getLogger(__name__)

Status = Literal["eligible", "not_eligible", "maybe"]
Outcome = Literal["pass", "fail", "unknown"]
PASS: Outcome = "pass"
FAIL: Outcome = "fail"
UNKNOWN: Outcome = "unknown"

STATUS_ORDER = {"eligible": 0, "maybe": 1, "not_eligible": 2}


class RulesNotFoundError(FileNotFoundError):
    """Raised when data/rules.json is missing."""


@lru_cache(maxsize=1)
def _load_rules_file() -> dict[str, Any]:
    if not RULES_PATH.exists():
        raise RulesNotFoundError(
            f"Eligibility rules not found at {RULES_PATH}. Add data/rules.json (see README)."
        )
    with RULES_PATH.open(encoding="utf-8") as fh:
        return json.load(fh)


def load_rules() -> dict[str, Any]:
    return _load_rules_file()


def text_for(label: Any, lang: str) -> str:
    if isinstance(label, dict):
        return str(label.get(lang) or label.get("en") or "")
    return "" if label is None else str(label)


def _compare(op: str, actual: Any, expected: Any) -> bool:
    try:
        if op == "==":
            return actual == expected
        if op == "!=":
            return actual != expected
        if op == "in":
            return actual in expected
        if op == "not_in":
            return actual not in expected
        if op == ">":
            return float(actual) > float(expected)
        if op == ">=":
            return float(actual) >= float(expected)
        if op == "<":
            return float(actual) < float(expected)
        if op == "<=":
            return float(actual) <= float(expected)
    except (TypeError, ValueError):
        return False
    raise ValueError(f"Unsupported operator: {op}")


def evaluate(criterion: dict[str, Any], profile: dict[str, Any]) -> tuple[Outcome, list[str]]:
    """Return (outcome, fields still needed to decide this criterion)."""
    if "all" in criterion:
        results = [evaluate(c, profile) for c in criterion["all"]]
        if any(o == FAIL for o, _ in results):
            return FAIL, []
        unknown = _union(f for o, fs in results if o == UNKNOWN for f in fs)
        return (UNKNOWN, unknown) if unknown else (PASS, [])
    if "any" in criterion:
        results = [evaluate(c, profile) for c in criterion["any"]]
        if any(o == PASS for o, _ in results):
            return PASS, []
        unknown = _union(f for o, fs in results if o == UNKNOWN for f in fs)
        return (UNKNOWN, unknown) if unknown else (FAIL, [])
    field = criterion["field"]
    value = profile.get(field)
    if value is None:
        return UNKNOWN, [field]
    return (PASS if _compare(criterion["op"], value, criterion["value"]) else FAIL), []


def _union(items: Any) -> list[str]:
    seen: list[str] = []
    for item in items:
        if item not in seen:
            seen.append(item)
    return seen


def _describe_pass(criterion: dict[str, Any], profile: dict[str, Any], lang: str) -> str:
    label = text_for(criterion.get("label"), lang)
    if "any" in criterion:
        for child in criterion["any"]:
            if evaluate(child, profile)[0] == PASS:
                return f"{label} ({_describe_pass(child, profile, lang)})"
    return label


def derive_profile(profile: dict[str, Any]) -> dict[str, Any]:
    """Apply safe deterministic inferences (never guesses about eligibility itself)."""
    p = dict(profile or {})
    if p.get("marital_status") == "widow" and p.get("gender") is None:
        p["gender"] = "female"
    if p.get("occupation") == "govt_employee":
        p["is_govt_employee"] = True
    elif p.get("is_govt_employee") is None and p.get("occupation"):
        p["is_govt_employee"] = False
    income = p.get("income_annual")
    if p.get("is_income_tax_payer") is None and isinstance(income, (int, float)) and income <= 300000:
        p["is_income_tax_payer"] = False
    docs = set(p.get("documents") or [])
    if p.get("has_jan_aadhaar") is True:
        docs.add("jan_aadhaar")
    if p.get("bpl") is True:
        docs.add("ration_card")
    p["documents"] = sorted(docs)
    return p


def _required_documents(scheme: dict[str, Any], profile: dict[str, Any]) -> list[str]:
    required = []
    for doc in scheme.get("documents", []):
        when = doc.get("when")
        if when is None or evaluate(when, profile)[0] == PASS:
            required.append(doc["id"])
    return required


def check_scheme(scheme: dict[str, Any], profile: dict[str, Any], lang: str = "en") -> dict[str, Any]:
    rules = load_rules()
    catalog = rules.get("documents_catalog", {})
    matched: list[str] = []
    failed: list[str] = []
    unknown_fields: list[str] = []
    for criterion in scheme["criteria"]:
        outcome, fields = evaluate(criterion, profile)
        if outcome == PASS:
            matched.append(_describe_pass(criterion, profile, lang))
        elif outcome == FAIL:
            failed.append(text_for(criterion.get("label"), lang))
        else:
            unknown_fields = _union([*unknown_fields, *fields])
    if failed:
        status: Status = "not_eligible"
        unknown_fields = []
    elif unknown_fields:
        status = "maybe"
    else:
        status = "eligible"
    required_ids = _required_documents(scheme, profile)
    have = set(profile.get("documents") or [])
    missing_ids = [d for d in required_ids if d not in have]
    return {
        "scheme_id": scheme["id"],
        "name": text_for(scheme.get("name"), lang),
        "benefit": text_for(scheme.get("benefit"), lang),
        "source": scheme.get("source", ""),
        "status": status,
        "matched_criteria": matched,
        "failed_criteria": failed,
        "unknown_fields": unknown_fields,
        "required_documents": [text_for(catalog.get(d, d), lang) for d in required_ids],
        "required_document_ids": required_ids,
        "missing_document_ids": missing_ids,
        "missing_documents": [text_for(catalog.get(d, d), lang) for d in missing_ids],
    }


def check_all(profile: dict[str, Any], lang: str = "en") -> list[dict[str, Any]]:
    """Evaluate every scheme; results sorted eligible -> maybe -> not_eligible."""
    derived = derive_profile(profile)
    results = [check_scheme(s, derived, lang) for s in load_rules()["schemes"]]
    results.sort(key=lambda r: STATUS_ORDER[r["status"]])
    log.debug("Eligibility: %s", {r["scheme_id"]: r["status"] for r in results})
    return results
