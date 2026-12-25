"""Typed LangGraph state for Saarthi. Conversation memory lives here."""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

REPLACE = "_replace_"


def merge_profile(old: dict[str, Any] | None, new: dict[str, Any] | None) -> dict[str, Any]:
    """Reducer: newer facts win, None never erases a fact, document lists are unioned."""
    if new and new.get(REPLACE):
        return {k: v for k, v in new.items() if k != REPLACE and v is not None}
    out = dict(old or {})
    for key, value in (new or {}).items():
        if value is None:
            continue
        if key == "documents":
            out[key] = sorted(set(out.get(key) or []) | set(value))
        else:
            out[key] = value
    return out


class Message(TypedDict):
    role: str
    content: str


class SaarthiState(TypedDict, total=False):
    messages: Annotated[list[Message], operator.add]
    profile: Annotated[dict[str, Any], merge_profile]
    user_input: str
    ui_language: str
    language: str
    action: str
    profile_override: dict[str, Any] | None
    privacy_findings: list[dict[str, str]]
    notice: str
    pending_field: str | None
    asked_fields: list[str]
    new_facts: dict[str, Any]
    results: list[dict[str, Any]]
    explanations: dict[str, dict[str, Any]]
    confirm_stage: str
    profile_confirmed: bool
    pack: dict[str, Any] | None
    reply: str
