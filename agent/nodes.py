"""Graph nodes for Saarthi."""
from __future__ import annotations

import json
import logging
from typing import Any

from agent.heuristics import (
    ALL_DOCS, ENUMS, heuristic_extract, detect_language as _detect, is_affirmative,
    is_negative, is_question, merge_facts, normalize_profile,
)
from agent.state import REPLACE, SaarthiState, merge_profile
from config import env_bool
from eligibility.labels import display_value, doc_label, field_label, status_label, value_label  # noqa: F401
from eligibility.rules import check_all, derive_profile, load_rules, text_for
from llm import LLMUnavailable, get_llm
from privacy import (
    SENSITIVE_KEYS, facts_from_findings, mask_aadhaar, mask_account,
    mask_sensitive, scrub, strip_masks,
)

log = logging.getLogger(__name__)
MAX_QUESTIONS = 12
INFERRED_DOCS = {"jan_aadhaar", "ration_card"}
STATUS_ICON = {"eligible": "✅", "maybe": "🟡", "not_eligible": "❌"}
LANG_NAME = {"hi": "Hindi (Devanagari script)", "en": "English"}

UI_TEXT = {
    "noted": {"en": "Noted", "hi": "नोट किया"},
    "found": {"en": "Here is what I found (decided by the official rules):",
              "hi": "आधिकारिक नियमों के आधार पर नतीजा:"},
    "offer_pack": {
        "en": "Shall I prepare your **Application Readiness Pack** — eligible schemes, document checklist and next steps for your e-Mitra visit? (yes / no)",
        "hi": "क्या मैं आपका **आवेदन तैयारी पैक** बना दूँ — पात्र योजनाएँ, दस्तावेज़ सूची और ई-मित्र जाने से पहले के कदम? (हाँ / नहीं)",
    },
    "review_intro": {
        "en": "Before I prepare the pack, please check your details:",
        "hi": "पैक बनाने से पहले कृपया अपनी जानकारी जाँच लें:",
    },
    "review_ask": {
        "en": "Is everything correct? Say **yes** to create the pack, or tell me what to change. You can also edit the details in the **Review and edit** panel.",
        "hi": "क्या सब सही है? पैक बनाने के लिए **हाँ** कहें, या बताइए क्या बदलना है। आप **Review and edit** पैनल में भी जानकारी बदल सकते हैं।",
    },
    "review_change": {
        "en": "Okay - tell me what to correct (for example 'my age is 46'), or edit the details in the **Review and edit** panel.",
        "hi": "ठीक है - बताइए क्या सुधारना है (जैसे 'मेरी उम्र 46 है'), या **Review and edit** पैनल में जानकारी बदलें।",
    },
    "pack_ready": {
        "en": "Your **Application Readiness Pack** is ready. Download the PDF, save it as text or share it on WhatsApp from the **Readiness Pack** panel. Scheme Saathi has not submitted anything — take the pack and your original documents to the nearest e-Mitra kiosk, where the operator will help you apply with your consent.",
        "hi": "आपका **आवेदन तैयारी पैक** तैयार है। **Readiness Pack** पैनल से PDF डाउनलोड करें, टेक्स्ट सेव करें या WhatsApp पर भेजें। सारथी ने कहीं भी आवेदन जमा नहीं किया है - यह पैक और अपने मूल दस्तावेज़ लेकर नजदीकी ई-मित्र कियोस्क जाएँ, वहाँ ऑपरेटर आपकी सहमति से आवेदन में मदद करेंगे।",
    },
    "pack_failed": {
        "en": "Sorry, I could not create the pack right now. Your details are saved — please try again.",
        "hi": "माफ़ कीजिए, अभी पैक नहीं बन पाया। आपकी जानकारी सुरक्षित है - कृपया फिर से कोशिश करें।",
    },
    "declined": {
        "en": "No problem. You can ask me anything about these schemes, or tell me more details.",
        "hi": "कोई बात नहीं। आप इन योजनाओं के बारे में कुछ भी पूछ सकते हैं या और जानकारी दे सकते हैं।",
    },
    "help": {
        "en": "You can ask about any scheme (e.g. 'What documents for PM Kisan?') or say 'prepare my pack'.",
        "hi": "आप किसी भी योजना के बारे में पूछ सकते हैं (जैसे 'पीएम किसान के लिए कौन से दस्तावेज़?') या 'मेरा पैक बना दो' कहें।",
    },
    "privacy": {
        "en": "For your safety I never store full Aadhaar or bank account numbers — kept only the last 4 digits ({masks}). Please don't type them here; show the original card / passbook at the e-Mitra counter instead.",
        "hi": "आपकी सुरक्षा के लिए मैं पूरा आधार या बैंक खाता नंबर कभी सेव नहीं करता - सिर्फ़ आख़िरी 4 अंक ({masks}) रखे हैं। कृपया ये नंबर यहाँ न लिखें; ई-मित्र काउंटर पर मूल कार्ड / पासबुक दिखाएँ।",
    },
    "qualify": {"en": "You qualify because", "hi": "आप पात्र हैं क्योंकि"},
    "missing_docs": {"en": "Missing documents", "hi": "ये दस्तावेज़ अभी नहीं हैं"},
    "all_docs_ok": {"en": "You have all required documents.", "hi": "सभी ज़रूरी दस्तावेज़ आपके पास हैं।"},
    "need_info": {"en": "Possibly eligible - I still need", "hi": "शायद पात्र — अभी यह जानकारी चाहिए"},
    "not_because": {"en": "Not eligible — condition not met", "hi": "पात्र नहीं - यह शर्त पूरी नहीं होती"},
}


def t(key: str, lang: str) -> str:
    return UI_TEXT[key].get(lang, UI_TEXT[key]["en"])


def _lang(state: SaarthiState) -> str:
    return state.get("language") or "en"


def _assistant(reply: str, state: SaarthiState | None = None) -> dict[str, Any]:
    notice = (state or {}).get("notice")
    if notice:
        reply = f"{notice}\n\n{reply}"
    return {"reply": reply, "messages": [{"role": "assistant", "content": reply}]}


# --- 1. detect_language ---
def detect_language(state: SaarthiState) -> dict[str, Any]:
    ui = state.get("ui_language", "auto")
    lang = ui if ui in ("hi", "en") else _detect(state.get("user_input", ""), state.get("language") or "en")
    return {"language": lang, "reply": ""}


# --- 2. extract_profile ---
EXTRACT_SYSTEM = (
    "Extract facts about the user for an Indian welfare-scheme assistant. Return ONLY a JSON object "
    "containing just the keys you are sure of. Keys: name, age(int), gender{gender}, income_annual(int rupees/year; "
    "monthly x12), occupation{occupation}, land_acres(float; 1 bigha=0.625 acre), category{category}, state, district, "
    "family_size(int), children_count(int, under 18), marital_status{marital}, bpl(bool), has_jan_aadhaar(bool), "
    "is_income_tax_payer(bool), is_govt_employee(bool), disability(bool), caring_for_orphan(bool), "
    "documents(list of: {docs})."
)


def _extract_system() -> str:
    docs = ", ".join(load_rules().get("documents_catalog", {}).keys())
    return EXTRACT_SYSTEM.format(
        gender=sorted(ENUMS["gender"]), occupation=sorted(ENUMS["occupation"]),
        category=sorted(ENUMS["category"]), marital=sorted(ENUMS["marital_status"]), docs=docs,
    )


def _skip_llm_extraction(state: SaarthiState, text: str, facts: dict[str, Any]) -> bool:
    short = len(text.split()) <= 4
    if state.get("confirm_stage") and not facts and (is_affirmative(text) or is_negative(text)):
        return True
    pending = state.get("pending_field")
    if pending and pending in facts:
        return True
    if len(facts) >= 2:
        return True
    return short and bool(facts)


def _llm_extract(text: str, pending: str | None) -> dict[str, Any]:
    prompt = f"Last question topic: {pending or 'none'}\nUser message: {text}"
    try:
        return normalize_profile(get_llm().complete_json(prompt, system=_extract_system(), max_tokens=300))
    except LLMUnavailable as exc:
        log.info("LLM extraction unavailable, using heuristics only: %s", exc)
        return {}


def _expand_all_docs(facts: dict[str, Any], profile: dict[str, Any]) -> None:
    """'I have all of them' -> every document the possible schemes still need."""
    docs = facts.get("documents") or []
    if ALL_DOCS not in docs:
        return
    results = check_all(merge_profile(profile, {k: v for k, v in facts.items() if k != "documents"}))
    needed = {d for r in results if r["status"] != "not_eligible" for d in r["missing_document_ids"]}
    facts["documents"] = sorted((set(docs) - {ALL_DOCS}) | needed)


def _privacy_notice(findings: list[dict[str, str]], lang: str) -> str:
    masks = [mask_aadhaar(f["last4"]) if f["kind"] == "aadhaar" else mask_account(f["last4"]) for f in findings]
    return t("privacy", lang).format(masks=", ".join(masks)) if masks else ""


def _apply_review_edits(state: SaarthiState) -> dict[str, Any]:
    """Citizen confirmed (and maybe edited) the profile in the Review-and-edit panel."""
    override = state.get("profile_override")
    if not override:
        return {"new_facts": {}, "notice": ""}
    edited = scrub({k: v for k, v in override.items() if v not in (None, "")})
    return {"profile": {REPLACE: True, **edited}, "new_facts": {}, "notice": ""}


def extract_profile(state: SaarthiState) -> dict[str, Any]:
    if state.get("action") == "generate_pack":
        return _apply_review_edits(state)
    redaction = mask_sensitive(state.get("user_input", ""))
    findings = [*(state.get("privacy_findings") or []), *redaction.findings]
    text = strip_masks(redaction.text)
    pending = state.get("pending_field")
    facts = heuristic_extract(text, pending)
    if not _skip_llm_extraction(state, text, facts):
        facts = merge_facts(facts, _llm_extract(text, pending))
    _expand_all_docs(facts, state.get("profile") or {})
    facts.update(facts_from_findings(findings))
    log.info("Extracted facts: %s", facts)
    return {"profile": facts, "new_facts": facts, "notice": _privacy_notice(findings, _lang(state))}


def route_after_extract(state: SaarthiState) -> str:
    text = state.get("user_input", "")
    has_new = bool(state.get("new_facts"))
    stage = state.get("confirm_stage") or ""
    if state.get("action") == "generate_pack":
        return "generate_readiness_pack"
    if stage and not has_new:
        if is_negative(text):
            return "decline"
        if is_affirmative(text):
            return "review_profile" if stage == "offer" else "generate_readiness_pack"
    if stage == "review" and has_new:
        return "review_profile"
    if state.get("explanations") and not has_new:
        return "answer"
    if is_question(text) and not has_new:
        return "answer"
    return "decide_next"


# --- 3. decide_next ---
def _known_fields(profile: dict[str, Any]) -> set[str]:
    return {k for k, v in profile.items() if v is not None and k != "documents" and k not in SENSITIVE_KEYS}


def _next_field(profile: dict[str, Any], results: list[dict[str, Any]], asked: list[str]) -> str | None:
    if not _known_fields(profile):
        return None if "intro" in asked else "intro"
    priority = load_rules().get("field_priority", [])
    unknown: list[str] = []
    for r in results:
        if r["status"] == "maybe":
            unknown.extend(f for f in r["unknown_fields"] if f not in unknown)
    unknown.sort(key=lambda f: priority.index(f) if f in priority else len(priority))
    for field in unknown:
        if field not in asked:
            return field
    hopeful = any(r["status"] != "not_eligible" for r in results)
    volunteered = set(profile.get("documents") or []) - INFERRED_DOCS
    if hopeful and "documents" not in asked and not volunteered:
        return "documents"
    return None


def decide_next(state: SaarthiState) -> dict[str, Any]:
    profile = state.get("profile") or {}
    results = check_all(profile, _lang(state))
    asked = list(state.get("asked_fields") or [])
    field = _next_field(profile, results, asked) if len(asked) < MAX_QUESTIONS else None
    if field:
        return {"results": results, "pending_field": field, "asked_fields": [*asked, field]}
    return {"results": results, "pending_field": None}


def route_after_decide(state: SaarthiState) -> str:
    return "ask_question" if state.get("pending_field") else "check_eligibility"


# --- ask_question ---
def _acknowledge(facts: dict[str, Any], lang: str) -> str:
    parts = [f"{field_label(key, lang)}: {display_value(key, value, lang)}" for key, value in facts.items()]
    return f"{t('noted', lang)} - " + "; ".join(parts) if parts else ""


def _question_text(field: str, results: list[dict[str, Any]], lang: str) -> str:
    template = text_for(load_rules()["questions"].get(field, {}), lang) or field
    if field != "documents":
        return template
    needed: list[str] = []
    for r in results:
        if r["status"] != "not_eligible":
            needed.extend(d for d in r["missing_document_ids"] if d not in needed)
    return template.replace("{docs}", ", ".join(doc_label(d, lang) for d in needed))


def _phrase_with_llm(question: str, lang: str) -> str:
    if not env_bool("LLM_PHRASE_QUESTIONS", False):
        return question
    prompt = f"Rephrase this question warmly and simply in {LANG_NAME[lang]}, max 25 words, no extra info:\n{question}"
    try:
        return get_llm().complete(prompt, max_tokens=80).strip() or question
    except LLMUnavailable:
        return question


def ask_question(state: SaarthiState) -> dict[str, Any]:
    lang = _lang(state)
    field = state.get("pending_field") or "intro"
    question = _question_text(field, state.get("results") or [], lang)
    if field != "intro":
        question = _phrase_with_llm(question, lang)
    ack = _acknowledge(state.get("new_facts") or {}, lang)
    reply = f"{ack}\n\n{question}" if ack else question
    return {**_assistant(reply, state), "confirm_stage": ""}


# --- 4. check_eligibility ---
def check_eligibility(state: SaarthiState) -> dict[str, Any]:
    """Deterministic: the rules engine is the single source of truth."""
    return {"results": check_all(state.get("profile") or {}, _lang(state))}


# --- 5. explain (RAG) ---
def _gather_sources(results: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    from rag.retriever import get_retriever
    retriever = get_retriever()
    sources: dict[str, list[dict[str, Any]]] = {}
    n = 0
    for r in results:
        hits = retriever.search(f"{r['name']} eligibility required documents", scheme_id=r["scheme_id"], k=2)
        sources[r["scheme_id"]] = []
        for hit in hits:
            n += 1
            sources[r["scheme_id"]].append({
                "id": f"S{n}", "source": hit.get("source", ""), "section": hit.get("section", ""),
                "title": hit.get("title", ""), "snippet": " ".join(hit.get("text", "").split())[:350],
            })
    return sources


def _cite(srcs: list[dict[str, Any]]) -> str:
    return " " + " ".join(f"[{s['id']}]" for s in srcs) if srcs else ""


def template_explanation(r: dict[str, Any], srcs: list[dict[str, Any]], lang: str) -> str:
    if r["status"] == "eligible":
        text = f"{t('qualify', lang)}: " + "; ".join(r["matched_criteria"]) + "."
        text += (f" {t('missing_docs', lang)}: " + ", ".join(r["missing_documents"]) + "."
                 if r["missing_documents"] else f" {t('all_docs_ok', lang)}")
    elif r["status"] == "maybe":
        text = f"{t('need_info', lang)}: " + ", ".join(field_label(f, lang) for f in r["unknown_fields"]) + "."
    else:
        text = f"{t('not_because', lang)}: " + "; ".join(r["failed_criteria"]) + "."
    return text + _cite(srcs)


def _llm_explanations(
    results: list[dict[str, Any]], sources: dict[str, list[dict[str, Any]]],
    profile: dict[str, Any], lang: str,
) -> dict[str, str]:
    lines = []
    for r in results:
        lines.append(
            f"- {r['scheme_id']} | VERDICT={r['status']} | matched: {'; '.join(r['matched_criteria']) or '-'} | "
            f"failed: {'; '.join(r['failed_criteria']) or '-'} | missing docs: {', '.join(r['missing_documents']) or '-'} | "
            f"sources: {', '.join(s['id'] for s in sources.get(r['scheme_id'], []))}"
        )
    src_lines = [
        f"{s['id']} ({s['source']} / {s['section']}): {s['snippet'][:250]}"
        for srcs in sources.values() for s in srcs
    ]
    compact = {k: v for k, v in profile.items() if k != "name" and k not in SENSITIVE_KEYS}
    prompt = (
        f"Profile: {json.dumps(compact, ensure_ascii=False)}\n"
        f"Write in {LANG_NAME[lang]}. For each scheme give 1-2 simple sentences explaining the VERDICT "
        "(never change it): why they qualify or not, and which documents are missing. Cite sources as [S#]. "
        "Return JSON {scheme_id: text}.\nSchemes:\n" + "\n".join(lines) + "\nSources:\n" + "\n".join(src_lines)
    )
    system = "You explain decisions of a government rules engine. Use only the given facts and sources."
    try:
        data = get_llm().complete_json(prompt, system=system, max_tokens=700)
    except LLMUnavailable as exc:
        log.info("LLM explanation unavailable, using templates: %s", exc)
        return {}
    return {k: str(v).strip() for k, v in data.items() if isinstance(v, (str, int, float)) and str(v).strip()}


def explain(state: SaarthiState) -> dict[str, Any]:
    lang = _lang(state)
    results = state.get("results") or check_all(state.get("profile") or {}, lang)
    sources = _gather_sources(results)
    llm_text = _llm_explanations(results, sources, derive_profile(state.get("profile") or {}), lang)
    status_labels = load_rules().get("status_labels", {})
    explanations: dict[str, dict[str, Any]] = {}
    lines = [t("found", lang)]
    for r in results:
        srcs = sources.get(r["scheme_id"], [])
        text = llm_text.get(r["scheme_id"]) or template_explanation(r, srcs, lang)
        explanations[r["scheme_id"]] = {"text": text, "sources": srcs, "template": template_explanation(r, srcs, lang)}
        label = text_for(status_labels.get(r["status"], r["status"]), lang)
        lines.append(f"{STATUS_ICON[r['status']]} **{r['name']}** ({label}): {text}")
    can_pack = any(r["status"] in ("eligible", "maybe") for r in results)
    if can_pack:
        lines.append(t("offer_pack", lang))
    return {
        **_assistant("\n\n".join(lines), state),
        "explanations": explanations,
        "confirm_stage": "offer" if can_pack else "",
        "results": results,
    }


# --- follow-up Q&A over the scheme documents ---
def answer(state: SaarthiState) -> dict[str, Any]:
    lang = _lang(state)
    question = state.get("user_input", "")
    if not is_question(question):
        return _assistant(t("help", lang), state)
    from rag.retriever import get_retriever
    hits = get_retriever().search(question, k=3)
    context = "\n".join(
        f"S{i} ({h.get('source')} / {h.get('section')}): {' '.join(h['text'].split())[:400]}"
        for i, h in enumerate(hits, 1)
    )
    prompt = (
        f"Answer in {LANG_NAME[lang]} in at most 3 sentences using ONLY these sources; cite [S#]. "
        f"If the answer is not there, say so.\nSources:\n{context}\nQuestion: {question}"
    )
    try:
        reply = get_llm().complete(prompt, max_tokens=250).strip()
    except LLMUnavailable:
        top = hits[0] if hits else None
        reply = (
            f"**{top.get('title')} - {top.get('section')}** ({top.get('source')}): "
            f"{' '.join(top['text'].split())[:400]}... [S1]"
        ) if top else t("help", lang)
    pending = state.get("pending_field")
    if pending and not state.get("explanations"):
        reply += "\n\n" + _question_text(pending, state.get("results") or [], lang)
    return _assistant(reply, state)


# --- review step before the pack ---
def _review_lines(profile: dict[str, Any], lang: str) -> list[str]:
    from forms.operator_view import SHEET_FIELDS
    lines = []
    for key, _, _ in SHEET_FIELDS:
        value = profile.get(key)
        if value not in (None, "", []):
            lines.append(f"- {field_label(key, lang)}: {display_value(key, value, lang)}")
    return lines


def review_profile(state: SaarthiState) -> dict[str, Any]:
    lang = _lang(state)
    profile = state.get("profile") or {}
    reply = "\n".join([t("review_intro", lang), *_review_lines(profile, lang), "", t("review_ask", lang)])
    return {**_assistant(reply, state), "confirm_stage": "review", "results": check_all(profile, lang)}


# --- 6. generate_readiness_pack ---
def _refresh_explanations(state: SaarthiState, results: list[dict[str, Any]], lang: str) -> dict[str, Any]:
    """After review edits, re-template explanations whose verdict changed (no extra LLM call)."""
    previous = {r["scheme_id"]: r["status"] for r in state.get("results") or []}
    explanations = dict(state.get("explanations") or {})
    for r in results:
        old = explanations.get(r["scheme_id"])
        if old and previous.get(r["scheme_id"]) != r["status"]:
            text = template_explanation(r, old.get("sources", []), lang)
            explanations[r["scheme_id"]] = {**old, "text": text, "template": text}
    return explanations


def generate_readiness_pack(state: SaarthiState) -> dict[str, Any]:
    from forms.readiness_pack import build_pack
    lang = _lang(state)
    profile = state.get("profile") or {}
    results = check_all(profile, lang)
    try:
        pack = build_pack(profile, results, lang)
    except Exception:  # noqa: BLE001
        log.exception("Readiness pack generation failed")
        return {**_assistant(t("pack_failed", lang), state), "confirm_stage": ""}
    return {
        **_assistant(t("pack_ready", lang), state),
        "pack": pack,
        "results": results,
        "confirm_stage": "",
        "profile_confirmed": True,
        "explanations": _refresh_explanations(state, results, lang),
    }


def decline(state: SaarthiState) -> dict[str, Any]:
    lang = _lang(state)
    if state.get("confirm_stage") == "review":
        return {**_assistant(t("review_change", lang), state), "confirm_stage": "review"}
    return {**_assistant(t("declined", lang), state), "confirm_stage": ""}
