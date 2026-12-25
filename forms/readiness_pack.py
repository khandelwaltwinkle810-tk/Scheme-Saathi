"""Application Readiness Pack - what the citizen carries to the e-Mitra counter.

Saarthi does not (and cannot) submit applications: portals need the citizen's
Aadhaar OTP / consent. The pack prepares them instead: likely-eligible schemes
(decided by the rules engine), a per-scheme document checklist with where to
get missing documents, and next steps.

    build_pack(profile, results, lang) -> dict
    render_pdf(pack) -> bytes   (PyMuPDF Story + bundled Noto fonts, 1-2 pages)
    render_text(pack) -> str    (plain text for WhatsApp)
"""
from __future__ import annotations

import html
import io
import json
import logging
import re
from datetime import date
from functools import lru_cache
from typing import Any

from config import DOC_SOURCES_PATH, FONTS_DIR
from eligibility.labels import display_value, doc_label, field_label, value_label
from eligibility.rules import check_all, derive_profile, text_for
from privacy import scrub

log = logging.getLogger(__name__)

MAX_PAGES = 2
LATIN_FONT, LATIN_BOLD = "NotoSans-Regular.ttf", "NotoSans-Bold.ttf"
DEVA_FONT, DEVA_BOLD = "NotoSansDevanagari-Regular.ttf", "NotoSansDevanagari-Bold.ttf"

TEXT: dict[str, dict[str, str]] = {
    "title": {"en": "Application Readiness Pack", "hi": "आवेदन तैयारी पैक"},
    "subtitle": {
        "en": "Personal preparation checklist - this is not a government form and nothing has been submitted.",
        "hi": "व्यक्तिगत तैयारी सूची - यह सरकारी फॉर्म नहीं है और कहीं भी आवेदन जमा नहीं किया गया है।",
    },
    "prepared_on": {"en": "Prepared on", "hi": "तैयार करने की तारीख"},
    "about": {"en": "About you", "hi": "आपकी जानकारी"},
    "eligible": {"en": "Schemes you are likely eligible for", "hi": "योजनाएँ जिनके लिए आप संभवतः पात्र हैं"},
    "maybe": {"en": "Might qualify - information still needed", "hi": "शायद पात्र - यह जानकारी अभी चाहिए"},
    "checklist": {"en": "Document checklist", "hi": "दस्तावेज़ सूची"},
    "next_steps": {"en": "Next steps", "hi": "आगे क्या करें"},
    "why": {"en": "Why", "hi": "क्यों"},
    "apply_at": {"en": "Where to apply", "hi": "कहाँ आवेदन करें"},
    "benefit": {"en": "Benefit", "hi": "लाभ"},
    "need": {"en": "Need", "hi": "चाहिए"},
    "have": {"en": "have", "hi": "है"},
    "missing": {"en": "missing", "hi": "नहीं है"},
    "get_from": {"en": "Get it from", "hi": "कहाँ से बनवाएँ"},
    "see_above": {"en": "see above", "hi": "ऊपर देखें"},
    "none_eligible": {"en": "No scheme is confirmed yet from the details given.",
                      "hi": "दी गई जानकारी से अभी कोई योजना पक्की नहीं हुई।"},
    "not_provided": {"en": "-", "hi": "-"},
    "no_land": {"en": "No land", "hi": "ज़मीन नहीं"},
    "ask_emitra": {"en": "Ask at your nearest e-Mitra kiosk or the concerned department.",
                   "hi": "नजदीकी ई-मित्र कियोस्क या संबंधित विभाग में पूछें।"},
    "verify": {"en": "Verify with the department", "hi": "विभाग से पुष्टि करें"},
    "disclaimer": {"en": "Guidance only. Final eligibility is decided by the department.",
                   "hi": "केवल मार्गदर्शन के लिए। अंतिम पात्रता का निर्णय संबंधित विभाग करता है।"},
    "income_band": {"en": "Income band", "hi": "आय वर्ग"},
    "land_holding": {"en": "Land holding", "hi": "ज़मीन"},
    "step_collect": {
        "en": "Get the missing documents first: {docs}. The checklist shows where to get each one.",
        "hi": "पहले ये दस्तावेज़ बनवाएँ: {docs}। हर दस्तावेज़ कहाँ से मिलेगा, यह सूची में लिखा है।",
    },
    "step_visit": {
        "en": "Take this pack with the ORIGINAL documents (and one photocopy of each) to your nearest e-Mitra kiosk.",
        "hi": "यह पैक और सभी मूल दस्तावेज़ (हर एक की एक फोटोकॉपी के साथ) लेकर नजदीकी ई-मित्र कियोस्क जाएँ।",
    },
    "step_ask": {
        "en": "Ask the operator to check and start your application for: {schemes}.",
        "hi": "ऑपरेटर से इन योजनाओं के आवेदन की जाँच करके शुरू करने को कहें: {schemes}।",
    },
    "step_maybe": {
        "en": "Also carry proof of: {fields} - this decides {schemes}.",
        "hi": "इनका प्रमाण भी साथ रखें: {fields} - इससे {schemes} तय होगी।",
    },
    "step_otp": {
        "en": "Keep your Aadhaar-linked mobile phone with you - your consent is given by OTP at the counter.",
        "hi": "आधार से जुड़ा मोबाइल फोन साथ रखें - काउंटर पर आपकी सहमति OTP से ली जाती है।",
    },
    "step_receipt": {
        "en": "Ask for the acknowledgement / application number and keep it safe.",
        "hi": "पावती / आवेदन संख्या ज़रूर लें और संभाल कर रखें।",
    },
    "step_none": {
        "en": "No scheme matched yet. Ask at e-Mitra about other schemes you may qualify for.",
        "hi": "अभी कोई योजना मेल नहीं खाई। ई-मित्र पर दूसरी योजनाओं के बारे में पूछें।",
    },
}

INCOME_BANDS: list[tuple[float, dict[str, str]]] = [
    (48000, {"en": "Up to ₹48,000 / year", "hi": "₹48,000 / वर्ष तक"}),
    (100000, {"en": "₹48,001 - ₹1 lakh / year", "hi": "₹48,001 - ₹1 लाख / वर्ष"}),
    (250000, {"en": "₹1 - 2.5 lakh / year", "hi": "₹1 - 2.5 लाख / वर्ष"}),
    (500000, {"en": "₹2.5 - 5 lakh / year", "hi": "₹2.5 - 5 लाख / वर्ष"}),
    (float("inf"), {"en": "Above ₹5 lakh / year", "hi": "₹5 लाख / वर्ष से अधिक"}),
]
ACRES_PER_BIGHA = 0.625


def tr(key: str, lang: str) -> str:
    return TEXT[key].get(lang, TEXT[key]["en"])


@lru_cache(maxsize=1)
def load_doc_sources() -> dict[str, Any]:
    if not DOC_SOURCES_PATH.exists():
        log.warning("%s not found - using generic 'ask at e-Mitra' guidance", DOC_SOURCES_PATH)
        return {}
    with DOC_SOURCES_PATH.open(encoding="utf-8") as fh:
        return json.load(fh)


def where_to_get(doc_id: str, lang: str) -> str:
    entry = load_doc_sources().get("documents", {}).get(doc_id)
    return text_for(entry["where"], lang) if entry else tr("ask_emitra", lang)


def where_to_apply(scheme_id: str, lang: str) -> str:
    entry = load_doc_sources().get("apply_at", {}).get(scheme_id)
    return text_for(entry["where"], lang) if entry else tr("ask_emitra", lang)


def income_band(income: Any, lang: str) -> str:
    if not isinstance(income, (int, float)):
        return tr("not_provided", lang)
    return next(text_for(label, lang) for limit, label in INCOME_BANDS if income <= limit)


def land_holding(acres: Any, lang: str) -> str:
    if not isinstance(acres, (int, float)):
        return tr("not_provided", lang)
    if acres <= 0:
        return tr("no_land", lang)
    unit, bigha_unit = ("एकड़", "बीघा") if lang == "hi" else ("acres", "bigha")
    return f"{acres:g} {unit} (~{acres / ACRES_PER_BIGHA:.1f} {bigha_unit})"


def _summary(p: dict[str, Any], lang: str) -> list[dict[str, str]]:
    def row(key: str, label: str, value: str) -> dict[str, str]:
        return {"key": key, "label": label, "value": value or tr("not_provided", lang)}
    return [
        row("name", field_label("name", lang), str(p.get("name") or "")),
        row("age", field_label("age", lang), str(p["age"]) if p.get("age") is not None else ""),
        row("district", field_label("district", lang), display_value("district", p.get("district"), lang)),
        row("category", field_label("category", lang), value_label(p["category"], lang) if p.get("category") else ""),
        row("occupation", field_label("occupation", lang), value_label(p["occupation"], lang) if p.get("occupation") else ""),
        row("income_band", tr("income_band", lang), income_band(p.get("income_annual"), lang)),
        row("land_holding", tr("land_holding", lang), land_holding(p.get("land_acres"), lang)),
    ]


def _checklist(r: dict[str, Any], have: set[str], lang: str) -> dict[str, Any]:
    docs = []
    for doc_id in r.get("required_document_ids") or []:
        missing = doc_id not in have
        docs.append({
            "doc_id": doc_id, "label": doc_label(doc_id, lang),
            "status": "missing" if missing else "have",
            "where": where_to_get(doc_id, lang) if missing else "",
            "verify": missing,
        })
    return {"scheme_id": r["scheme_id"], "name": r["name"], "status": r["status"], "documents": docs}


def _next_steps(
    eligible: list[dict[str, Any]], maybe: list[dict[str, Any]],
    missing_docs: list[str], lang: str,
) -> list[str]:
    if not eligible and not maybe:
        return [tr("step_none", lang)]
    steps = []
    if missing_docs:
        steps.append(tr("step_collect", lang).format(docs=", ".join(doc_label(d, lang) for d in missing_docs)))
    steps.append(tr("step_visit", lang))
    if eligible:
        steps.append(tr("step_ask", lang).format(schemes=", ".join(e["name"] for e in eligible)))
    if maybe:
        fields = list(dict.fromkeys(f for m in maybe for f in m["missing_info"]))
        steps.append(tr("step_maybe", lang).format(fields=", ".join(fields), schemes=", ".join(m["name"] for m in maybe)))
    steps += [tr("step_otp", lang), tr("step_receipt", lang)]
    return steps


def _build_single_pack(p: dict[str, Any], eligibility_results: list[dict[str, Any]], lang: str) -> dict[str, Any]:
    have = set(p.get("documents") or [])
    ordered = list(enumerate(eligibility_results))
    eligible_results = [
        r for _, r in sorted(
            ((i, r) for i, r in ordered if r["status"] == "eligible"),
            key=lambda item: (len(item[1]["missing_document_ids"]), item[0]),
        )
    ]
    maybe_results = [r for _, r in ordered if r["status"] == "maybe"]
    eligible = [
        {
            "rank": n, "scheme_id": r["scheme_id"], "name": r["name"], "benefit": r.get("benefit", ""),
            "why": list(r["matched_criteria"]), "apply_at": where_to_apply(r["scheme_id"], lang),
            "missing_documents": list(r["missing_documents"]),
        }
        for n, r in enumerate(eligible_results, 1)
    ]
    maybe = [
        {
            "scheme_id": r["scheme_id"], "name": r["name"], "benefit": r.get("benefit", ""),
            "missing_fields": list(r["unknown_fields"]),
            "missing_info": [field_label(f, lang) for f in r["unknown_fields"]],
            "apply_at": where_to_apply(r["scheme_id"], lang),
        }
        for r in maybe_results
    ]
    checklist = [_checklist(r, have, lang) for r in [*eligible_results, *maybe_results]]
    missing_ids = list(dict.fromkeys(
        d["doc_id"] for c in checklist for d in c["documents"] if d["status"] == "missing"
    ))
    return {
        "title": tr("title", lang), "language": lang, "generated_on": date.today().isoformat(),
        "citizen": _summary(p, lang), "eligible": eligible, "maybe": maybe, "checklist": checklist,
        "missing_document_ids": missing_ids, "next_steps": _next_steps(eligible, maybe, missing_ids, lang),
        "disclaimer": tr("disclaimer", lang),
    }


def build_pack(profile: dict[str, Any], eligibility_results: list[dict[str, Any]], language: str = "en") -> dict[str, Any]:
    """Assemble the pack (with a companion pack in the other language for bilingual PDFs)."""
    lang = "hi" if language == "hi" else "en"
    other_lang = "en" if lang == "hi" else "hi"
    p = derive_profile(profile or {})
    pack = _build_single_pack(p, eligibility_results, lang)
    pack["other_pack"] = _build_single_pack(p, check_all(p, other_lang), other_lang)
    return scrub(pack)


# --- plain text (WhatsApp) ---
def _doc_lines(pack: dict[str, Any], bullet_have: str, bullet_missing: str) -> list[str]:
    lang = pack["language"]
    lines: list[str] = []
    seen: set[str] = set()
    for item in pack["checklist"]:
        lines.append(f"{item['name']}:")
        for d in item["documents"]:
            if d["status"] == "have":
                lines.append(f"  {bullet_have} {d['label']} - {tr('have', lang)}")
                continue
            where = d["where"] if d["doc_id"] not in seen else tr("see_above", lang)
            seen.add(d["doc_id"])
            lines.append(f"  {bullet_missing} {d['label']} - {tr('missing', lang)}. {tr('get_from', lang)}: {where}")
    return lines


def render_text(pack: dict[str, Any]) -> str:
    lang = pack["language"]
    out = [f"*Saarthi - {pack['title']}*", f"{tr('prepared_on', lang)}: {pack['generated_on']}", ""]
    out += [" | ".join(f"{c['label']}: {c['value']}" for c in pack["citizen"]), ""]
    out.append(f"*{tr('eligible', lang)}*")
    if not pack["eligible"]:
        out.append(tr("none_eligible", lang))
    for e in pack["eligible"]:
        out.append(f"{e['rank']}. {e['name']} - {e['benefit']}")
        out.append(f"   {tr('why', lang)}: {'; '.join(e['why'])}")
        out.append(f"   {tr('apply_at', lang)}: {e['apply_at']}")
    if pack["maybe"]:
        out += ["", f"*{tr('maybe', lang)}*"]
        out += [f"- {m['name']}: {tr('need', lang)} {', '.join(m['missing_info'])}" for m in pack["maybe"]]
    if pack["checklist"]:
        out += ["", f"*{tr('checklist', lang)}* ({tr('verify', lang)})"]
        out += _doc_lines(pack, "✓", "✗")
    out += ["", f"*{tr('next_steps', lang)}*"]
    out += [f"{i}. {s}" for i, s in enumerate(pack["next_steps"], 1)]
    out += ["", f"_{pack['disclaimer']}_"]
    return scrub("\n".join(out))


# --- PDF ---
DEVA_RUN = re.compile(r"[\u0900-\u097F\u200c\u200d]+(?:[\s,.।\-/()]+[\u0900-\u097F\u200c\u200d]+)*")


def _h(text: Any) -> str:
    """HTML-escape and wrap Devanagari runs so they use the Devanagari font."""
    text = str(text)
    out, pos = [], 0
    for m in DEVA_RUN.finditer(text):
        out.append(html.escape(text[pos:m.start()]))
        out.append(f'<span class="d">{html.escape(m.group(0))}</span>')
        pos = m.end()
    out.append(html.escape(text[pos:]))
    return "".join(out)


def _css(size: float) -> str:
    return f"""
@font-face {{font-family: latin; src: url({LATIN_FONT});}}
@font-face {{font-family: latin; font-weight: bold; src: url({LATIN_BOLD});}}
@font-face {{font-family: deva; src: url({DEVA_FONT});}}
@font-face {{font-family: deva; font-weight: bold; src: url({DEVA_BOLD});}}
body {{font-family: latin; font-size: {size}pt; color: #222222; line-height: 1.3;}}
.d {{font-family: deva;}}
.brand {{font-size: {size + 7}pt; font-weight: bold; color: #b45309; margin: 0;}}
.sub {{font-size: {size - 1}pt; color: #666666; margin: 2pt 0 6pt 0;}}
h2 {{font-size: {size + 2}pt; color: #1f4e79; margin: 9pt 0 3pt 0; border-bottom: 1px solid #d0d7de;}}
p {{margin: 1.5pt 0;}}
.summary {{background-color: #f6f8fa; padding: 4pt;}}
.sname {{font-weight: bold; margin-top: 5pt;}}
.benefit {{color: #15803d; font-weight: normal;}}
.have {{color: #15803d;}}
.miss {{color: #b91c1c;}}
.where {{color: #555555; font-size: {size - 1}pt; margin-left: 14pt;}}
.ind {{margin-left: 12pt;}}
ol {{margin: 2pt 0 0 0;}}
.disc {{margin-top: 10pt; font-size: {size - 1}pt; color: #555555; font-style: italic;}}
"""


def _html(pack: dict[str, Any]) -> str:
    lang = pack["language"]
    parts = [
        f'<p class="brand">Saarthi - {_h(pack["title"])}</p>',
        f'<p class="sub">{_h(tr("prepared_on", lang))}: {pack["generated_on"]} &#183; {_h(tr("subtitle", lang))}</p>',
        f'<h2>{_h(tr("about", lang))}</h2>',
        '<p class="summary">' + " &#160;|&#160; ".join(
            f"{_h(c['label'])}: <b>{_h(c['value'])}</b>" for c in pack["citizen"]
        ) + "</p>",
        f'<h2>{_h(tr("eligible", lang))}</h2>',
    ]
    if not pack["eligible"]:
        parts.append(f'<p>{_h(tr("none_eligible", lang))}</p>')
    for e in pack["eligible"]:
        parts.append(
            f'<p class="sname">{e["rank"]}. {_h(e["name"])} '
            f'<span class="benefit">- {_h(e["benefit"])}</span></p>'
        )
        parts.append(f'<p class="ind"><b>{_h(tr("why", lang))}:</b> {_h("; ".join(e["why"]))}</p>')
        parts.append(f'<p class="ind"><b>{_h(tr("apply_at", lang))}:</b> {_h(e["apply_at"])}</p>')
    if pack["maybe"]:
        parts.append(f'<h2>{_h(tr("maybe", lang))}</h2>')
        parts += [
            f'<p>&#8226; <b>{_h(m["name"])}:</b> {_h(tr("need", lang))} {_h(", ".join(m["missing_info"]))}</p>'
            for m in pack["maybe"]
        ]
    if pack["checklist"]:
        parts.append(f'<h2>{_h(tr("checklist", lang))}</h2>')
        seen: set[str] = set()
        for item in pack["checklist"]:
            parts.append(f'<p class="sname">{_h(item["name"])}</p>')
            for d in item["documents"]:
                if d["status"] == "have":
                    parts.append(f'<p class="ind have">[x] {_h(d["label"])} - {_h(tr("have", lang))}</p>')
                    continue
                parts.append(f'<p class="ind miss">[ ] &#160;<b>{_h(d["label"])}</b> - {_h(tr("missing", lang))}</p>')
                where = d["where"] + f" ({tr('verify', lang)})" if d["doc_id"] not in seen else tr("see_above", lang)
                seen.add(d["doc_id"])
                parts.append(f'<p class="where">{_h(tr("get_from", lang))}: {_h(where)}</p>')
    parts.append(f'<h2>{_h(tr("next_steps", lang))}</h2><ol>')
    parts += [f"<li>{_h(s)}</li>" for s in pack["next_steps"]]
    parts.append("</ol>")
    parts.append(f'<p class="disc">{_h(pack["disclaimer"])}</p>')
    return "<html><body>" + "\n".join(parts) + "</body></html>"


def _fitz() -> Any:
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz  # type: ignore[no-redef]
    return fitz


def _place_story(writer: Any, story: Any, mediabox: Any, where: Any, max_pages: int) -> int:
    more, pages = True, 0
    while more and pages < max_pages:
        device = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(device)
        writer.end_page()
        pages += 1
    return pages


def _render(packs: list[dict[str, Any]], size: float) -> tuple[bytes, int]:
    fitz = _fitz()
    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)
    mediabox = fitz.paper_rect("a4")
    where = mediabox + (40, 36, -40, -44)
    archive = fitz.Archive(str(FONTS_DIR))
    css = _css(size)
    max_per_lang = 0
    for pack in packs:
        story = fitz.Story(html=_html(pack), user_css=css, archive=archive)
        pages = _place_story(writer, story, mediabox, where, MAX_PAGES + 2)
        max_per_lang = max(max_per_lang, pages)
    writer.close()
    doc = fitz.open("pdf", buf.getvalue())
    for page in doc:
        footer = f"Scheme Saathi readiness pack (Hindi + English) - not a government form - page {page.number + 1}/{doc.page_count}"
        page.insert_text((40, mediabox.height - 22), footer, fontsize=7, fontname="helv", color=(0.45, 0.45, 0.45))
    doc.set_metadata({"title": f"Scheme Saathi - {TEXT['title']['en']} / {TEXT['title']['hi']}", "creator": "Saarthi", "producer": "PyMuPDF"})
    data = doc.tobytes(garbage=3, deflate=True)
    doc.close()
    return data, max_per_lang


def render_pdf(pack: dict[str, Any], bilingual: bool = True) -> bytes:
    """Render the pack to PDF bytes (both Hindi and English by default); shrinks font to fit <= 2 pages per language."""
    missing = [f for f in (LATIN_FONT, LATIN_BOLD, DEVA_FONT, DEVA_BOLD) if not (FONTS_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(f"Fonts missing in {FONTS_DIR}: {', '.join(missing)}. Run: python download_fonts.py")
    packs = [pack]
    if bilingual and pack.get("other_pack"):
        packs.append(pack["other_pack"])
    data = b""
    for size in (10.0, 9.0, 8.2, 7.5):
        data, max_per_lang = _render(packs, size)
        if max_per_lang <= MAX_PAGES:
            break
        log.info("Readiness pack used %d pages per language at %.1fpt; shrinking", max_per_lang, size)
    return data
