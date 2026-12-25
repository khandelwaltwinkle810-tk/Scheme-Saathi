"""Scheme saathi - Streamlit UI. Run: streamlit run app.py

Scheme saathi is a preparation layer: it never submits anything to a government portal.
The citizen takes the Readiness Pack to an e-Mitra kiosk, where the operator applies
with the citizen's consent (Aadhaar OTP etc.).
"""

from __future__ import annotations

import hashlib
import html
import json
import time
import urllib.parse
import uuid
from typing import Any

import pandas as pd
import streamlit as st

from config import setup_logging

setup_logging()

from agent.graph import get_state, run_turn  # noqa: E402
from agent.heuristics import DOC_IDS  # noqa: E402
from eligibility.labels import display_value, doc_label, field_label, status_label  # noqa: E402
from eligibility.rules import RulesNotFoundError, check_all, load_rules  # noqa: E402
from forms.operator_view import build_operator_sheet, generate_qr  # noqa: E402
from forms.profile_edit import editable_rows, parse_edits  # noqa: E402
from forms.readiness_pack import build_pack, render_pdf, render_text  # noqa: E402
from llm import get_llm  # noqa: E402
from privacy import scrub  # noqa: E402
import voice  # noqa: E402

COUNTER_MINUTES = 20  # assumed manual interview time at the e-Mitra counter
STATUS_COLORS = {"eligible": "#e6f4ea", "maybe": "#fff4e0", "not_eligible": "#fdecea"}
STATUS_ORDER = {"eligible": 0, "maybe": 1, "not_eligible": 2}
LANG_OPTIONS = {"Auto": "auto", "हिन्दी": "hi", "English": "en"}
MODES = ["Citizen", "e-Mitra Operator"]
SESSION_KEYS = ("thread_id", "started_at", "audio", "last_audio_idx", "last_mic_id", "pdf_cache")


st.set_page_config(page_title="Scheme Saathi", page_icon="🪔", layout="wide")

CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.4rem; padding-bottom: 6rem; max-width: 1320px;}
.hero {background: linear-gradient(120deg, #0b3c5d 0%, #1d6fa3 100%); color: #fff;
       padding: 1.1rem 1.6rem; border-radius: 14px; margin-bottom: 1rem;}
.hero h1 {color: #fff; font-size: 1.65rem; margin: 0; padding: 0;}
.hero h1 small {font-weight: 400; opacity: .8; font-size: 1.1rem;}
.hero p {margin: .3rem 0 0; opacity: .9; font-size: .95rem;}
.badge {display: inline-block; background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.3);
        border-radius: 999px; padding: .12rem .7rem; margin: .55rem .4rem 0 0; font-size: .76rem;}
.pill {display: inline-block; padding: .1rem .65rem; border-radius: 999px; font-size: .74rem;
       font-weight: 600; white-space: nowrap;}
.pill-eligible {background: #e6f4ea; color: #1e7e34;}
.pill-maybe {background: #fff4e0; color: #a15c00;}
.pill-not_eligible {background: #fdecea; color: #b3261e;}
.scheme-title {display: flex; justify-content: space-between; align-items: center; gap: .6rem;
               font-weight: 600; font-size: 1rem;}
.meta {font-size: .82rem; color: #5f6b7a; margin-top: .25rem;}
.side-row {display: flex; justify-content: space-between; align-items: center; gap: .5rem;
           padding: .35rem 0; border-bottom: 1px solid #dde4ec; font-size: .84rem;}
.section-title {font-size: .78rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
                color: #5f6b7a; margin: .6rem 0 .3rem;}
div[data-testid="stMetric"] {background: #fff; border: 1px solid #e3e8ef; border-radius: 12px;
                              padding: .75rem 1rem; box-shadow: 0 1px 2px rgba(16,24,40,.04);}
div[data-testid="stMetricLabel"] p {font-size: .82rem; color: #5f6b7a;}
div[data-testid="stVerticalBlockBorderWrapper"] {background: #fff; border-radius: 12px;}
section[data-testid="stSidebar"] div[data-testid="stVerticalBlockBorderWrapper"] {background: transparent;}
</style>
"""


def L(lang: str, en: str, hi: str) -> str:
    return hi if lang == "hi" else en


def pill(status: str, lang: str) -> str:
    return f'<span class="pill pill-{status}">{html.escape(status_label(status, lang))}</span>'


def section_title(text: str) -> None:
    st.markdown(f'<div class="section-title">{html.escape(text)}</div>', unsafe_allow_html=True)


def render_header(subtitle: str, badges: list[str]) -> None:
    chips = "".join(f'<span class="badge">{html.escape(b)}</span>' for b in badges)
    st.markdown(
        f'<div class="hero"><h1>🪔 Scheme Saathi <small>	स्कीम साथी</small></h1>'
        f'<p>{html.escape(subtitle)}</p>{chips}</div>',
        unsafe_allow_html=True,
    )


def digest(obj: Any) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:12]


# --- session ----------------------------------------------------------------
def init_session() -> None:
    ss = st.session_state
    ss.setdefault("thread_id", str(uuid.uuid4()))
    ss.setdefault("started_at", time.time())
    ss.setdefault("audio", {})          # message index -> audio bytes
    ss.setdefault("last_audio_idx", -1)
    ss.setdefault("last_mic_id", None)
    ss.setdefault("pdf_cache", {})      # pack digest -> PDF bytes


def reset_session() -> None:
    for key in SESSION_KEYS:
        st.session_state.pop(key, None)


def ui_lang() -> str:
    return LANG_OPTIONS[st.session_state.get("lang_choice", "Auto")]


def handle_input(
    text: str, action: str = "", profile_override: dict[str, Any] | None = None, lang_override: str | None = None,
) -> None:
    text = (text or "").strip()
    if not text and not action:
        return
    chosen_lang = lang_override if ui_lang() == "auto" and lang_override in ("hi", "en") else ui_lang()
    with st.spinner(L(chosen_lang, "Scheme Saathi is thinking...", "सारथी सोच रहा है...")):
        state = run_turn(st.session_state.thread_id, text, chosen_lang, action, profile_override)
    if st.session_state.get("speak") and state.get("reply"):
        audio = voice.synthesize(state["reply"], state.get("language", "en"))
        if audio:
            idx = len(state.get("messages", [])) - 1
            st.session_state.audio[idx] = audio
            st.session_state.last_audio_idx = idx
    st.rerun()


# --- shared widgets ---------------------------------------------------------
def render_profile(profile: dict[str, Any], lang: str) -> None:
    section_title(L(lang, "Your profile", "आपकी जानकारी"))
    if not profile:
        st.caption(L(lang, "Nothing yet - start chatting.", "अभी कोई जानकारी नहीं।"))
        return
    rows = [{"Field": field_label(k, lang), "Value": display_value(k, v, lang)} for k, v in profile.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def render_status_list(results: list[dict[str, Any]], lang: str) -> None:
    """Compact green / amber / red scheme list for the sidebar."""
    section_title(L(lang, "Eligibility", "पात्रता"))
    rows = "".join(
        f'<div class="side-row"><span>{html.escape(r["name"])}</span>{pill(r["status"], lang)}'
        f'</div>'
        for r in sorted(results, key=lambda r: STATUS_ORDER.get(r["status"], 3))
    )
    st.markdown(rows, unsafe_allow_html=True)
    st.caption(L(lang, "Decided by a rules engine, not the AI model. Guidance only.",
                 "पात्रता नियम-इंजन तय करता है, AI नहीं। यह केवल मार्गदर्शन है।"))


def render_eligibility_table(results: list[dict[str, Any]], lang: str) -> None:
    df = pd.DataFrame([
        {
            "Scheme": r["name"],
            "Status": status_label(r["status"], lang),
            "Missing docs": ", ".join(r["missing_documents"]) or "-",
            "_status": r["status"],
        }
        for r in results
    ])
    colors = df.pop("_status").map(STATUS_COLORS)

    def color_rows(row: pd.Series) -> list[str]:
        return [f"background-color: {colors[row.name]}; color: #1f2937"] * len(row)

    st.dataframe(df.style.apply(color_rows, axis=1), hide_index=True, width="stretch")
    st.caption(L(lang, "Decided by a deterministic rules engine - never by the AI model. Guidance only.",
                 "पात्रता नियम-इंजन तय करता है, AI नहीं। यह केवल मार्गदर्शन है।"))


def render_checklist(pack: dict[str, Any], lang: str) -> None:
    if not pack["checklist"]:
        st.caption(L(lang, "No eligible or 'maybe' schemes yet.", "अभी कोई पात्र / संभावित योजना नहीं।"))
        return
    for item in pack["checklist"]:
        st.markdown(f'<div class="scheme-title"><span>{html.escape(item["name"])}</span>'
                    f'{pill(item["status"], lang)}</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([
            {
                L(lang, "Document", "दस्तावेज़"): d["label"],
                L(lang, "Status", "स्थिति"): ("✅ " if d["status"] == "have" else "❌ ")
                + (L(lang, "Have", "है") if d["status"] == "have" else L(lang, "Missing", "नहीं है")),
                L(lang, "Where to get it (verify with the department)", "कहाँ से बनवाएँ (विभाग से पुष्टि करें)"
                  ): d["where"],
            }
            for d in item["documents"]
        ]), hide_index=True, width="stretch")


def missing_doc_count(results: list[dict[str, Any]]) -> int:
    return len({d for r in results if r["status"] in ("eligible", "maybe") for d in r["missing_documents"]})


def render_metrics(results: list[dict[str, Any]], lang: str, has_profile: bool) -> None:
    elapsed = (time.time() - st.session_state.started_at) / 60
    saved = max(0.0, COUNTER_MINUTES - elapsed)
    eligible = sum(r["status"] == "eligible" for r in results) if has_profile else 0
    c1, c2, c3 = st.columns(3)
    c1.metric(L(lang, "Estimated counter time saved", "काउंटर पर अनुमानित समय की बचत"), f"{saved:.0f} min",
              delta=f"{elapsed:.1f} min {L(lang, 'session', 'सत्र')}", delta_color="off")
    c2.metric(L(lang, "Schemes you qualify for", "पात्र योजनाएँ"), f"{eligible} / {len(results)}")
    c3.metric(L(lang, "Documents flagged missing", "कमी वाले दस्तावेज़"),
              missing_doc_count(results) if has_profile else 0)
    st.caption(L(lang, f"Assumption: a manual eligibility interview at the counter takes about "
                 f"{COUNTER_MINUTES} min; "
                 f"saving = that minus the measured Scheme Saathi session time. Illustrative estimate only.",
                 f"अनुमान: काउंटर पर हाथ से पूछताछ में लगभग {COUNTER_MINUTES} मिनट लगते हैं; बचत = उसमें "
                 f"से "
                 f"सारथी सत्र का मापा गया समय। यह केवल अनुमान है।"))


# --- sidebar ----------------------------------------------------------------
def render_sidebar(state: dict[str, Any], lang: str) -> list[dict[str, Any]]:
    with st.sidebar:
        st.markdown("## 🪔 Scheme Saathi")
        st.caption(L(lang, "Welfare scheme eligibility assistant", "कल्याण योजना पात्रता सहायक"))
        st.radio("Mode / मोड़", MODES, key="mode", horizontal=True)
        st.radio("Language / भाषा", list(LANG_OPTIONS), key="lang_choice", horizontal=True)
        with st.expander(L(lang, "Voice settings", "आवाज़ सेटिंग")):
            st.toggle("Speak replies aloud", key="speak", value=False)
            st.radio("Speech recognition", ["Whisper (local)", "Browser"], key="stt_engine")
        profile = state.get("profile") or {}
        results = check_all(profile, lang)
        st.divider()
        render_profile(profile, lang)
        if profile:
            render_status_list(results, lang)
        st.divider()
        with st.expander(L(lang, "System status", "सिस्टम स्थिति")):
            llm = get_llm()
            last_source = getattr(llm, "last_source", "cache/live" if llm.online else "offline")
            st.caption(f"LLM: `{llm.status}`  \nLast call: `{last_source}`")
            if st.button("Test LLM connection", width="stretch"):
                with st.spinner("Calling the LLM..."):
                    if hasattr(llm, "ping"):
                        ok, msg = llm.ping()
                    else:
                        try:
                            reply = llm.complete("Reply with OK.", max_tokens=10)
                            ok, msg = True, f"Connected: {reply.strip()}"
                        except Exception as exc:  # noqa: BLE001
                            ok, msg = False, str(exc)
                (st.success if ok else st.error)(msg)
        if st.button("↻ " + L(lang, "New conversation", "नई बातचीत"), width="stretch"):
            reset_session()
            st.rerun()
        return results


# --- citizen mode -----------------------------------------------------------
def render_chat(state: dict[str, Any], lang: str) -> None:
    messages = state.get("messages") or []
    if not messages:
        with st.chat_message("assistant", avatar="🪔"):
            st.markdown("**Namaste! 🙏** Tell me a little about yourself - age, district, work and yearly income. "
                        "You can type or use the mic, in Hindi or English.\n\n"
                        "नमस्ते! अपनी उम्र, जिला, काम और सालाना आय के बारे में बताइए।")
            st.caption("🔒 Please don't share full Aadhaar or bank numbers / पूरा आधार या बैंक नंबर न लिखें")
    for i, msg in enumerate(messages):
        with st.chat_message(msg["role"], avatar="🪔" if msg["role"] == "assistant" else "👤"):
            st.markdown(msg["content"])
            if i in st.session_state.audio:
                data = st.session_state.audio[i]
                st.audio(data, format=voice.audio_mime(data), autoplay=i == st.session_state.last_audio_idx)
    st.session_state.last_audio_idx = -1  # autoplay only once


def render_mic(lang: str) -> None:
    """Mic input. Whisper first; browser SpeechRecognition as a fallback; typing always works."""
    try:
        from streamlit_mic_recorder import mic_recorder, speech_to_text
    except ImportError:
        st.caption("🎙️ Voice unavailable (streamlit-mic-recorder not installed) - please type.")
        return
    stt_lang = {"hi": "hi", "en": "en"}.get(ui_lang())
    use_whisper = st.session_state.get("stt_engine", "Whisper (local)").startswith("Whisper") and voice.whisper_available()
    if use_whisper:
        rec = mic_recorder(start_prompt="🎙️ Speak", stop_prompt="⏹ Stop", just_once=True,
                           key="mic_whisper")
        if rec and rec.get("id") != st.session_state.last_mic_id:
            st.session_state.last_mic_id = rec.get("id")
            suffix = f".{rec.get('format') or 'webm'}"
            with st.spinner(L(lang, "Transcribing voice...", "आवाज़ समझी जा रही है...")):
                text, detected_lang = voice.transcribe_with_lang(rec["bytes"], stt_lang, suffix=suffix)
            if text:
                handle_input(text, lang_override=detected_lang)
            else:
                st.warning(L(lang, "Couldn't understand the audio - try the Browser engine or type instead.",
                             "आवाज़ समझ नहीं आई - कृपया फिर बोलें या टाइप करें।"))
    else:
        text = speech_to_text(language="en-IN" if ui_lang() == "en" else "hi-IN", start_prompt="🎙️ Speak",
                              stop_prompt="⏹ Stop", just_once=True, key="mic_browser")
        if text:
            handle_input(text)


def render_schemes(state: dict[str, Any], results: list[dict[str, Any]], lang: str) -> None:
    """One card per scheme: status badge, missing documents and an expandable cited explanation."""
    if not state.get("profile"):
        st.info(L(lang, "Share a few details in the chat and your scheme results will appear here.",
                "चैट में अपनी जानकारी दें - योजनाओं के परिणाम यहाँ दिखेंगे।"))
        return
    explanations = state.get("explanations") or {}
    for r in sorted(results, key=lambda r: STATUS_ORDER.get(r["status"], 3)):
        with st.container(border=True):
            st.markdown(f'<div class="scheme-title"><span>{html.escape(r["name"])}</span>'
                        f'{pill(r["status"], lang)}</div>', unsafe_allow_html=True)
            if r["missing_documents"] and r["status"] != "not_eligible":
                st.markdown(f'<div class="meta">{L(lang, "Missing documents", "कमी वाले दस्तावेज़")}: '
                            f'{html.escape(", ".join(r["missing_documents"]))}</div>',
                            unsafe_allow_html=True)
            exp = explanations.get(r["scheme_id"])
            if not (exp or r["matched_criteria"] or r["failed_criteria"]):
                continue
            with st.expander(L(lang, "Why? (with sources)", "क्यों? (स्रोत सहित)")):
                if exp:
                    st.markdown(exp["text"])
                if r["matched_criteria"]:
                    st.markdown("**✓ " + L(lang, "Matched", "पूरी शर्तें") + ":** " + "; ".join(r["matched_criteria"]))
                if r["failed_criteria"]:
                    st.markdown("**✗ " + L(lang, "Not met", "अधूरी शर्तें") + ":** " + "; ".join(r["failed_criteria"]))
                for src in (exp or {}).get("sources", []):
                    st.caption(f"[{src['id']}] {src['source']} · {src['section']}: {src['snippet'][:220]}...")


def render_review(state: dict[str, Any], lang: str) -> None:
    """Review-and-edit step: the citizen confirms or corrects the extracted details before the pack."""
    profile = state.get("profile") or {}
    if not profile:
        st.info(L(lang, "Your details will appear here once you start chatting.",
                "बातचीत शुरू करने पर आपकी जानकारी यहाँ दिखेगी।"))
        return
    st.caption(L(lang, "Correct anything that is wrong, then confirm. Do not enter full Aadhaar or bank numbers.",
                 "जो गलत है उसे ठीक करें, फिर पुष्टि करें। पूरा आधार या बैंक नंबर न लिखें।"))
    key = f"review_{digest(profile)}_{lang}"
    edited = st.data_editor(pd.DataFrame(editable_rows(profile, lang)), key=key, hide_index=True,
                            width="stretch", disabled=["field_key", "Field"],
                            column_config={"field_key": None})
    docs = st.multiselect(field_label("documents", lang), DOC_IDS, default=profile.get("documents") or [],
                          format_func=lambda d: doc_label(d, lang), key=f"docs_{key}")
    if st.button(L(lang, "Details are correct - create my Readiness Pack",
                 "जानकारी सही है - मेरा तैयारी पैक बनाइए"),
                 width="stretch", type="primary"):
        new_profile = parse_edits(edited.to_dict("records"), docs, profile)
        handle_input(L(lang, "My details are confirmed - please create my Readiness Pack.",
                       "मेरी जानकारी सही है - कृपया तैयारी पैक बनाइए।"),
                     action="generate_pack", profile_override=new_profile)


def pdf_bytes(pack: dict[str, Any]) -> bytes | None:
    cache = st.session_state.pdf_cache
    key = digest(pack)
    if key not in cache:
        try:
            cache[key] = render_pdf(pack)
        except ImportError:
            cache[key] = None
            st.warning("PDF needs PyMuPDF (`pip install pymupdf`). Text and WhatsApp sharing still work.")
        except FileNotFoundError as exc:
            cache[key] = None
            st.warning(f"{exc}. Text and WhatsApp sharing still work.")
        except Exception:  # noqa: BLE001 - keep the text pack usable
            cache[key] = None
            st.warning("Could not render the PDF - text and WhatsApp sharing still work.")
    return cache[key]


def render_pack(state: dict[str, Any], lang: str) -> None:
    pack = state.get("pack")
    if not pack:
        st.info(L(lang, "After the eligibility check, confirm your details in the Review tab to create a pack "
                "for your e-Mitra visit.",
                "पात्रता जाँच के बाद 'जानकारी जाँचें' टैब में पुष्टि करें - ई-मित्र जाने के लिए पैक बन "
                "जाएगा।"))
        return
    st.success(L(lang, "Your Readiness Pack is ready. Take it to your nearest e-Mitra kiosk.",
                   "आपका तैयारी पैक तैयार है। इसे नज़दीकी ई-मित्र केंद्र पर ले जाएँ।"))
    text = render_text(pack)
    name = f"scheme Saathi_readiness_pack_{pack['generated_on']}"
    data = pdf_bytes(pack)
    if data:
        st.download_button(L(lang, "Download PDF", "PDF डाउनलोड करें"), data=data, file_name=f"{name}.pdf",
                           mime="application/pdf", width="stretch", type="primary")
    c1, c2 = st.columns(2)
    c1.link_button(L(lang, "Share via WhatsApp", "WhatsApp पर भेजें"),
                   "https://wa.me/?text=" + urllib.parse.quote(text), width="stretch")
    c2.download_button(L(lang, "Download .txt", ".txt डाउनलोड करें"), data=text.encode("utf-8"),
                       file_name=f"{name}.txt", mime="text/plain", width="stretch")
    with st.expander(L(lang, "Preview", "झलक")):
        st.text(text)
    st.caption(pack["disclaimer"] + "  " + L(lang, "Scheme Saathi does not submit applications.",
                                            "सारथी कोई आवेदन जमा नहीं करता।"))


def citizen_mode(state: dict[str, Any], results: list[dict[str, Any]], lang: str) -> None:
    render_header(
        L(lang, "Find the welfare schemes you qualify for - and walk into e-Mitra fully prepared.",
          "जानिए आप किन योजनाओं के पात्र हैं - और ई-मित्र पूरी तैयारी के साथ जाइए।"),
        [L(lang, "Hindi & English", "हिंदी और English"), L(lang, "Rules-based eligibility",
         "नियम-आधारित पात्रता"),
         L(lang, "Privacy first", "गोपनीयता सुरक्षित")],
    )
    render_metrics(results, lang, bool(state.get("profile")))
    chat_col, side_col = st.columns([3, 2], gap="large")
    with chat_col:
        section_title(L(lang, "Conversation", "बातचीत"))
        with st.container(height=520, border=True):
            render_chat(state, lang)
            render_mic(lang)
    with side_col:
        pack_label = L(lang, "Readiness Pack", "तैयारी पैक") + (" ✓" if state.get("pack") else "")
        t1, t2, t3 = st.tabs([L(lang, "Schemes", "योजनाएँ"), L(lang, "Review details", "जानकारी जाँचें"),
                              pack_label])
        with t1:
            render_schemes(state, results, lang)
        with t2:
            render_review(state, lang)
        with t3:
            render_pack(state, lang)
    if prompt := st.chat_input("Type in Hindi or English... / हिंदी या English में लिखें..."):
        handle_input(prompt)


# --- operator mode ----------------------------------------------------------
def operator_mode(state: dict[str, Any], results: list[dict[str, Any]], lang: str) -> None:
    profile = state.get("profile") or {}
    render_header("e-Mitra Operator View - a verified data sheet to type from, in portal order.",
                  ["Masked Aadhaar / bank", "Editable before copying", "No auto-submission"])
    st.caption("Schme Saathi does not submit anything - apply on the official portal with the citizen present "
               "and their "
               "consent (Aadhaar OTP). Aadhaar / bank numbers are shown masked; take them from the "
               "original cards.")
    if not profile:
        st.info("No citizen details yet. Switch to Citizen mode and start the conversation.")
        return
    render_metrics(results, lang, True)
    sheet = build_operator_sheet(profile)
    left, right = st.columns([3, 2], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("##### 1. Review / correct values")
            st.caption("Edits here only change what you copy below - they do not change the citizen's "
                       "pack.")
            edited = st.data_editor(
                pd.DataFrame([{"Field": f"{r['label_en']} / {r['label_hi']}", "Value": r["value"],
                               "field_key": r["field_key"]} for r in sheet]),
                key=f"operator_{digest(sheet)}", hide_index=True, width="stretch",
                disabled=["Field", "field_key"], column_config={"field_key": None})
        with st.container(border=True):
            st.markdown("##### 2. Copy field by field (portal order)")
            st.caption("Use the copy icon on the right of each value.")
            for row in scrub(edited.to_dict("records")):
                if not str(row["Value"]).strip():
                    continue
                label_col, value_col = st.columns([2, 3])
                label_col.markdown(f"**{row['Field']}**")
                value_col.code(str(row["Value"]), language=None)
    with right:
        t1, t2, t3 = st.tabs(["Eligibility", "Documents", "QR code"])
        with t1:
            render_eligibility_table(results, lang)
        with t2:
            render_checklist(build_pack(profile, results, lang), lang)
        with t3:
            qr = generate_qr(profile)
            if qr:
                st.image(qr, width=240)
                st.caption("Contains non-sensitive fields only (no Aadhaar / bank numbers).")
            else:
                st.caption("QR needs the `qrcode` package (`pip install qrcode[pil]`).")


def main() -> None:
    init_session()
    st.markdown(CSS, unsafe_allow_html=True)
    try:
        load_rules()
    except RulesNotFoundError as exc:
        st.error(f"{exc}\n\nCopy the provided rules.json into `data/rules.json` and reload.")
        st.stop()
    state = get_state(st.session_state.thread_id)
    lang = state.get("language") or ("hi" if ui_lang() == "hi" else "en")
    results = render_sidebar(state, lang)
    if st.session_state.get("mode") == MODES[1]:
        operator_mode(state, results, lang)
    else:
        citizen_mode(state, results, lang)


if __name__ == "__main__":
    main()
