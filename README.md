# Scheme Saathi (स्कीम साथी) — Bilingual AI Preparation Assistant for Welfare Schemes & e-Mitra

> **Pitch in one sentence:** Scheme Saathi is a voice-first, bilingual (**Hindi & English**) AI assistant that interviews citizens, checks welfare-scheme eligibility using a **deterministic rules engine** (never an LLM guess), explains results with **cited official documents (RAG)**, protects **Aadhaar/bank privacy**, and generates a **bilingual Readiness Pack PDF + e-Mitra Operator QR sheet**.

> **Safety & Compliance Boundary:** Scheme Saathi is strictly a **preparation layer**—it **never** submits applications to government portals. Citizens take their Readiness Pack and original documents to an e-Mitra kiosk, where the operator submits the application with the citizen's live consent (Aadhaar OTP).

---

## 1. Problem & Solution (For Judges)

### The Problem
- Citizens often visit e-Mitra kiosks without knowing which welfare schemes they qualify for or which documents are missing—wasting hours in queues and making repeated trips.
- Pure LLM chatbots hallucinate eligibility rules, expose sensitive Aadhaar/bank numbers, struggle with Hindi voice/mixed-language input, and don't help the e-Mitra operator at the counter.

### How Scheme Saathi Solves It
1. **Zero Hallucinated Eligibility:** A **deterministic rules engine** (`eligibility/rules.py` + `data/rules.json`) decides `eligible`, `maybe`, or `not_eligible`. The LLM **only** extracts facts, translates/explains rules, and answers Q&A.
2. **Voice-First Hindi & English:** Citizens can speak or type in **Hindi, Hinglish, or English** (`Auto`, `हिन्दी`, `English`). Scheme Saathi replies and speaks back in the **same language**.
3. **Privacy-by-Design:** Full Aadhaar and bank account numbers are masked (`XXXX XXXX 1234`) **before** entering agent state, logs, caches, or LLM prompts.
4. **Two-Sided Workflow (Citizen + e-Mitra Operator):**
   - **Citizen Mode:** Conversational interview → scheme cards with `[S#]` citations → editable review → **bilingual (Hindi + English) PDF**, `.txt`, and WhatsApp share.
   - **e-Mitra Operator Mode:** Portal-ordered data sheet with one-click copy fields and a **QR code** containing only non-sensitive fields.
5. **Works Online & Offline:** Degrades gracefully from Gemini → local heuristics, ChromaDB → keyword search, Gemini STT → local `faster-whisper`, and `gTTS` → local `pyttsx3`.

---

## 2. Technology Stack & How Each Component Works

| Layer | Technology | How It Works in Scheme Saathi |
| :--- | :--- | :--- |
| **Frontend UI & Theming** | **Streamlit** (`app.py`, `.streamlit/config.toml`) | Two-mode (`Citizen` / `e-Mitra Operator`) responsive UI with custom light theme (`#1d6fa3` primary, `#f6f8fb` background), tabbed scheme/review/pack panels, and `st.data_editor` for live profile corrections. |
| **Agent Orchestration** | **LangGraph** (`StateGraph` + `MemorySaver`, `agent/graph.py`) | Stateful multi-turn workflow with per-thread memory (`thread_id`) and a built-in `MiniGraph` fallback if `langgraph` is absent. |
| **NLU & Language Detection** | **Heuristics + Regex** (`agent/heuristics.py`) + **LLM JSON Extraction** (`agent/nodes.py`) | Normalizes Devanagari numerals (`०-९`) and text, detects Hindi/Hinglish/English, runs fast deterministic regex extraction first, and calls the LLM only when needed. |
| **Eligibility Engine** | **Deterministic JSON Rules** (`eligibility/rules.py`, `data/rules.json`) | Evaluates 5+ schemes (PM-KISAN, Ayushman Bharat PM-JAY, Chiranjeevi, Jan Aadhaar Pension, Palanhar) deterministically, returning matched/failed criteria, unknown fields, and missing documents. |
| **RAG & Embeddings** | **ChromaDB** + **SentenceTransformers** (`paraphrase-multilingual-MiniLM-L12-v2`, `rag/`) | Chunks `data/schemes/*.md` by section, embeds locally (`local_files_only=True` for fast startup), and retrieves top-k passages with `[S1]`/`[S2]` citations; falls back to keyword overlap if offline. |
| **LLM Integration** | **Google Gemini** (`gemini-3.5-flash-lite` over REST) / **Groq** / **Ollama** (`llm.py`) | Provider-agnostic `LLMClient` with `10s` REST timeout, `RateLimiter` (`LLM_RPM`), disk `ResponseCache` (`data/llm_cache.json` keyed by model + prompt), and `ping()` health check. |
| **Speech-to-Text (STT)** | **Gemini Multimodal Audio** + **`faster-whisper`** (`base`, CPU `int8`) + **Browser Web Speech API** (`voice.py`) | Captures mic audio via `streamlit-mic-recorder`. Online: Gemini transcribes Hindi (Devanagari) or English accurately in ~2–5s. Offline: local `faster-whisper` (`local_files_only=True`) with PyAV (`av`) audio decoding/normalization. |
| **Text-to-Speech (TTS)** | **`gTTS`** + **`pyttsx3`** (`voice.py`) | Cleans markdown/emojis/`[S#]` tags and speaks replies in Hindi or English via `gTTS` (with 30s failure cooldown), falling back to thread-safe, COM-initialized `pyttsx3` (Windows SAPI5) offline. |
| **Privacy Guard** | **Regex Redaction** (`privacy.py`) | `mask_sensitive()` detects 9–18 digit numbers (ASCII & Devanagari), masks all but the last 4 digits before state/LLM/logging, and `scrub()` recursively sanitizes exported packs/sheets. |
| **Bilingual PDF & QR** | **PyMuPDF (`fitz.Story`)** + **Noto Fonts** + **`qrcode`** (`forms/`) | Renders a **Hindi + English** A4 Readiness Pack PDF using bundled `NotoSans` & `NotoSansDevanagari` fonts (auto-shrinking to ≤2 pages per language), plus a non-sensitive QR code for e-Mitra operators. |

---

## 3. End-to-End Architecture Flow

```text
Citizen (Text or Voice: Hindi / Hinglish / English)
  │
  ▼
app.py (Streamlit UI)
  ├─ Mic audio ──► voice.transcribe_with_lang() [Gemini Audio STT → faster-whisper fallback]
  └─ Text ───────► privacy.mask_sensitive() [Masks Aadhaar / bank numbers -> last 4 digits]
                      │
                      ▼
                agent/graph.py (LangGraph StateGraph / MiniGraph)
                  ├─ 1. detect_language   ──► Auto-detects Hindi/Hinglish/English or uses UI/STT hint
                  ├─ 2. extract_profile   ──► Heuristics first + LLM JSON fallback (when needed)
                  ├─ 3. decide_next       ──► Rules engine picks highest-priority unknown field
                  │     ├─► ask_question  ──► Asks next question in citizen's language
                  │     └─► check_eligibility (deterministic) ──► explain (ChromaDB RAG + [S#] citations)
                  ├─ 4. review_profile    ──► Citizen confirms or edits facts in Review tab
                  └─ 5. generate_readiness_pack ──► Bilingual Hindi + English PDF, .txt, WhatsApp, Operator QR
                      │
                      ▼
                voice.synthesize() [Optional talk-back via gTTS / pyttsx3]
```

---

## 4. Demo Flow for Judges (2-Minute Walkthrough)

1. **Start in Citizen Mode (`Language: Auto`):**
   - Speak or type in **Hindi** (e.g., *"मेरी उम्र 40 साल है और मैं जयपुर राजस्थान से किसान हूँ"*) or **English**.
   - Point out the **Your profile** sidebar updating live and **Schemes** tab showing deterministic eligibility (`Eligible` / `Maybe` / `Not Eligible`).
2. **Privacy Protection:**
   - Type a 12-digit number—show that Scheme Saathi masks it immediately (`XXXX XXXX 1234`) and reminds the citizen not to share full numbers.
3. **Explainability & Citations (RAG):**
   - Once interview questions finish, open **"Why? (with sources)"** on any scheme card to show `[S1]`/`[S2]` citations from `data/schemes/*.md`.
4. **Review & Bilingual Readiness Pack:**
   - Open **Review details**, confirm, and click **Create my Readiness Pack**.
   - Download the **PDF** to show **both Hindi and English** sections formatted cleanly with Noto fonts, plus **WhatsApp share**.
5. **Switch to e-Mitra Operator Mode:**
   - Show the portal-ordered copy sheet and the **QR code** (containing only non-sensitive fields).
6. **System Status:**
   - Expand **System status** in the sidebar and click **Test LLM connection** to show live Gemini connectivity and response cache.

---

## 5. Project Structure

| Path | Responsibility |
| :--- | :--- |
| `app.py` | Main Streamlit UI (`Citizen` & `e-Mitra Operator` modes, tabs, voice controls). |
| `.streamlit/config.toml` | Custom light theme and minimal toolbar configuration. |
| `config.py` | Loads `.env`, defines paths (`data/`, `assets/fonts/`), and configures logging. |
| `llm.py` | `LLMClient`, `GeminiProvider`, `GroqProvider`, `OllamaProvider`, `RateLimiter`, `ResponseCache`, `ping()`. |
| `voice.py` | Hybrid STT (`_gemini_transcribe` + `faster-whisper`) and TTS (`gTTS` + COM-safe `pyttsx3`). |
| `privacy.py` | `mask_sensitive`, `strip_masks`, `scrub` for Aadhaar/bank number redaction. |
| `agent/graph.py` | LangGraph `StateGraph` + `MemorySaver` and `MiniGraph` fallback. |
| `agent/nodes.py` | Graph nodes (`detect_language`, `extract_profile`, `decide_next`, `ask_question`, `check_eligibility`, `explain`, `answer`, `review_profile`, `generate_readiness_pack`). |
| `agent/heuristics.py` | Hindi/Hinglish/English detection and deterministic regex fact extraction. |
| `agent/state.py` | `SaarthiState` TypedDict and `merge_profile` reducer. |
| `eligibility/rules.py` | Deterministic rules engine (`check_all`, `derive_profile`, `load_rules`). |
| `eligibility/labels.py` | Bilingual (`en` / `hi`) labels for fields, values, statuses, and documents. |
| `rag/ingest.py` | Chunks `data/schemes/*.md` and loads ChromaDB + local SentenceTransformer embeddings. |
| `rag/retriever.py` | ChromaDB vector search with automatic keyword-overlap fallback. |
| `forms/readiness_pack.py` | Builds bilingual packs (`build_pack`), WhatsApp text (`render_text`), and Hindi+English PDFs (`render_pdf`). |
| `forms/profile_edit.py` | Editable dataframe helpers for the Review tab. |
| `forms/operator_view.py` | Portal-ordered operator sheet and non-sensitive QR code generator. |
| `data/` | `rules.json`, `doc_sources.json`, `schemes/*.md`, `chroma/`, and `llm_cache.json`. |
| `demo/` | CLI demo runner (`run_demo.py`) and sample personas (`personas.py`). |

---

## 6. Setup & Running

```powershell
# 1. Install dependencies
.\.venv\Scripts\pip.exe install -r requirements.txt

# 2. Download Noto fonts for bilingual PDFs (if missing in assets/fonts/)
.\.venv\Scripts\python.exe download_fonts.py

# 3. Start the Streamlit app
.\.venv\Scripts\streamlit.exe run app.py

# Optional: Run the CLI demo personas
.\.venv\Scripts\python.exe demo\run_demo.py
```





