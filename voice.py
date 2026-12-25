"""Voice I/O: faster-whisper STT (local CPU), gTTS TTS with an offline pyttsx3 fallback. All fail soft."""
from __future__ import annotations

import io
import logging
import os
import re
import tempfile
import threading
import time
from functools import lru_cache
from typing import Any

from config import env
from privacy import mask_sensitive

log = logging.getLogger(__name__)
_TTS_LOCK = threading.Lock()
_GTTS_RETRY_AFTER = 0.0
_EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F]")


@lru_cache(maxsize=1)
def _whisper() -> Any:
    from faster_whisper import WhisperModel

    size = env("WHISPER_MODEL", "base")
    log.info("Loading faster-whisper model '%s' (CPU, int8)", size)
    try:
        return WhisperModel(size, device="cpu", compute_type="int8", local_files_only=True)
    except Exception:  # noqa: BLE001 - first run before model is cached locally
        return WhisperModel(size, device="cpu", compute_type="int8")


def whisper_available() -> bool:
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return False
    return True

def _load_audio(path:str, rate:int = 16000) -> Any:
    try:
        import av
        import numpy as np

        resampler = av.AudioResampler(format="s16", layout='mono', rate = rate)
        chunks = []
        with av.open(path) as container:
            for frame in container.decode(audio=0):
                for out in resampler.resample(frame):
                    chunks.append(out.to_ndarray().reshape(-1))
            for out in resampler.resample(None):
                chunks.append(out.to_ndarray().reshape(-1))
        if not chunks:
            return path
        audio_arr = np.concatenate(chunks).astype(np.float32) / 32768.0
        peak = float(np.max(np.abs(audio_arr)))
        if 0.005 < peak < 0.25:
            audio_arr = np.clip(audio_arr * (0.5 / peak), -1.0, 1.0)
        return audio_arr
    except Exception as exc:
        log.warning("Decode failed (%s)",exc)
        return path



_WHISPER_PROMPT = "नमस्ते, उम्र, जिला, राज्य, किसान, आय, आधार। Hello, age, district, state, farmer, income."
_AUDIO_MIME = {".webm": "audio/webm", ".wav": "audio/wav", ".mp3": "audio/mp3", ".ogg": "audio/ogg"}


def _gemini_transcribe(audio: bytes, language: str | None, suffix: str) -> tuple[str | None, str | None] | None:
    """Use Gemini multimodal audio when online for accurate Hindi/English STT; return None to fall back."""
    if env("LLM_PROVIDER", "gemini").lower() == "offline":
        return None
    api_key = env("GEMINI_API_KEY")
    if not api_key:
        return None
    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key, transport="rest")
        model = genai.GenerativeModel(env("GEMINI_MODEL", "gemini-3.5-flash-lite"))
        lang_rule = (
            "in Hindi (Devanagari script)" if language == "hi"
            else "in English" if language == "en"
            else "in Hindi (Devanagari script) or English only — never any other language"
        )
        prompt = (
            f"Transcribe this audio verbatim {lang_rule}. "
            "Return ONLY the spoken words as plain text, or an empty string if silent/unclear."
        )
        mime = _AUDIO_MIME.get(suffix.lower(), "audio/webm")
        resp = model.generate_content(
            [prompt, {"mime_type": mime, "data": audio}],
            generation_config={"temperature": 0.0, "max_output_tokens": 200},
            request_options={"timeout": float(env("LLM_TIMEOUT", "10")), "retry": None},
        )
        text = (resp.text or "").strip()
        if not text:
            return None, None
        has_deva = any("\u0900" <= c <= "\u097F" for c in text)
        detected = language or ("hi" if has_deva else "en")
        log.info("Gemini STT (%s): %s", detected, mask_sensitive(text).text)
        return text, detected
    except Exception as exc:  # noqa: BLE001
        log.warning("Gemini STT failed (%s); falling back to Whisper", exc)
        return None


def transcribe_with_lang(
    audio: bytes, language: str | None = None, suffix: str = ".webm",
) -> tuple[str | None, str | None]:
    """Transcribe recorded audio bytes and return (text, detected_lang in {'hi','en',None})."""
    if not audio:
        return None, None
    if (gem := _gemini_transcribe(audio, language, suffix)) is not None:
        return gem
    path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as fh:
            fh.write(audio)
            path = fh.name
        audio_data = _load_audio(path)
        whisper = _whisper()
        segments, info = whisper.transcribe(
            audio_data, language=language, vad_filter=True, beam_size=1, initial_prompt=_WHISPER_PROMPT,
        )
        if language is None and info.language not in ("hi", "en"):
            segments, info = whisper.transcribe(
                audio_data, language="hi", vad_filter=True, beam_size=1, initial_prompt=_WHISPER_PROMPT,
            )
        text = " ".join(s.text.strip() for s in segments).strip()
        log.info("Whisper (%s, p=%.2f): %s", info.language, info.language_probability, mask_sensitive(text).text)
        detected = info.language if info.language in ("hi", "en") and info.language_probability >= 0.4 else None
        return (text or None), detected
    except Exception as exc:  # noqa: BLE001
        log.warning("Whisper transcription failed: %s", exc)
        return None, None
    finally:
        if path and os.path.exists(path):
            os.remove(path)


def transcribe(audio: bytes, language: str | None = None, suffix: str = ".webm") -> str | None:
    """Transcribe recorded audio bytes. language: 'hi' | 'en' | None (auto-detect)."""
    return transcribe_with_lang(audio, language=language, suffix=suffix)[0]


def clean_for_speech(text: str) -> str:
    text = re.sub(r"\[S\d+\]", "", text)
    text = re.sub(r"[*_#>`]", "", text)
    text = _EMOJI.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def _gtts_reachable() -> bool:
    global _GTTS_RETRY_AFTER
    now = time.monotonic()
    if now < _GTTS_RETRY_AFTER:
        return False
    try:
        import requests

        requests.head("https://translate.google.co.in/", timeout=3)
        return True
    except Exception:  # noqa: BLE001
        _GTTS_RETRY_AFTER = now + 30.0
        return False


def synthesize(text: str, lang: str = "en", max_chars: int = 600) -> bytes | None:
    """Return speech audio for the reply: gTTS MP3 (needs internet), else offline pyttsx3 WAV, else None."""
    spoken = clean_for_speech(text)[:max_chars]
    if not spoken:
        return None
    if _gtts_reachable():
        try:
            from gtts import gTTS

            buf = io.BytesIO()
            gTTS(spoken, lang="hi" if lang == "hi" else "en", tld="co.in").write_to_fp(buf)
            return buf.getvalue()
        except Exception as exc:  # noqa: BLE001
            log.warning("gTTS failed (%s); trying offline pyttsx3", exc)
    return _offline_tts(spoken, lang)


def _offline_tts(text: str, lang: str) -> bytes | None:
    """Offline TTS via the OS voices (SAPI5 / espeak / NSSpeech)."""
    path = ""
    com_init = False
    with _TTS_LOCK:
        try:
            try:
                import comtypes

                comtypes.CoInitialize()
                com_init = True
            except Exception:  # noqa: BLE001 - non-Windows or comtypes absent
                pass
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", 165)
            engine.setProperty("volume", 1.0)
            matched_voice = False
            for v in engine.getProperty("voices") or []:
                tags = f"{v.id} {v.name} {getattr(v, 'languages', '')}".lower()
                hindi = any(tag in tags for tag in ("hindi", "hi-in", "hi_in"))
                if (lang == "hi" and hindi) or (lang != "hi" and "en" in tags):
                    engine.setProperty("voice", v.id)
                    matched_voice = True
                    break
            if lang == "hi" and not matched_voice:
                log.info("No offline Hindi TTS voice installed; skipping English-voice playback for Hindi text")
                return None
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
                path = fh.name
            engine.save_to_file(text, path)
            engine.runAndWait()
            with open(path, "rb") as fh:
                data = fh.read()
            return data or None
        except Exception as exc:  # noqa: BLE001
            log.warning("Offline TTS unavailable: %s", exc)
            return None
        finally:
            if path and os.path.exists(path):
                os.remove(path)
            if com_init:
                try:
                    import comtypes

                    comtypes.CoUninitialize()
                except Exception:  # noqa: BLE001
                    pass


def audio_mime(data: bytes) -> str:
    return "audio/wav" if data[:4] == b"RIFF" else "audio/mp3"
