"""Provider-agnostic LLM wrapper (free tiers / local only).

LLM_PROVIDER = gemini (default) | groq | ollama | offline
- gemini : Google Gemini free tier via google-generativeai (GEMINI_API_KEY)
- groq   : Groq free tier, OpenAI-compatible HTTP API (GROQ_API_KEY)
- ollama : local Ollama server (OLLAMA_HOST, OLLAMA_MODEL)
- offline: never calls a model; only the response cache is used
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import Any

from config import LLM_CACHE_PATH, env, env_bool

log = logging.getLogger(__name__)


class LLMUnavailable(RuntimeError):
    """No model response could be produced (offline, no key, quota exhausted...)."""


class RateLimiter:
    """Sliding-window limiter: at most `rpm` calls in any 60 s window."""

    def __init__(self, rpm: int) -> None:
        self.rpm = max(1, rpm)
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            while self._calls and now - self._calls[0] > 60:
                self._calls.popleft()
            if len(self._calls) >= self.rpm:
                wait = 60 - (now - self._calls[0]) + 0.05
                log.info("Rate limit reached; sleeping %.1fs", wait)
                time.sleep(max(0.0, wait))
            self._calls.append(time.monotonic())


class ResponseCache:
    """Tiny thread-safe JSON key/value cache persisted to disk."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._data: dict[str, str] = {}
        if path.exists():
            try:
                self._data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                log.warning("Ignoring unreadable LLM cache %s: %s", path, exc)

    @staticmethod
    def key(system: str, prompt: str, json_mode: bool, model: str = "") -> str:
        payload = json.dumps([model, system, prompt, json_mode], ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> str | None:
        return self._data.get(key)

    def set(self, key: str, value: str) -> None:
        with self._lock:
            self._data[key] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(self.path)


class Provider(ABC):
    name = "base"

    @abstractmethod
    def generate(self, system: str, prompt: str, json_mode: bool, max_tokens: int) -> str: ...


class GeminiProvider(Provider):
    name = "gemini"

    def __init__(self) -> None:
        api_key = env("GEMINI_API_KEY")
        if not api_key:
            raise LLMUnavailable("GEMINI_API_KEY is not set")
        import google.generativeai as genai

        genai.configure(api_key=api_key, transport="rest")
        self._genai = genai
        self.model = env("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.timeout = float(env("LLM_TIMEOUT", "10"))

    def generate(self, system: str, prompt: str, json_mode: bool, max_tokens: int) -> str:
        model = self._genai.GenerativeModel(self.model, system_instruction=system or None)
        config = {
            "temperature": 0.2,
            "max_output_tokens": max_tokens,
            "response_mime_type": "application/json" if json_mode else "text/plain",
        }
        return model.generate_content(
            prompt,
            generation_config=config,
            request_options={"timeout": self.timeout, "retry": None},
        ).text


class GroqProvider(Provider):
    name = "groq"
    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self) -> None:
        self.api_key = env("GROQ_API_KEY")
        if not self.api_key:
            raise LLMUnavailable("GROQ_API_KEY is not set")
        self.model = env("GROQ_MODEL", "llama-3.3-70b-versatile")

    def generate(self, system: str, prompt: str, json_mode: bool, max_tokens: int) -> str:
        import requests

        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        resp = requests.post(
            self.URL,
            json=body,
            timeout=60,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


class OllamaProvider(Provider):
    name = "ollama"

    def __init__(self) -> None:
        self.host = env("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        self.model = env("OLLAMA_MODEL", "qwen2.5:7b")

    def generate(self, system: str, prompt: str, json_mode: bool, max_tokens: int) -> str:
        import requests

        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": max_tokens},
        }
        if json_mode:
            body["format"] = "json"
        resp = requests.post(f"{self.host}/api/chat", json=body, timeout=180)
        resp.raise_for_status()
        return resp.json()["message"]["content"]


PROVIDERS: dict[str, type[Provider]] = {
    "gemini": GeminiProvider,
    "groq": GroqProvider,
    "ollama": OllamaProvider,
}


def parse_json(text: str) -> dict[str, Any]:
    """Parse a JSON object from a model reply, tolerating ```json fences / chatter."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.S)
        if not match:
            raise
        data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data


class LLMClient:
    def __init__(self, provider_name: str | None = None) -> None:
        self.provider_name = (provider_name or env("LLM_PROVIDER", "gemini")).lower()
        self.cache = ResponseCache(LLM_CACHE_PATH) if env_bool("LLM_CACHE", True) else None
        self.limiter = RateLimiter(int(env("LLM_RPM", "12")))
        self.max_retries = int(env("LLM_MAX_RETRIES", "1"))
        self.provider: Provider | None = None
        self.status = "offline (cache + templates only)"
        self.last_source = "no calls yet"
        if self.provider_name in PROVIDERS:
            try:
                self.provider = PROVIDERS[self.provider_name]()
                self.status = f"{self.provider_name}:{getattr(self.provider, 'model', '')}"
            except Exception as exc:  # noqa: BLE001 - missing key/package => offline mode
                log.warning("LLM provider '%s' unavailable (%s); running offline", self.provider_name, exc)
        elif self.provider_name != "offline":
            log.warning("Unknown LLM_PROVIDER '%s'; running offline", self.provider_name)

    @property
    def online(self) -> bool:
        return self.provider is not None

    def complete(self, prompt: str, system: str = "", json_mode: bool = False, max_tokens: int = 400) -> str:
        key = ResponseCache.key(system, prompt, json_mode, self.status)
        if self.cache and (hit := self.cache.get(key)) is not None:
            log.debug("LLM cache hit")
            self.last_source = "cache"
            return hit
        if self.provider is None:
            self.last_source = "offline fallback (no provider)"
            raise LLMUnavailable("No LLM provider configured")
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            self.limiter.acquire()
            try:
                text = self.provider.generate(system, prompt, json_mode, max_tokens)
                if self.cache:
                    self.cache.set(key, text)
                self.last_source = "live"
                return text
            except Exception as exc:  # noqa: BLE001 - provider SDKs raise many types
                last_error = exc
                msg = str(exc).lower()
                if any(code in msg for code in ("400 ", "401 ", "403 ", "404 ", "not found", "invalid argument", "api key")):
                    log.warning("LLM call failed with non-retryable error: %s", exc)
                    break
                if attempt == self.max_retries - 1:
                    break
                delay = (2 ** attempt) + random.uniform(0, 0.5)
                log.warning("LLM call failed (attempt %d/%d): %s; retrying in %.1fs",
                            attempt + 1, self.max_retries, exc, delay)
                time.sleep(delay)
        self.last_source = f"failed: {last_error}"[:200]
        raise LLMUnavailable(f"LLM failed after {self.max_retries} attempts: {last_error}")

    def ping(self) -> tuple[bool, str]:
        """One live call that skips the cache, so it really tests the key and network."""
        if self.provider is None:
            return False, f"No provider loaded (LLM_PROVIDER={self.provider_name}). Check the key in .env and the terminal log."
        start = time.time()
        try:
            self.limiter.acquire()
            reply = self.provider.generate("", "Reply with just the word OK.", False, 64)
        except Exception as exc:  # noqa: BLE001
            return False, f"{type(exc).__name__}: {exc}"[:300]
        return True, f"Replied '{reply.strip()[:30]}' in {time.time() - start:.1f}s"

    def complete_json(self, prompt: str, system: str = "", max_tokens: int = 400) -> dict[str, Any]:
        text = self.complete(prompt, system=system, json_mode=True, max_tokens=max_tokens)
        try:
            return parse_json(text)
        except (ValueError, json.JSONDecodeError) as exc:
            raise LLMUnavailable(f"Model returned invalid JSON: {exc}") from exc


@lru_cache(maxsize=1)
def get_llm() -> LLMClient:
    return LLMClient()
