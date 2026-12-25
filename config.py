"""Shared paths, environment loading and logging setup."""
from __future__ import annotations

import logging
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - dotenv is optional at runtime
    load_dotenv = None

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SCHEMES_DIR = DATA_DIR / "schemes"
FONTS_DIR = ROOT / "assets" / "fonts"
CHROMA_DIR = DATA_DIR / "chroma"
LLM_CACHE_PATH = DATA_DIR / "llm_cache.json"

if load_dotenv is not None:
    load_dotenv(ROOT / ".env")

RULES_PATH = Path(os.getenv("RULES_PATH") or DATA_DIR / "rules.json")
DOC_SOURCES_PATH = Path(os.getenv("DOC_SOURCES_PATH") or DATA_DIR / "doc_sources.json")


def env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def env_bool(name: str, default: bool = True) -> bool:
    return env(name, "1" if default else "0").lower() in {"1", "true", "yes", "on"}


def setup_logging() -> None:
    if logging.getLogger().handlers:
        return
    logging.basicConfig(
        level=env("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy in ("httpx", "urllib3", "chromadb", "sentence_transformers", "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
