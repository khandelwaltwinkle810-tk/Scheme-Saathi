"""Load data/schemes/*.md into a local, persistent ChromaDB collection.

Run directly to (re)build the index: python -m rag.ingest
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import CHROMA_DIR, SCHEMES_DIR, env, setup_logging

log = logging.getLogger(__name__)

COLLECTION = "saarthi_schemes"
EMBED_MODEL = env("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    scheme_id: str
    section: str
    source: str
    title: str

    def metadata(self) -> dict[str, Any]:
        return {
            "scheme_id": self.scheme_id,
            "section": self.section,
            "source": self.source,
            "title": self.title,
        }


def split_markdown(path: Path) -> list[Chunk]:
    """One chunk per `## ` section, prefixed with the document title for context."""
    raw = path.read_text(encoding="utf-8")
    title_match = re.search(r"^# (.+)$", raw, flags=re.M)
    title = title_match.group(1).strip() if title_match else path.stem
    sections = re.split(r"^## ", raw, flags=re.M)
    chunks = []
    for i, body in enumerate(sections):
        if i == 0:
            section, text = "Overview", body
        else:
            section, _, text = body.partition("\n")
            section = section.strip()
        text = text.strip()
        if not text:
            continue
        chunks.append(
            Chunk(
                id=f"{path.stem}::{i}",
                text=f"{title} - {section}\n{text}",
                scheme_id=path.stem,
                section=section,
                source=path.name,
                title=title,
            )
        )
    return chunks


def load_chunks(folder: Path = SCHEMES_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(folder.glob("*.md")):
        chunks.extend(split_markdown(path))
    return chunks


def get_collection() -> Any:
    import chromadb
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        embed = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL, local_files_only=True)
    except Exception:  # noqa: BLE001 - first run before embedding model is cached locally
        embed = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    return client.get_or_create_collection(name=COLLECTION, embedding_function=embed)


def ingest(reset: bool = False) -> int:
    """Embed and upsert all scheme chunks. Returns the number of chunks indexed."""
    chunks = load_chunks()
    if reset:
        import chromadb

        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        if COLLECTION in [c if isinstance(c, str) else c.name for c in client.list_collections()]:
            client.delete_collection(COLLECTION)
    collection = get_collection()
    collection.upsert(
        ids=[c.id for c in chunks],
        documents=[c.text for c in chunks],
        metadatas=[c.metadata() for c in chunks],
    )
    log.info("Indexed %d chunks from %s into Chroma at %s", len(chunks), SCHEMES_DIR, CHROMA_DIR)
    return len(chunks)


if __name__ == "__main__":
    setup_logging()
    print(f"Indexed {ingest(reset=True)} chunks.")
