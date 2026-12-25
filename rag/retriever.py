"""Retrieve grounded scheme passages for explanations and Q&A.

Primary: ChromaDB + multilingual MiniLM embeddings (local, free).
Fallback: keyword-overlap search over the same markdown chunks, so the app
still works if the embedding model can't be downloaded (e.g. offline demo).
"""
from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Any

from rag.ingest import Chunk, get_collection, ingest, load_chunks

log = logging.getLogger(__name__)
_TOKEN = re.compile(r"[\w\u0900-\u097F]+")


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN.findall(text) if len(t) > 2}


class Retriever:
    def __init__(self) -> None:
        self._chunks: list[Chunk] = load_chunks()
        self._collection: Any = None
        try:
            self._collection = get_collection()
            if self._collection.count() < len(self._chunks):
                ingest()
            log.info("Retriever using ChromaDB (%d chunks)", self._collection.count())
        except Exception as exc:  # noqa: BLE001
            log.warning("Vector store unavailable (%s); using keyword retrieval", exc)
            self._collection = None

    @property
    def mode(self) -> str:
        return "chroma" if self._collection is not None else "keyword"

    def search(self, query: str, scheme_id: str | None = None, k: int = 3) -> list[dict[str, Any]]:
        if self._collection is not None:
            try:
                return self._vector_search(query, scheme_id, k)
            except Exception as exc:  # noqa: BLE001
                log.warning("Vector search failed (%s); falling back to keywords", exc)
        return self._keyword_search(query, scheme_id, k)

    def _vector_search(self, query: str, scheme_id: str | None, k: int) -> list[dict[str, Any]]:
        kwargs: dict[str, Any] = {"query_texts": [query], "n_results": k}
        if scheme_id:
            kwargs["where"] = {"scheme_id": scheme_id}
        res = self._collection.query(**kwargs)
        hits = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            hits.append({**meta, "text": doc, "score": round(1 - float(dist), 3)})
        return hits

    def _keyword_search(self, query: str, scheme_id: str | None, k: int) -> list[dict[str, Any]]:
        q = _tokens(query)
        pool = [c for c in self._chunks if scheme_id is None or c.scheme_id == scheme_id]
        scored = sorted(pool, key=lambda c: len(q & _tokens(c.text)), reverse=True)
        return [{**c.metadata(), "text": c.text, "score": float(len(q & _tokens(c.text)))} for c in scored[:k]]


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return Retriever()
