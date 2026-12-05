"""In memory vector store with exact cosine search. Used for tests and small demos."""

from __future__ import annotations

import threading
from typing import Sequence

import numpy as np

from ..models import Chunk, Hit
from .base import check_upsert


class MemoryStore:
    """Safe to share between threads. Re-ingestion (POST /admin/ingest) writes to the store while questions
    search it: without the lock a search iterated the chunks as they changed size, or found a chunk whose
    vector was not stored yet or already deleted, and the question failed."""

    def __init__(self):
        self._chunks: dict[str, Chunk] = {}
        self._vecs: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        check_upsert(chunks, vectors)
        with self._lock:
            for chunk, vec in zip(chunks, vectors):
                self._chunks[chunk.chunk_id] = chunk
                self._vecs[chunk.chunk_id] = np.asarray(vec, dtype=np.float32)

    def delete(self, chunk_ids: Sequence[str]) -> None:
        with self._lock:
            for cid in chunk_ids:
                self._chunks.pop(cid, None)
                self._vecs.pop(cid, None)

    def search(self, vector: np.ndarray, k: int, groups: Sequence[str]) -> list[Hit]:
        allowed = set(groups)
        with self._lock:  # a consistent copy; the scoring runs outside the lock
            ids = [cid for cid, c in self._chunks.items() if allowed & set(c.groups)]
            chunks = [self._chunks[cid] for cid in ids]
            vecs = [self._vecs[cid] for cid in ids]
        if not ids:
            return []
        matrix = np.stack(vecs)
        scores = matrix @ np.asarray(vector, dtype=np.float32)
        # A stable sort: the default quicksort ordered equal scores arbitrarily, so the same paragraph stored
        # in two documents (identical vectors) came back in either order, and a top 3 could hold the sixth
        # chunk instead of the fourth. Ties now keep the order chunks were stored in.
        order = np.argsort(-scores, kind="stable")[:k]
        return [Hit(chunks[i], float(scores[i])) for i in order]

    def content_hashes(self) -> dict[str, str]:
        with self._lock:
            return {cid: c.content_hash for cid, c in self._chunks.items()}

    def count(self) -> int:
        with self._lock:
            return len(self._chunks)

    def all_chunks(self) -> list[Chunk]:
        with self._lock:
            return list(self._chunks.values())
