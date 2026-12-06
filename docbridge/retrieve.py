"""Retrievers: dense, lexical (BM25), and a hybrid of the two.

Dense search finds passages that mean the same thing in different words
("holiday" for "annual leave"). Lexical search finds exact terms that an
embedding blurs: a policy number, a site name, a rare word. Neither wins
everywhere, so the hybrid runs both and merges the rankings with reciprocal
rank fusion (RRF):

    score(d) = sum over retrievers of 1 / (k + rank of d in that retriever)

RRF uses ranks only, so it needs no calibration between BM25 scores (unbounded)
and cosine similarities (between -1 and 1), which is why it is the usual default.

Every retriever takes the asker's groups and only ever scores chunks shared with
one of them, so access control holds on every path, not just the vector store.
"""

from __future__ import annotations

import math
import threading
from collections import defaultdict
from typing import Iterable, Protocol, Sequence

import numpy as np

from .embed import Embedder, normalize_tokens
from .models import Chunk, Hit
from .store.base import VectorStore


class Retriever(Protocol):
    def search(self, query: str, k: int, groups: Sequence[str]) -> list[Hit]: ...


class DenseRetriever:
    def __init__(self, store: VectorStore, embedder: Embedder):
        self.store, self.embedder = store, embedder

    def search(self, query: str, k: int, groups: Sequence[str]) -> list[Hit]:
        hits = self.store.search(self.embedder.embed_query(query), k, groups)
        for h in hits:
            h.meta["dense_score"] = h.score
        return hits


class BM25Index:
    """Okapi BM25 over chunks, held in memory as an inverted index.

    Postings are numpy arrays, so a query adds each term's contribution to a
    score vector in one vectorised step instead of looping over documents.
    Chunks can be added and removed by id, so incremental ingestion keeps the
    index in step with the vector store.
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self._chunks: dict[str, Chunk] = {}
        self._dirty = True
        # The index is built lazily by the first search, and questions run on several threads at once. Two of
        # them used to build it together: the second reset the postings to {} and refilled them while the first,
        # already done, searched them, so its question was scored on only some of its terms. Now one thread
        # builds under the lock and the finished index is published whole, as one tuple.
        self._lock = threading.Lock()
        self._index: tuple[list[str], dict[str, tuple[np.ndarray, np.ndarray]], dict[str, np.ndarray], int] | None = None

    @classmethod
    def from_chunks(cls, chunks: Iterable[Chunk], **kw) -> "BM25Index":
        index = cls(**kw)
        index.add(chunks)
        return index

    def add(self, chunks: Iterable[Chunk]) -> None:
        with self._lock:
            for c in chunks:
                self._chunks[c.chunk_id] = c
            self._dirty = True

    def remove(self, chunk_ids: Iterable[str]) -> None:
        with self._lock:
            for cid in chunk_ids:
                self._chunks.pop(cid, None)
            self._dirty = True

    def __len__(self) -> int:
        return len(self._chunks)

    def _built(self):
        """The current index, built first if chunks were added or removed since the last build."""
        with self._lock:
            if self._dirty or self._index is None:
                self._index = self._build()
                self._dirty = False
            return self._index

    def _build(self):
        ids = list(self._chunks)
        n = len(ids)
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = np.zeros(n, dtype=np.float32)
        group_rows: dict[str, list[int]] = defaultdict(list)
        for i, cid in enumerate(ids):
            chunk = self._chunks[cid]
            toks = normalize_tokens(f"{chunk.title} {chunk.text}")
            lengths[i] = len(toks)
            counts: dict[str, int] = defaultdict(int)
            for t in toks:
                counts[t] += 1
            for t, c in counts.items():
                postings[t].append((i, c))
            for g in chunk.groups:
                group_rows[g].append(i)
        avg = float(lengths.mean()) if n else 1.0
        norm = self.k1 * (1 - self.b + self.b * lengths / max(avg, 1e-9))
        weights = {}
        for t, plist in postings.items():
            rows = np.fromiter((p[0] for p in plist), dtype=np.int64, count=len(plist))
            tf = np.fromiter((p[1] for p in plist), dtype=np.float32, count=len(plist))
            idf = math.log(1 + (n - len(plist) + 0.5) / (len(plist) + 0.5))
            # Precompute the full per posting weight: idf * tf * (k1 + 1) / (tf + norm)
            weights[t] = (rows, (idf * tf * (self.k1 + 1) / (tf + norm[rows])).astype(np.float32))
        rows_by_group = {g: np.asarray(r, dtype=np.int64) for g, r in group_rows.items()}
        # The chunks themselves, by row, so a search never looks one up in the dict that add() changes.
        return [self._chunks[cid] for cid in ids], weights, rows_by_group, n

    @staticmethod
    def _allowed(rows_by_group: dict[str, np.ndarray], n: int, groups: Sequence[str]) -> np.ndarray:
        mask = np.zeros(n, dtype=bool)
        for g in groups:
            rows = rows_by_group.get(g)
            if rows is not None:
                mask[rows] = True
        return mask

    def search(self, query: str, k: int, groups: Sequence[str]) -> list[Hit]:
        chunks, weights, rows_by_group, n = self._built()
        if n == 0:
            return []
        scores = np.zeros(n, dtype=np.float32)
        for t in dict.fromkeys(normalize_tokens(query)):
            entry = weights.get(t)
            if entry is not None:
                np.add.at(scores, entry[0], entry[1])
        scores[~self._allowed(rows_by_group, n, groups)] = 0.0
        candidates = np.flatnonzero(scores > 0)
        if candidates.size == 0:
            return []
        if candidates.size > k:
            # argpartition picks any of the chunks tied with the k-th score, so a top 3 could hold the
            # sixth chunk instead of the fourth and disagree with the first 3 of a top 10. Ties go to
            # the earlier chunk (candidates are in chunk order), as the stable sort below orders them.
            top = scores[candidates]
            cut = -np.partition(-top, k - 1)[k - 1]
            above = candidates[top > cut]
            candidates = np.concatenate([above, candidates[top == cut][:k - above.size]])
        order = candidates[np.argsort(-scores[candidates], kind="stable")]
        return [Hit(chunks[i], float(scores[i]), {"bm25_score": float(scores[i])}) for i in order]


def rrf_fuse(rankings: Sequence[Sequence[Hit]], k: int, rrf_k: int = 60,
             weights: Sequence[float] | None = None) -> list[Hit]:
    """Reciprocal rank fusion of several ranked lists of hits."""
    weights = weights or [1.0] * len(rankings)
    # zip would quietly drop a ranking without a weight: hybrid search with one weight for two
    # retrievers would be dense search alone, with nothing to say BM25 had stopped counting.
    if len(weights) != len(rankings):
        raise ValueError(f"{len(weights)} weights for {len(rankings)} rankings")
    fused: dict[str, float] = defaultdict(float)
    best: dict[str, Hit] = {}
    for ranking, w in zip(rankings, weights):
        for rank, hit in enumerate(ranking, start=1):
            cid = hit.chunk.chunk_id
            fused[cid] += w / (rrf_k + rank)
            if cid in best:
                best[cid].meta.update(hit.meta)
            else:
                best[cid] = Hit(hit.chunk, 0.0, dict(hit.meta))
    order = sorted(fused, key=lambda cid: -fused[cid])[:k]
    out = []
    for cid in order:
        h = best[cid]
        h.score = fused[cid]
        h.meta["rrf_score"] = fused[cid]
        out.append(h)
    return out


class HybridRetriever:
    """Runs every retriever to `depth`, then fuses the rankings with RRF."""

    def __init__(self, retrievers: Sequence[Retriever], depth: int = 50, rrf_k: int = 60,
                 weights: Sequence[float] | None = None):
        self.retrievers, self.depth, self.rrf_k, self.weights = list(retrievers), depth, rrf_k, weights
        if weights and len(weights) != len(self.retrievers):  # fail at start up, not on the first query
            raise ValueError(f"{len(weights)} weights for {len(self.retrievers)} retrievers")

    def search(self, query: str, k: int, groups: Sequence[str]) -> list[Hit]:
        rankings = [r.search(query, max(self.depth, k), groups) for r in self.retrievers]
        return rrf_fuse(rankings, k, self.rrf_k, self.weights)


class LLMReranker:
    """Second stage: an LLM scores each of the top candidates for relevance, then
    results are reordered by that score (ties keep the first stage order).
    Only used with a real model; the offline stack has no reranker."""

    def __init__(self, first_stage: Retriever, llm, candidates: int = 20):
        self.first_stage, self.llm, self.candidates = first_stage, llm, candidates

    def search(self, query: str, k: int, groups: Sequence[str]) -> list[Hit]:
        hits = self.first_stage.search(query, max(self.candidates, k), groups)
        scored = self.llm.score_passages(query, [h.chunk.text for h in hits])
        for h, s in zip(hits, scored):
            h.meta["rerank_score"] = s
        order = sorted(range(len(hits)), key=lambda i: (-scored[i], i))
        return [hits[i] for i in order[:k]]
