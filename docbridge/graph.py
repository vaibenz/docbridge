"""The corrective RAG loop as a LangGraph state machine.

    retrieve -> grade --(relevant chunks)--> generate -> END
                  |
                  +--(none, retries left)--> rewrite -> retrieve
                  |
                  +--(none, no retries)----> fallback -> END

Grading every retrieved chunk before generation is what keeps answers grounded:
the generator only ever sees chunks a grader accepted, and when nothing passes,
the system says so instead of guessing.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Sequence, TypedDict

from langgraph.graph import END, START, StateGraph

from .embed import Embedder
from .llm import IDK, LLM
from .models import Hit
from .retrieve import BM25Index, DenseRetriever, HybridRetriever, Retriever
from .security import guard_answer
from .store.base import VectorStore

PUBLIC_GROUP = "all"

# "[1]", and the grouped "[1, 3]" that models often write for a sentence drawn from two passages.
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def _decline_key(text: str) -> str:
    """The answer with its citations, case, spacing and wrapping quotes, asterisks and full stop left out."""
    return " ".join(_CITATION.sub(" ", text).split()).casefold().strip("\"'*_.\u201c\u201d ")


_IDK_KEY = _decline_key(IDK)


class RagState(TypedDict, total=False):
    question: str
    groups: list[str]
    query: str
    tried: list[str]
    attempts: int
    hits: list[Hit]
    searched: list[Hit]
    relevant: list[Hit]
    answer: str
    citations: list[str]
    removed: list[str]
    steps: list[str]


@dataclass
class RagResult:
    question: str
    answer: str
    citations: list[str]
    retrieved: list[Hit]
    relevant: list[Hit]
    rewrites: int
    final_query: str
    steps: list[str]
    latency_ms: float
    removed: list[str] = None
    # Every hit of every retrieval in the loop, the rewritten queries' included. `retrieved` is only the last
    # retrieval's, so a check on it alone never sees what an earlier rewrite brought back.
    searched: list[Hit] = None

    @property
    def answered(self) -> bool:
        return self.answer != IDK


def build_graph(retriever: Retriever, llm: LLM, k: int = 5, max_rewrites: int = 2, guard: bool = True,
                allowed_domains: Sequence[str] = ()):
    def retrieve(state: RagState) -> RagState:
        groups = sorted(set(state.get("groups", [])) | {PUBLIC_GROUP})
        hits = retriever.search(state["query"], k, groups)
        return {"hits": hits, "searched": state.get("searched", []) + hits,
                "steps": state.get("steps", []) + [f"retrieve:{state['query']}"]}

    def grade(state: RagState) -> RagState:
        hits = state["hits"]
        if hasattr(llm, "grade_many"):  # one request for all chunks when the model supports it
            verdicts = llm.grade_many(state["question"], [h.chunk.text for h in hits]) if hits else []
        else:
            verdicts = [llm.grade(state["question"], h.chunk.text) for h in hits]
        relevant = [h for h, ok in zip(hits, verdicts) if ok]
        return {"relevant": relevant, "steps": state["steps"] + [f"grade:{len(relevant)}/{len(state['hits'])}"]}

    def decide(state: RagState) -> str:
        if state["relevant"]:
            return "generate"
        return "rewrite" if state.get("attempts", 0) < max_rewrites else "fallback"

    def _norm(query: str) -> str:
        return " ".join(query.split()).casefold()

    def rewrite(state: RagState) -> RagState:
        attempts = state.get("attempts", 0)
        tried = state.get("tried") or [_norm(state["query"])]
        query = llm.rewrite(state["question"], attempts)
        return {"query": query, "attempts": attempts + 1, "tried": tried + [_norm(query)],
                "steps": state["steps"] + ["rewrite"]}

    def after_rewrite(state: RagState) -> str:
        # Gemini rewrites at temperature 0, so a second rewrite of the same question is usually the
        # first one again. Searching and grading a query that already found nothing finds nothing again
        # and spends a grading request, so a repeated query goes straight to the fallback.
        # A blank rewrite is no query at all: the offline model's for a question of nothing but stop words
        # ("Is it?"), say. Searched, it brought back whatever chunks a blank query lands on and spent a
        # grading request judging them against the question, so it goes straight to the fallback too.
        last = state["tried"][-1]
        return "fallback" if not last or last in state["tried"][:-1] else "retrieve"

    def generate(state: RagState) -> RagState:
        relevant = state["relevant"]
        answer = llm.generate(state["question"], relevant)
        steps = state["steps"] + ["generate"]
        removed: list[str] = []
        if guard:
            answer, removed = guard_answer(answer, allowed_domains)
            if removed:
                steps.append(f"guard:removed {len(removed)}")
            # An answer that was nothing but an image or a link (an injected exfiltration image, say), with
            # perhaps a citation after it, is nothing once the guard has run. It used to come back as a blank
            # answer counted as answered, with the removed passage still cited, where the model's own empty
            # reply already declines.
            if not _CITATION.sub("", answer).strip():
                answer = IDK
        # The prompt asks for the decline word for word, but a model often cites it ("... access to. [1]"),
        # drops the full stop or wraps it in quotes or bold. Any of those used to count as answered, citing the
        # passage, so /ask reported a decline as an answer and the eval scored it as a failed refusal.
        if _decline_key(answer) == _IDK_KEY:
            answer = IDK
        cited = sorted({int(n) for group in _CITATION.findall(answer) for n in group.split(",")
                        if 0 < int(n) <= len(relevant)})
        # Citations are page or row references, and a page is often split into several chunks: an answer
        # citing [1] and [2] from the same page listed that page twice. Each source is listed once.
        citations = list(dict.fromkeys(relevant[n - 1].chunk.ref for n in cited))
        return {"answer": answer, "citations": citations, "removed": removed, "steps": steps}

    def fallback(state: RagState) -> RagState:
        return {"answer": IDK, "citations": [], "steps": state["steps"] + ["fallback"]}

    g = StateGraph(RagState)
    for name, fn in [("retrieve", retrieve), ("grade", grade), ("rewrite", rewrite),
                     ("generate", generate), ("fallback", fallback)]:
        g.add_node(name, fn)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", decide, {"generate": "generate", "rewrite": "rewrite", "fallback": "fallback"})
    g.add_conditional_edges("rewrite", after_rewrite, {"retrieve": "retrieve", "fallback": "fallback"})
    g.add_edge("generate", END)
    g.add_edge("fallback", END)
    return g.compile()


def default_retriever(store: VectorStore, embedder: Embedder, mode: str = "hybrid") -> Retriever:
    """dense, bm25 or hybrid. The BM25 index is built from what the store holds."""
    dense = DenseRetriever(store, embedder)
    if mode == "dense":
        return dense
    bm25 = BM25Index.from_chunks(store.all_chunks())
    if mode == "bm25":
        return bm25
    # Plain RRF: weights tuned on SQuAD favour BM25 heavily because SQuAD questions reuse the
    # paragraph's words; real questions paraphrase more, so the default does not bake that in.
    return HybridRetriever([bm25, dense])


class RagPipeline:
    def __init__(self, store: VectorStore, embedder: Embedder, llm: LLM, k: int = 5, max_rewrites: int = 2,
                 retriever: Retriever | None = None, mode: str = "hybrid", guard: bool = True,
                 allowed_domains: Sequence[str] = ()):
        # A k below 1 does not mean "nothing": the memory store slices its ranking with [:k], so k=-1
        # retrieved every chunk but the last, and pgvector refuses a negative LIMIT mid request.
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be a whole number of at least 1, got {k!r}")
        if isinstance(max_rewrites, bool) or not isinstance(max_rewrites, int) or max_rewrites < 0:
            raise ValueError(f"max_rewrites must be a whole number of at least 0, got {max_rewrites!r}")
        self.store, self.embedder, self.llm, self.k = store, embedder, llm, k
        self.retriever = retriever or default_retriever(store, embedder, mode)
        self.graph = build_graph(self.retriever, llm, k=k, max_rewrites=max_rewrites, guard=guard,
                                 allowed_domains=allowed_domains)

    def retrieve_only(self, question: str, groups: Sequence[str]) -> list[Hit]:
        groups = sorted(set(groups) | {PUBLIC_GROUP})
        return self.retriever.search(question, self.k, groups)

    def ask(self, question: str, groups: Sequence[str] = ()) -> RagResult:
        start = time.perf_counter()
        state = self.graph.invoke({"question": question, "query": question, "groups": list(groups),
                                   "attempts": 0, "steps": []})
        return RagResult(
            question=question,
            answer=state["answer"],
            citations=state.get("citations", []),
            retrieved=state.get("hits", []),
            relevant=state.get("relevant", []),
            rewrites=state.get("attempts", 0),
            final_query=state.get("query", question),
            steps=state.get("steps", []),
            latency_ms=(time.perf_counter() - start) * 1000,
            removed=state.get("removed", []),
            searched=state.get("searched", []),
        )
