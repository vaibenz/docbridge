import math

import numpy as np
import pytest

from docbridge.embed import normalize_tokens
from docbridge.models import Chunk, Hit
from docbridge.retrieve import BM25Index, HybridRetriever, rrf_fuse

DOCS = [
    Chunk("a.pdf", "p1", 0, "Annual leave is 18 days per year for full time staff."),
    Chunk("b.pdf", "p1", 0, "Sick leave is 14 days. Hospitalisation leave is 60 days."),
    Chunk("c.pdf", "p1", 0, "The merit budget for the salary review is 4.5 percent.", groups=("hr",)),
    Chunk("d.pdf", "p1", 0, "Laptops must lock after 5 minutes and use disk encryption."),
]


def reference_bm25(query, docs, k1=1.2, b=0.75):
    """BM25 written the slow, obvious way, to check the vectorised index against."""
    toks = [normalize_tokens(f"{d.title} {d.text}") for d in docs]
    avg = sum(map(len, toks)) / len(toks)
    out = []
    for t_doc in toks:
        s = 0.0
        for term in dict.fromkeys(normalize_tokens(query)):
            df = sum(1 for t in toks if term in t)
            if not df:
                continue
            idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
            tf = t_doc.count(term)
            s += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(t_doc) / avg))
        out.append(s)
    return out


@pytest.mark.parametrize("query", ["annual leave days", "leave", "salary merit budget", "laptop encryption lock"])
def test_bm25_matches_reference(query):
    index = BM25Index.from_chunks(DOCS)
    expected = reference_bm25(query, DOCS)
    got = {h.chunk.source: h.score for h in index.search(query, 10, ["all", "hr"])}
    for doc, score in zip(DOCS, expected):
        assert got.get(doc.source, 0.0) == pytest.approx(score, rel=1e-5)


def test_bm25_respects_groups_and_updates():
    index = BM25Index.from_chunks(DOCS)
    assert index.search("merit budget", 5, ["all"]) == []
    assert index.search("merit budget", 5, ["hr"])[0].chunk.source == "c.pdf"
    index.remove([DOCS[0].chunk_id])
    assert all(h.chunk.source != "a.pdf" for h in index.search("annual leave", 5, ["all"]))
    index.add([DOCS[0]])
    assert index.search("annual leave", 1, ["all"])[0].chunk.source == "a.pdf"


def _hits(*names):
    return [Hit(Chunk(n, "p1", 0, n), 0.0) for n in names]


def test_rrf_arithmetic():
    fused = rrf_fuse([_hits("x", "y", "z"), _hits("y", "w")], k=4, rrf_k=60)
    scores = {h.chunk.source: h.score for h in fused}
    assert scores["y"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["x"] == pytest.approx(1 / 61)
    assert [h.chunk.source for h in fused][:2] == ["y", "x"]  # agreement beats one first place
    weighted = rrf_fuse([_hits("x"), _hits("w")], k=2, weights=[1.0, 2.0])
    assert weighted[0].chunk.source == "w"


def test_rrf_refuses_a_weight_count_that_does_not_match():
    # One weight for two rankings used to fuse the first ranking alone, silently.
    with pytest.raises(ValueError):
        rrf_fuse([_hits("x"), _hits("w")], k=2, weights=[1.0])
    with pytest.raises(ValueError):
        rrf_fuse([_hits("x")], k=2, weights=[1.0, 2.0])
    with pytest.raises(ValueError):
        HybridRetriever([_Fixed([]), _Fixed([])], weights=[1.0])


class _Fixed:
    def __init__(self, hits):
        self.hits = hits

    def search(self, query, k, groups):
        return [h for h in self.hits if set(h.chunk.groups) & set(groups)][:k]


def test_hybrid_never_returns_what_a_retriever_filtered():
    secret = Hit(Chunk("s.pdf", "p1", 0, "secret", groups=("hr",)), 1.0)
    public = Hit(Chunk("p.pdf", "p1", 0, "public"), 0.5)
    hybrid = HybridRetriever([_Fixed([secret, public]), _Fixed([public])])
    assert [h.chunk.source for h in hybrid.search("q", 5, ["all"])] == ["p.pdf"]


def test_wordllama_captures_paraphrase():
    pytest.importorskip("wordllama")
    from docbridge.embed import WordLlamaEmbedder

    emb = WordLlamaEmbedder()
    docs = emb.embed_documents([DOCS[0].text, DOCS[3].text])
    q = emb.embed_query("How many vacation days do employees get?")
    assert float(docs[0] @ q) > float(docs[1] @ q)
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-5)


def test_llm_reranker_reorders_by_score_and_keeps_order_on_ties():
    from docbridge.retrieve import LLMReranker

    class Scorer:
        def score_passages(self, question, passages):
            return [10.0 if "Laptops" in p else 1.0 for p in passages]

    first = _Fixed([Hit(d, 1.0) for d in DOCS if d.groups == ("all",)])
    out = LLMReranker(first, Scorer(), candidates=10).search("q", 2, ["all"])
    assert [h.chunk.source for h in out] == ["d.pdf", "a.pdf"]
    assert out[0].meta["rerank_score"] == 10.0


def test_gemini_rerank_scores_that_are_not_finite_numbers_count_as_zero():
    # JSON from a model can hold NaN, Infinity or a word. NaN compares false with everything, so one
    # NaN would scramble the reranker's sort; and one bad entry must not zero the whole list.
    from docbridge.llm import GeminiLLM

    llm = GeminiLLM.__new__(GeminiLLM)
    llm._text = lambda prompt, json_mode=False: '{"scores": [NaN, 9, "high", Infinity, -Infinity, "7"]}'
    assert llm.score_passages("q", ["a", "b", "c", "d", "e", "f"]) == [0.0, 9.0, 0.0, 0.0, 0.0, 7.0]

    llm._text = lambda prompt, json_mode=False: '{"scores": [3, NaN, 8, 1]}'
    from docbridge.retrieve import LLMReranker

    first = _Fixed([Hit(Chunk(f"{n}.md", "p1", 0, n), 1.0) for n in "wxyz"])
    out = LLMReranker(first, llm, candidates=4).search("q", 4, ["all"])
    assert [h.chunk.text for h in out] == ["y", "w", "z", "x"]


def test_gemini_grades_only_a_true_verdict_as_relevant():
    # A model in JSON mode sometimes quotes its booleans. bool("false") is True, so a chunk the grader
    # rejected went on to the generator, and a "relevant" string was graded one character at a time.
    from docbridge.llm import GeminiLLM

    llm = GeminiLLM.__new__(GeminiLLM)
    llm._text = lambda prompt, json_mode=False: '{"relevant": [true, "false", "true", 1, "no", false, " True "]}'
    assert llm.grade_many("q", list("abcdefg")) == [True, False, True, False, False, False, True]
    llm._text = lambda prompt, json_mode=False: '{"relevant": "false, true"}'
    assert llm.grade_many("q", ["a", "b"]) == [False, False]
    # One passage answered with one verdict, as the single passage prompt asks, is read like grade() reads it.
    for reply, verdict in [("true", True), ('"true"', True), ("false", False), ('"no"', False)]:
        llm._text = lambda prompt, json_mode=False, reply=reply: '{"relevant": %s}' % reply
        assert llm.grade_many("q", ["a"]) == [verdict]
    llm._text = lambda prompt, json_mode=False: '{"relevant": true}'
    assert llm.grade_many("q", ["a", "b"]) == [False, False]
    llm._text = lambda prompt, json_mode=False: '{"relevant": "false"}'
    assert llm.grade("q", "a") is False
    llm._text = lambda prompt, json_mode=False: '{"relevant": true}'
    assert llm.grade("q", "a") is True


def test_memory_store_search_is_safe_while_the_corpus_is_reingested():
    # POST /admin/ingest updates the store in place on one thread while /ask searches it on others. The search
    # iterated the chunk dict as it changed size ("dictionary changed size during iteration") and could find a
    # chunk whose vector was not stored yet, or already gone, so questions failed with a 500 during re-ingestion.
    import threading

    from docbridge.models import Chunk
    from docbridge.store import MemoryStore

    store = MemoryStore()
    rng = np.random.default_rng(0)
    base = [Chunk("a.md", "p1", i, f"text {i}") for i in range(5000)]
    store.upsert(base, rng.standard_normal((len(base), 8)).astype(np.float32))
    churn = [Chunk("b.md", "p1", i, f"churn {i}") for i in range(2000)]
    churn_vecs = rng.standard_normal((len(churn), 8)).astype(np.float32)
    errors: list[BaseException] = []
    done = threading.Event()

    def reingest():
        try:
            for _ in range(30):
                for i in range(0, len(churn), 50):
                    store.upsert(churn[i:i + 50], churn_vecs[i:i + 50])
                store.delete([c.chunk_id for c in churn])
        except BaseException as e:  # pragma: no cover - reported below
            errors.append(e)
        finally:
            done.set()

    writer = threading.Thread(target=reingest)
    writer.start()
    query = np.ones(8, dtype=np.float32)
    try:
        while not done.is_set():
            hits = store.search(query, 5, ["all"])
            assert len(hits) == 5
            store.count(), store.content_hashes(), store.all_chunks()
    except BaseException as e:
        errors.append(e)
    finally:
        writer.join()
    assert not errors, errors[0]


def test_bm25_first_searches_on_many_threads_all_see_the_whole_index():
    # The index is built by the first search. Questions run on a thread pool, so after start up or a re-ingest
    # several arrive together: a second thread rebuilding reset the postings to {} and refilled them while the
    # first was already searching them, and that question was scored on only some of its terms (or failed with
    # "dictionary changed size during iteration" if chunks were added meanwhile).
    import threading

    words = [f"term{i}" for i in range(400)]
    rng = np.random.default_rng(1)
    chunks = [Chunk(f"d{i}.md", "s1", 0, " ".join(rng.choice(words, 40))) for i in range(3000)]
    query = " ".join(words[:60])
    want = [(h.chunk.chunk_id, h.score) for h in BM25Index.from_chunks(chunks).search(query, 10, ["all"])]
    bad, errors = [], []
    for _ in range(10):
        index = BM25Index.from_chunks(chunks)
        start = threading.Barrier(8)

        def ask():
            try:
                start.wait()
                got = [(h.chunk.chunk_id, h.score) for h in index.search(query, 10, ["all"])]
                if got != want:
                    bad.append(got)
            except BaseException as e:  # pragma: no cover - reported below
                errors.append(e)

        threads = [threading.Thread(target=ask) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert not errors, errors[0]
    assert not bad, f"{len(bad)} searches saw a partial index"

    # Chunks added and removed while questions are searching: no search may fail.
    index = BM25Index.from_chunks(chunks)
    extra = [Chunk(f"x{i}.md", "s1", 0, " ".join(rng.choice(words, 40))) for i in range(500)]
    done = threading.Event()

    def churn():
        try:
            for _ in range(20):
                index.add(extra)
                index.remove([c.chunk_id for c in extra])
        except BaseException as e:  # pragma: no cover
            errors.append(e)
        finally:
            done.set()

    writer = threading.Thread(target=churn)
    writer.start()
    try:
        while not done.is_set():
            assert len(index.search(query, 10, ["all"])) == 10
    except BaseException as e:
        errors.append(e)
    finally:
        writer.join()
    assert not errors, errors[0]


def test_bm25_top_k_breaks_ties_at_the_cut_by_chunk_order():
    # Every even chunk scores the same, every odd one lower; a top k must be the first k of the full ranking.
    chunks = [Chunk(f"f{i:02d}.md", "s1", 0, "leave" if i % 2 == 0 else "leave policy") for i in range(7)]
    index = BM25Index.from_chunks(chunks)
    full = [h.chunk.source for h in index.search("leave", len(chunks), ["all"])]
    assert full[:4] == ["f00.md", "f02.md", "f04.md", "f06.md"]
    for k in range(1, len(chunks) + 1):
        assert [h.chunk.source for h in index.search("leave", k, ["all"])] == full[:k]


def test_memory_store_breaks_ties_by_storage_order():
    from docbridge.store import MemoryStore

    # Even chunks match the query exactly and tie; odd ones score lower. Ties keep the order they were stored in.
    chunks = [Chunk(f"f{i:02d}.md", "p1", 0, f"text {i}") for i in range(7)]
    vectors = np.array([[1.0, 0.0] if i % 2 == 0 else [0.6, 0.8] for i in range(7)], dtype=np.float32)
    store = MemoryStore()
    store.upsert(chunks, vectors)
    query = np.array([1.0, 0.0], dtype=np.float32)
    full = [h.chunk.source for h in store.search(query, len(chunks), ["all"])]
    assert full == ["f00.md", "f02.md", "f04.md", "f06.md", "f01.md", "f03.md", "f05.md"]
    for k in range(1, len(chunks) + 1):
        assert [h.chunk.source for h in store.search(query, k, ["all"])] == full[:k]


class _GenaiError(Exception):
    def __init__(self, code, message=""):
        super().__init__(message or f"{code} error")
        self.code = code


class _FakeModels:
    """Stands in for client.models: answers with `reply`, or raises the 400 `fails(thinking_off)` says to."""

    def __init__(self, fails):
        self.fails, self.calls = fails, []

    def generate_content(self, model, contents, config):
        thinking_off = config.thinking_config is not None
        self.calls.append(thinking_off)
        if self.fails(contents, thinking_off):
            raise _GenaiError(400, "invalid argument")

        class R:
            text = "ok"
        return R()


def _gemini_with(fails):
    from types import SimpleNamespace

    from docbridge.llm import GeminiLLM
    from docbridge.quota import Pacer

    llm = GeminiLLM.__new__(GeminiLLM)
    llm.pacer, llm.model, llm.spotlighting, llm._thinking_off = Pacer(1000), "m", True, True
    llm.client = SimpleNamespace(models=_FakeModels(fails))
    return llm


def test_gemini_keeps_thinking_off_when_a_400_was_about_something_else():
    # A 400 is retried once with the model's default thinking, in case the model refuses a zero budget. When
    # the retry fails too, the 400 was about the prompt, and thinking must stay off for every later request.
    llm = _gemini_with(lambda prompt, thinking_off: prompt == "bad")
    with pytest.raises(_GenaiError):
        llm._text("bad")
    assert llm._thinking_off is True
    assert llm._text("good") == "ok"
    assert llm.client.models.calls == [True, False, True]


def test_gemini_turns_thinking_on_for_good_when_the_model_refuses_a_zero_budget():
    llm = _gemini_with(lambda prompt, thinking_off: thinking_off)
    assert llm._text("a") == "ok"
    assert llm._text("b") == "ok"
    assert llm._thinking_off is False
    assert llm.client.models.calls == [True, False, False]


def test_gemini_books_a_pacer_slot_for_the_retry_of_a_400():
    # The retry with thinking on is a second request to the same quota, so the pacer must count it: a pace of
    # 2 a minute leaves room for no third request after a retried one until the minute has passed.
    from docbridge.quota import Pacer

    now, waits = [0.0], []

    def sleep(s):
        waits.append(s)
        now[0] += s

    llm = _gemini_with(lambda prompt, thinking_off: thinking_off)
    llm.pacer = Pacer(2, clock=lambda: now[0], sleep=sleep)
    llm._text("a")
    assert waits == []
    llm._text("b")
    assert waits and sum(waits) >= 60
