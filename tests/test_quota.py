import types

import numpy as np
import pytest

from docbridge.quota import DailyQuotaExhausted, EmbeddingCache, Pacer, with_backoff


class FakeClock:
    def __init__(self):
        self.t = 0.0
        self.slept = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


def test_pacer_waits_for_the_window_to_roll():
    clock = FakeClock()
    p = Pacer(100, clock=clock, sleep=clock.sleep)
    p.acquire(60)
    p.acquire(40)
    assert clock.t == 0
    p.acquire(10)  # the window is full until the first batch is 60 s old
    assert clock.t == pytest.approx(60)


@pytest.mark.parametrize("per_minute", [0, -5, 1.5, True])
def test_pacer_refuses_a_pace_that_would_not_pace(per_minute):
    with pytest.raises(ValueError):
        Pacer(per_minute)


def test_pacer_of_one_a_minute_still_paces():
    clock = FakeClock()
    p = Pacer(1, clock=clock, sleep=clock.sleep)
    p.acquire()
    p.acquire()
    assert clock.t == pytest.approx(60)


def test_pacer_lets_only_the_pace_through_when_threads_race_for_it():
    # The server's worker threads share one pacer. Unlocked, several could see room for one more request
    # and all send it, or one could sum the log while another changed it ("deque mutated during iteration").
    import sys
    import threading

    class WouldWait(Exception):
        pass

    def sleep(s):
        raise WouldWait  # the clock never moves, so only the first request in the window may go

    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # switch threads as often as possible, so a race shows up
    try:
        for _ in range(100):
            p = Pacer(1, clock=lambda: 0.0, sleep=sleep)
            barrier = threading.Barrier(16)
            sent, errors = [], []

            def worker():
                barrier.wait()
                try:
                    p.acquire()
                    sent.append(1)
                except WouldWait:
                    pass
                except Exception as e:
                    errors.append(e)

            threads = [threading.Thread(target=worker) for _ in range(16)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert errors == [] and len(sent) == 1
    finally:
        sys.setswitchinterval(old)


class ApiError(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


def test_backoff_honours_retry_delay_then_succeeds():
    calls, slept = [], []

    def call():
        calls.append(1)
        if len(calls) < 3:
            raise ApiError(429, "Quota exceeded for metric PerMinute. Please retry in 7.5s.")
        return "ok"

    assert with_backoff(call, sleep=slept.append) == "ok"
    assert slept == [8.5, 8.5]


@pytest.mark.parametrize("message, wait", [
    ("429 RESOURCE_EXHAUSTED. {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '41s'}", 42),
    ("429 RESOURCE_EXHAUSTED. {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '41.5s'}", 42.5),
    ('429 {"error": {"details": [{"retryDelay": "30s"}]}}', 31),
])
def test_backoff_reads_retry_delay_with_a_fraction_or_json_quotes(message, wait):
    calls, slept = [], []

    def call():
        calls.append(1)
        if len(calls) < 2:
            raise ApiError(429, message)
        return "ok"

    assert with_backoff(call, sleep=slept.append) == "ok"
    assert slept == [wait]


def test_backoff_stops_at_a_daily_cap_and_does_not_retry_client_errors():
    with pytest.raises(DailyQuotaExhausted):
        with_backoff(lambda: (_ for _ in ()).throw(ApiError(429, "quotaId: EmbedContentRequestsPerDayPerUser")),
                     sleep=lambda s: None)
    calls = []

    def bad_request():
        calls.append(1)
        raise ApiError(400, "invalid argument")

    with pytest.raises(ApiError):
        with_backoff(bad_request, sleep=lambda s: None)
    assert len(calls) == 1


def test_backoff_gives_up_with_the_servers_own_error_after_the_last_attempt():
    # Only waits that ended in a success were tested, so a last attempt that was retried like the others, and fell
    # out of the loop into the "unreachable" AssertionError instead of re-raising the 503, passed every test.
    calls, slept = [], []

    def overloaded():
        calls.append(1)
        raise ApiError(503, "The model is overloaded. Please try again later.")

    with pytest.raises(ApiError) as e:
        with_backoff(overloaded, sleep=slept.append)
    assert e.value.code == 503
    assert len(calls) == 12
    # 2 s doubling to the 2 minute cap, plus the 1 s added to each: no wait after the last attempt.
    assert slept == [3, 5, 9, 17, 33, 65, 121, 121, 121, 121, 121]
    assert 11 * 60 < sum(slept) < 13 * 60


def test_cache_round_trip(tmp_path):
    cache = EmbeddingCache(tmp_path / "e.sqlite")
    k = EmbeddingCache.key("m", 3, "RETRIEVAL_QUERY", "hello")
    cache.put_many({k: np.array([1, 2, 3], dtype=np.float32)})
    again = EmbeddingCache(tmp_path / "e.sqlite").get_many([k, "missing"])
    assert list(again) == [k] and again[k].tolist() == [1, 2, 3]


def test_cache_works_from_a_thread_other_than_the_one_that_opened_it(tmp_path):
    # The server opens the cache on the main thread at start up and embeds questions on worker threads.
    import threading

    cache = EmbeddingCache(tmp_path / "e.sqlite")
    keys = [EmbeddingCache.key("m", 3, "RETRIEVAL_QUERY", f"q{i}") for i in range(8)]
    errors = []

    def worker(k):
        try:
            cache.put_many({k: np.array([1, 2, 3], dtype=np.float32)})
            assert list(cache.get_many([k])) == [k]
        except Exception as e:  # collected, since an assert in a thread would not fail the test
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(k,)) for k in keys]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert sorted(cache.get_many(keys)) == sorted(keys)


def test_gemini_embedder_uses_the_cache_and_survives_a_429(tmp_path, monkeypatch):
    pytest.importorskip("google.genai")
    from google import genai

    batches, failed = [], []

    class Models:
        def embed_content(self, model, contents, config):
            batches.append(list(contents))
            if not failed:
                failed.append(1)
                raise ApiError(429, "PerMinute. Please retry in 0s.")
            return types.SimpleNamespace(embeddings=[types.SimpleNamespace(values=[float(len(t)), 1.0, 0.0])
                                                     for t in contents])

    monkeypatch.setattr(genai, "Client", lambda: types.SimpleNamespace(models=Models()))
    monkeypatch.setattr("docbridge.quota.time.sleep", lambda s: None)
    from docbridge.embed import GeminiEmbedder

    emb = GeminiEmbedder(dim=3, batch_size=2, cache_path=str(tmp_path / "c.sqlite"))
    first = emb.embed_documents(["a", "bb", "ccc"])
    assert batches == [["a", "bb"], ["a", "bb"], ["ccc"]]  # the 429'd batch was retried
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0)
    batches.clear()
    again = GeminiEmbedder(dim=3, batch_size=2, cache_path=str(tmp_path / "c.sqlite")).embed_documents(["ccc", "a", "dddd"])
    assert batches == [["dddd"]]  # only the new text goes to the API
    assert np.allclose(again[0], first[2]) and np.allclose(again[1], first[0])


def test_gemini_embedder_keeps_every_minute_inside_the_pace(monkeypatch):
    # With a pace below the batch size (DOCBRIDGE_GEMINI_EMBED_PER_MIN=20, batches of 50), the pacer
    # counted each batch of 50 as 20, so 50 texts went out every minute against a quota of 20.
    pytest.importorskip("google.genai")
    from google import genai

    clock = FakeClock()
    sent = []  # (time, texts in the request)

    class Models:
        def embed_content(self, model, contents, config):
            sent.append((clock.t, len(contents)))
            return types.SimpleNamespace(embeddings=[types.SimpleNamespace(values=[1.0, 0.0, 0.0])
                                                     for _ in contents])

    monkeypatch.setattr(genai, "Client", lambda: types.SimpleNamespace(models=Models()))
    monkeypatch.delenv("DOCBRIDGE_EMBED_CACHE", raising=False)
    from docbridge.embed import GeminiEmbedder

    emb = GeminiEmbedder(dim=3, batch_size=50, per_minute=20)
    emb.pacer.clock, emb.pacer.sleep = clock, clock.sleep
    assert emb.embed_documents([f"text {i}" for i in range(100)]).shape == (100, 3)
    assert sum(n for _, n in sent) == 100
    for t, _ in sent:
        assert sum(n for s, n in sent if t <= s < t + 60) <= 20


@pytest.mark.parametrize("reply", ["short", "wrong_dim", "none"])
def test_gemini_embedder_refuses_a_bad_reply_and_caches_none_of_it(tmp_path, monkeypatch, reply):
    pytest.importorskip("google.genai")
    from google import genai

    class Models:
        def embed_content(self, model, contents, config):
            if reply == "none":
                return types.SimpleNamespace(embeddings=None)
            dim = 4 if reply == "wrong_dim" else 3
            vecs = [types.SimpleNamespace(values=[1.0] * dim) for _ in contents]
            return types.SimpleNamespace(embeddings=vecs[:-1] if reply == "short" else vecs)

    monkeypatch.setattr(genai, "Client", lambda: types.SimpleNamespace(models=Models()))
    from docbridge.embed import GeminiEmbedder

    path = tmp_path / "c.sqlite"
    with pytest.raises(RuntimeError, match="Gemini returned"):
        GeminiEmbedder(dim=3, batch_size=10, cache_path=str(path)).embed_documents(["a", "bb", "ccc"])
    keys = [EmbeddingCache.key("gemini-embedding-001", 3, "RETRIEVAL_DOCUMENT", t) for t in ["a", "bb", "ccc"]]
    assert EmbeddingCache(path).get_many(keys) == {}
