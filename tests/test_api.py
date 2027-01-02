import json
import logging
import time

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from docbridge.auth import AccessMap, AuthError, RateLimiter, TokenVerifier  # noqa: E402

from .conftest import ROOT  # noqa: E402

ISS, AUD = "https://idp.example", "docbridge-test"


@pytest.fixture(scope="module")
def keys():
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return private, other


def make_token(private, **overrides):
    now = int(time.time())
    claims = {"iss": ISS, "aud": AUD, "sub": "user-1", "iat": now, "exp": now + 600,
              "email": "alice@harbourline.example", "email_verified": True}
    claims.update(overrides)
    claims = {k: v for k, v in claims.items() if v is not None}
    return jwt.encode(claims, private, algorithm="RS256", headers={"kid": "k1"})


@pytest.fixture(scope="module")
def verifier(keys):
    access = AccessMap(users={"hr.lead@harbourline.example": ["hr"]}, domains={"harbourline.example": ["staff"]},
                       admins=["ops@harbourline.example"])
    return TokenVerifier(ISS, AUD, lambda token: keys[0].public_key(), access)


def test_valid_token_gives_groups_from_claim_and_access_map(keys, verifier):
    p = verifier.verify(make_token(keys[0], groups=["engineering"]))
    assert p.subject == "user-1"
    assert set(p.groups) == {"all", "staff", "engineering"}
    p = verifier.verify(make_token(keys[0], email="hr.lead@harbourline.example"))
    assert "hr" in p.groups


@pytest.mark.parametrize("claim, expected", [
    ("engineering hr", {"engineering", "hr"}),           # one space separated string
    (["engineering", None, 5, ["hr"], {"x": 1}, ""], {"engineering"}),  # only real names count
    ({"admin": False}, set()),                            # an object's keys are not groups
    (7, set()),                                           # used to be a TypeError, so a 500
    (True, set()),
])
def test_groups_claim_of_the_wrong_shape_gives_no_extra_groups(keys, verifier, claim, expected):
    p = verifier.verify(make_token(keys[0], groups=claim))
    assert set(p.groups) == {"all", "staff"} | expected


@pytest.mark.parametrize("verified", [False, "false", "False", "no", 1, "", None])
def test_unverified_email_is_not_used_for_groups(keys, verifier, verified):
    token = make_token(keys[0], email="hr.lead@harbourline.example", email_verified=verified)
    assert verifier.verify(token).groups == ("all",)


@pytest.mark.parametrize("email", [["hr.lead@harbourline.example"], 5, {"hr.lead@harbourline.example": 1}, "", "  "])
def test_email_claim_that_is_not_an_address_gives_no_email_groups(keys, verifier, email):
    p = verifier.verify(make_token(keys[0], email=email, groups=["engineering"]))
    assert p.email is None
    assert set(p.groups) == {"all", "engineering"}


@pytest.mark.parametrize("verified", [True, "true", "TRUE"])
def test_verified_email_as_bool_or_string_is_used_for_groups(keys, verifier, verified):
    token = make_token(keys[0], email="hr.lead@harbourline.example", email_verified=verified)
    assert "hr" in verifier.verify(token).groups


@pytest.mark.parametrize("change, message", [
    ({"exp": int(time.time()) - 120}, "(?i)expired"),
    ({"aud": "someone-else"}, "(?i)audience"),
    ({"iss": "https://evil.example"}, "(?i)issuer"),
    ({"sub": None}, "sub"),
    ({"sub": ""}, "sub"),
    ({"sub": "   "}, "sub"),
    ({"exp": None}, "exp"),
])
def test_bad_claims_are_rejected(keys, verifier, change, message):
    with pytest.raises(AuthError, match=message):
        verifier.verify(make_token(keys[0], **change))


def test_wrong_key_and_tampering_are_rejected(keys, verifier):
    with pytest.raises(AuthError):
        verifier.verify(make_token(keys[1]))
    header, payload, sig = make_token(keys[0]).split(".")
    forged = jwt.utils.base64url_encode(json.dumps({"iss": ISS, "aud": AUD, "sub": "admin", "iat": 1,
                                                    "exp": 9999999999, "groups": ["hr"]}).encode()).decode()
    with pytest.raises(AuthError):
        verifier.verify(f"{header}.{forged}.{sig}")


def test_alg_none_and_hs256_confusion_are_refused(keys, verifier):
    now = int(time.time())
    claims = {"iss": ISS, "aud": AUD, "sub": "x", "iat": now, "exp": now + 60, "groups": ["hr"]}
    unsigned = jwt.encode(claims, None, algorithm="none")
    with pytest.raises(AuthError, match="not accepted"):
        verifier.verify(unsigned)
    # The classic confusion attack: sign HS256 using the public key as the HMAC secret.
    pem = keys[0].public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    header = jwt.utils.base64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    body = jwt.utils.base64url_encode(json.dumps(claims).encode())
    import hashlib
    import hmac
    sig = jwt.utils.base64url_encode(hmac.new(pem, header + b"." + body, hashlib.sha256).digest())
    with pytest.raises(AuthError, match="not accepted"):
        verifier.verify((header + b"." + body + b"." + sig).decode())


def test_an_algorithm_that_does_not_fit_the_key_is_a_401_not_a_500(keys, verifier, client):
    # The provider's keys are RSA, but the header names ES256 (an accepted algorithm) and a kid that
    # finds one of them. No signing key is needed: the signature is junk, and PyJWT used to fail
    # preparing the RSA key for ES256 with a TypeError before it ever checked it.
    now = int(time.time())
    claims = {"iss": ISS, "aud": AUD, "sub": "x", "iat": now, "exp": now + 60}
    for alg in ("ES256", "ES384"):
        header = jwt.utils.base64url_encode(json.dumps({"alg": alg, "typ": "JWT", "kid": "k1"}).encode())
        body = jwt.utils.base64url_encode(json.dumps(claims).encode())
        token = (header + b"." + body + b"." + jwt.utils.base64url_encode(b"\x01" * 64)).decode()
        with pytest.raises(AuthError, match="does not match the signing key"):
            verifier.verify(token)
        r = TestClient(client.app, raise_server_exceptions=False).get("/me", headers={"Authorization": f"Bearer {token}"})
        assert r.status_code == 401 and "invalid token" in r.json()["detail"]


def test_issuer_from_env_is_matched_exactly_as_configured(keys, monkeypatch):
    # Some providers' issuer ends in a slash (Auth0's is "https://tenant.auth0.com/"), and the token's iss
    # carries it. from_env used to strip it, so every valid token from such a provider was refused.
    import io
    import urllib.request

    opened = []

    def urlopen(url, timeout):
        opened.append(url)
        return io.BytesIO(json.dumps({"jwks_uri": "https://tenant.example/jwks"}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setenv("DOCBRIDGE_OIDC_ISSUER", "https://tenant.example/")
    monkeypatch.setenv("DOCBRIDGE_OIDC_AUDIENCE", AUD)
    monkeypatch.delenv("DOCBRIDGE_OIDC_JWKS_URL", raising=False)
    monkeypatch.delenv("DOCBRIDGE_ACCESS_FILE", raising=False)
    v = TokenVerifier.from_env()
    assert opened == ["https://tenant.example/.well-known/openid-configuration"]  # no "//" before .well-known
    v.key_for_token = lambda token: keys[0].public_key()
    assert v.verify(make_token(keys[0], iss="https://tenant.example/")).subject == "user-1"
    with pytest.raises(AuthError, match="(?i)issuer"):
        v.verify(make_token(keys[0], iss="https://tenant.example"))


def test_rate_limiter_refills():
    now = [0.0]
    rl = RateLimiter(rate=60, burst=2, clock=lambda: now[0])
    assert rl.allow("a") and rl.allow("a") and not rl.allow("a")
    assert rl.allow("b")  # buckets are per subject
    now[0] += 1.0  # 60 per minute is one per second
    assert rl.allow("a") and not rl.allow("a")


def test_rate_limiter_retry_after_is_the_real_wait():
    now = [0.0]
    rl = RateLimiter(rate=6, burst=1, clock=lambda: now[0])  # one token every 10 s
    assert rl.retry_after("a") == 0
    assert rl.allow("a") and not rl.allow("a")
    assert rl.retry_after("a") == 10
    now[0] += 7.5
    assert rl.retry_after("a") == 3  # rounded up, so a client that waits this long gets in
    now[0] += 3.0
    assert rl.retry_after("a") == 0 and rl.allow("a")


def test_rate_limiter_forgets_buckets_that_have_refilled():
    # One entry per subject used to stay for good, so a long running server's table grew with every
    # caller it ever saw. A bucket back at full burst is forgotten; one still draining is kept.
    now = [0.0]
    rl = RateLimiter(rate=60, burst=2, clock=lambda: now[0])
    assert rl.allow("busy") and rl.allow("busy") and not rl.allow("busy")
    for i in range(RateLimiter.SWEEP_MIN - 2):
        assert rl.allow(f"once-{i}")
    now[0] += 1.5  # every one-off bucket is full again; "busy" has 1.5 of its 2 tokens
    assert rl.allow("trigger")  # reaches SWEEP_MIN entries and sweeps
    assert len(rl._buckets) < 10
    assert rl.allow("busy") and not rl.allow("busy")  # its limit carried over the sweep


@pytest.mark.parametrize("rate,burst", [(0, 10), (-30, 10), (float("nan"), 10), (float("inf"), 10), (30, 0)])
def test_rate_limiter_refuses_a_rate_or_burst_that_cannot_work(rate, burst):
    # DOCBRIDGE_RATE_PER_MIN=0 used to start fine, then every 429 divided by zero in retry_after and
    # answered 500; a negative rate drained buckets over time, and a burst of 0 never let anyone in.
    with pytest.raises(ValueError):
        RateLimiter(rate=rate, burst=burst)


@pytest.fixture(scope="module")
def client(keys, verifier):
    from docbridge.api import create_app

    app = create_app(verifier=verifier, limiter=RateLimiter(rate=600, burst=50))
    return TestClient(app)


def auth(keys, **claims):
    return {"Authorization": "Bearer " + make_token(keys[0], **claims)}


def test_api_requires_sign_in(client):
    assert client.post("/ask", json={"question": "hi"}).status_code == 401
    r = client.post("/ask", json={"question": "hi"}, headers={"Authorization": "Bearer nonsense"})
    assert r.status_code == 401 and "invalid token" in r.json()["detail"]


def test_api_answers_with_citations_and_enforces_groups(client, keys, caplog):
    q = {"question": "What is the merit budget for this salary review?"}
    with caplog.at_level(logging.INFO, logger="docbridge.audit"):
        staff = client.post("/ask", json=q, headers=auth(keys)).json()
        hr = client.post("/ask", json=q, headers=auth(keys, email="hr.lead@harbourline.example")).json()
    assert not staff["answered"]
    assert hr["answered"] and "4.5 percent" in hr["answer"]
    assert hr["citations"] == ["compensation_guidelines.pdf#p1"]
    lines = [json.loads(r.getMessage()) for r in caplog.records if r.name == "docbridge.audit"]
    assert [l["answered"] for l in lines[-2:]] == [False, True]
    assert all("user-1" not in json.dumps(l) for l in lines)  # subjects are hashed in the audit log


def test_me_and_admin_only_ingest(client, keys):
    assert client.get("/me", headers=auth(keys)).json()["groups"] == ["all", "staff"]
    assert client.post("/admin/ingest", headers=auth(keys)).status_code == 403
    r = client.post("/admin/ingest", headers=auth(keys, email="ops@harbourline.example"))
    assert r.status_code == 200 and r.json()["skipped_unchanged"] == r.json()["chunks"]


def test_rate_limit_returns_429(keys, verifier):
    from docbridge.api import create_app

    c = TestClient(create_app(verifier=verifier, limiter=RateLimiter(rate=1, burst=2)))
    codes = [c.post("/ask", json={"question": "hotel cap?"}, headers=auth(keys)).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    r = c.post("/ask", json={"question": "hotel cap?"}, headers=auth(keys))
    assert r.status_code == 429 and 55 <= int(r.headers["Retry-After"]) <= 60  # 1 a minute: about a minute


def test_web_app_and_question_limits(client, keys):
    assert "textContent" in client.get("/").text
    assert client.post("/ask", json={"question": ""}, headers=auth(keys)).status_code == 422
    assert client.post("/ask", json={"question": " \n\t "}, headers=auth(keys)).status_code == 422
    assert client.post("/ask", json={"question": "x" * 1001}, headers=auth(keys)).status_code == 422


def test_access_file_names_written_as_one_string(tmp_path):
    # set("hr") is {"h", "r"}: a single group written as a string gave the user the groups h and r, and a
    # single admin written as a string made nobody an admin.
    path = tmp_path / "access.json"
    path.write_text(json.dumps({"users": {"Alice@Harbourline.example": "hr"},
                                "domains": {"harbourline.example": "staff"},
                                "admins": "ops@harbourline.example"}))
    access = AccessMap.load(path)
    assert access.groups_for("alice@harbourline.example") == {"hr", "staff"}
    assert "admin" in access.groups_for("OPS@harbourline.example")
    for bad in ({"users": {"a@x.example": {"hr": True}}}, {"domains": {"x.example": ["staff", 3]}},
                {"admins": None}):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="access file"):
            AccessMap.load(path)


@pytest.mark.parametrize("bad, message", [
    (["ops@harbourline.example"], "must be an object"),
    ({"user": {"hr.lead@harbourline.example": ["hr"]}}, "unknown section 'user'"),
    ({"admin": ["ops@harbourline.example"]}, "unknown section 'admin'"),
    ({"users": ["hr.lead@harbourline.example"]}, "users must be an object"),
    ({"domains": "harbourline.example"}, "domains must be an object"),
])
def test_access_file_of_the_wrong_shape_is_refused_with_what_is_wrong(tmp_path, bad, message):
    # A misspelt section used to be skipped, so the users it listed got no groups and nobody was an admin.
    path = tmp_path / "access.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match=message):
        AccessMap.load(path)


@pytest.mark.parametrize("bad, message", [
    ({"users": {"hr.lead@harbourline.example": ["hr "]}}, "padded name 'hr '"),
    ({"domains": {"harbourline.example": [""]}}, "blank or padded"),
    ({"users": {" hr.lead@harbourline.example": ["hr"]}}, "padded name"),
    ({"admins": ["ops@harbourline.example "]}, "padded name"),
    ({"users": {"hr.lead": ["hr"]}}, "is not an email address"),
    ({"admins": ["ops"]}, "is not an email address"),
    ({"domains": {"@harbourline.example": ["staff"]}}, "the part after the @, such as 'harbourline.example'"),
])
def test_access_file_names_that_can_never_match_are_refused(tmp_path, bad, message):
    # Names are matched exactly: "hr " is not the manifest's group "hr", and "@harbourline.example" is never
    # the domain of a signed in address. Each used to load and quietly give its users nothing.
    path = tmp_path / "access.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match=message):
        AccessMap.load(path)


@pytest.mark.parametrize("bad, message", [
    ({"users": {"Alice@harbourline.example": ["hr"], "alice@harbourline.example": ["finance"]}},
     "users lists 'alice@harbourline.example' more than once"),
    ({"domains": {"Harbourline.example": ["staff"], "harbourline.example": ["ops"]}},
     "domains lists 'harbourline.example' more than once"),
])
def test_access_file_entries_that_differ_only_in_case_are_refused(tmp_path, bad, message):
    # Both entries are the same address once lowered, and the later one used to replace the earlier, so
    # alice silently lost hr (or every staff member lost staff) to whichever line came last in the file.
    path = tmp_path / "access.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match=message):
        AccessMap.load(path)
    path.write_text(json.dumps({"users": {"Alice@harbourline.example": ["hr"], "bob@harbourline.example": ["hr"]}}))
    assert "hr" in AccessMap.load(path).groups_for("alice@harbourline.example")


def test_example_access_file_loads():
    access = AccessMap.load(ROOT / "access.example.json")
    assert "admin" in access.groups_for("ops@harbourline.example")


def test_a_reingest_that_fails_part_way_rebuilds_bm25_from_the_store(tmp_path, monkeypatch):
    # The first batch of a reingest is written to the store before a later batch fails (a daily quota, say).
    # The old pipeline's BM25 index still held that chunk with its old groups, so a file just moved from "all"
    # to "hr" stayed retrievable by everyone through BM25 until a reingest got all the way through.
    import docbridge.api as api
    from docbridge.embed import HashingEmbedder

    monkeypatch.setenv("DOCBRIDGE_EMBEDDER", "hashing")
    monkeypatch.setenv("DOCBRIDGE_LLM", "offline")
    monkeypatch.delenv("DOCBRIDGE_DATABASE_URL", raising=False)
    (tmp_path / "bands.md").write_text("# Salary bands\nBand seven pays between nine and eleven thousand.\n\n"
                                       "# Bonuses\nThe bonus pool is two percent of payroll.\n")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"bands.md": {"groups": ["all"]}}))
    service = api.Service(tmp_path, [])
    question = "What does band seven pay?"
    assert service.pipeline.retrieve_only(question, [])

    class FailsOnSecondBatch(HashingEmbedder):
        calls = 0

        def embed_documents(self, texts):
            FailsOnSecondBatch.calls += 1
            if FailsOnSecondBatch.calls > 1:
                raise RuntimeError("daily quota")
            return super().embed_documents(texts)

    service.embedder = FailsOnSecondBatch()
    real_ingest = api.ingest_folder
    monkeypatch.setattr(api, "ingest_folder", lambda *a, **kw: real_ingest(*a, batch_size=1, **kw))
    manifest.write_text(json.dumps({"bands.md": {"groups": ["hr"]}}))
    with pytest.raises(RuntimeError, match="daily quota"):
        service.reload()
    moved = {c.chunk_id for c in service.store.all_chunks() if c.groups == ("hr",)}
    assert moved  # the first batch reached the store before the failure
    assert not moved & {h.chunk.chunk_id for h in service.pipeline.retrieve_only(question, [])}
