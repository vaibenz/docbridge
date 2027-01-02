"""Who is asking, and which groups they are in.

Production: OpenID Connect. The web app signs the user in with any OIDC provider
(Google, Microsoft Entra ID, Okta, Auth0) and sends the ID or access token as
`Authorization: Bearer <token>`. The server verifies it locally:

* the signature, with the provider's public keys (JWKS, fetched and cached);
* only asymmetric algorithms (RS256, ES256 and friends). Accepting HS256 here
  would let an attacker sign tokens with the public key, and "none" would
  accept unsigned ones, so both are refused before the key is even looked up;
* issuer, audience, expiry and not-before, with a little clock skew;
* a subject, and for email based mapping a verified email.

Groups come from a claim in the token (`groups` by default, as Entra ID and Okta
can issue) and from an access file mapping emails and email domains to groups,
for providers like Google whose tokens carry no groups. Everyone also gets
`all`. Unknown users get only `all`, never more.

Development: DOCBRIDGE_AUTH=dev trusts an X-Dev-User header and X-Dev-Groups.
The server logs a warning on every request in that mode.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import jwt

ASYMMETRIC = ["RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384", "ES512", "EdDSA"]


class AuthError(Exception):
    pass


@dataclass(frozen=True)
class Principal:
    subject: str
    email: str | None
    groups: tuple[str, ...]


@dataclass
class AccessMap:
    """Emails and email domains to groups, from a JSON file:

        {"users": {"alice@harbourline.example": ["hr"]},
         "domains": {"harbourline.example": ["staff"]},
         "admins": ["ops@harbourline.example"]}
    """

    users: dict[str, list[str]] = field(default_factory=dict)
    domains: dict[str, list[str]] = field(default_factory=dict)
    admins: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path | None) -> "AccessMap":
        if not path:
            return cls()
        data = json.loads(Path(path).read_text())
        # A file of the wrong shape used to stop the server with an AttributeError naming nothing, and a
        # misspelt section ("user", "admin") was skipped without a word: everyone it listed silently got no
        # groups, or nobody was an admin. Either is refused at start up with what is wrong.
        if not isinstance(data, dict):
            raise ValueError(f"access file: must be an object with users, domains and admins, got {type(data).__name__}")
        unknown = sorted(set(data) - {"users", "domains", "admins"})
        if unknown:
            raise ValueError(f"access file: unknown section {', '.join(map(repr, unknown))}, "
                             "expected users, domains or admins")
        users, domains = _mapping("users", data.get("users", {})), _mapping("domains", data.get("domains", {}))
        admins = _names("admins", data.get("admins", []))
        # Every name here is matched exactly, so one that can never match locked someone out with nothing
        # to say why: "hr " is not the manifest's "hr", " alice@x" is no signed in address, and a domain
        # written "@harbourline.example" is never the part after the @ that it is compared with.
        for where, email in [("users", k) for k in users] + [("admins", a) for a in admins]:
            _exact(where, email)
            if email.count("@") != 1:
                raise ValueError(f"access file: {where} entry {email!r} is not an email address")
        for d in domains:
            _exact("domains", d)
            if "@" in d:
                raise ValueError(f"access file: domain {d!r} must be the part after the @, such as {d.rsplit('@', 1)[-1]!r}")
        for where, groups in [(f"users.{k}", v) for k, v in users.items()] + [(f"domains.{k}", v) for k, v in domains.items()]:
            for g in _names(where, groups):
                _exact(where, g)
        # Emails and domains are matched ignoring case, so "Alice@x" and "alice@x" are one person. Lowered
        # into one dict below, the later entry replaced the earlier one and its groups were dropped unsaid.
        for where, names in (("users", users), ("domains", domains)):
            lowered = [n.lower() for n in names]
            twice = sorted({n for n in lowered if lowered.count(n) > 1})
            if twice:
                raise ValueError(f"access file: {where} lists {', '.join(map(repr, twice))} more than once "
                                 "(names are matched ignoring case); merge the entries into one")
        return cls({k.lower(): _names(f"users.{k}", v) for k, v in users.items()},
                   {k.lower(): _names(f"domains.{k}", v) for k, v in domains.items()},
                   [a.lower() for a in admins])

    def groups_for(self, email: str | None) -> set[str]:
        if not email:
            return set()
        email = email.lower()
        out = set(self.users.get(email, []))
        out |= set(self.domains.get(email.rsplit("@", 1)[-1], []))
        if email in self.admins:
            out.add("admin")
        return out


def _mapping(where: str, value: object) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"access file: {where} must be an object of names to groups, got {value!r}")
    return value


def _exact(where: str, name: str) -> None:
    if not name.strip() or name != name.strip():
        raise ValueError(f"access file: {where} has a blank or padded name {name!r}")


def _names(where: str, value: object) -> list[str]:
    """A list of names, or one name as a plain string. set("hr") is {"h", "r"}, so "users": {"a@x": "hr"}
    used to give alice the groups h and r, and "admins": "ops@x" made nobody an admin. A string is now one
    name, and anything else stops the server at start up with the entry named."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return value
    raise ValueError(f"access file: {where} must be a list of names, got {value!r}")


class TokenVerifier:
    def __init__(self, issuer: str, audience: str, key_for_token: Callable[[str], object],
                 access: AccessMap | None = None, groups_claim: str = "groups", leeway: int = 30):
        self.issuer, self.audience = issuer, audience
        self.key_for_token = key_for_token
        self.access = access or AccessMap()
        self.groups_claim, self.leeway = groups_claim, leeway

    @classmethod
    def from_env(cls) -> "TokenVerifier":
        # The token's iss is compared with the issuer exactly as configured, as OpenID Connect requires. It used
        # to lose its trailing slash here, so a provider whose issuer ends in one (Auth0's is "https://tenant/")
        # had every valid token refused as "Invalid issuer". Only the discovery URL is built without it.
        issuer = os.environ["DOCBRIDGE_OIDC_ISSUER"].strip()
        jwks_url = os.environ.get("DOCBRIDGE_OIDC_JWKS_URL") or _discover_jwks(issuer)
        client = jwt.PyJWKClient(jwks_url, cache_keys=True, lifespan=3600)
        return cls(issuer, os.environ["DOCBRIDGE_OIDC_AUDIENCE"],
                   lambda token: client.get_signing_key_from_jwt(token).key,
                   AccessMap.load(os.environ.get("DOCBRIDGE_ACCESS_FILE")),
                   os.environ.get("DOCBRIDGE_GROUPS_CLAIM", "groups"))

    def verify(self, token: str) -> Principal:
        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError as e:
            raise AuthError("malformed token") from e
        if header.get("alg") not in ASYMMETRIC:
            raise AuthError(f"algorithm {header.get('alg')!r} is not accepted")
        try:
            key = self.key_for_token(token)
        except jwt.PyJWTError as e:
            raise AuthError(str(e)) from e
        try:
            claims = jwt.decode(token, key, algorithms=ASYMMETRIC, audience=self.audience,
                                issuer=self.issuer, leeway=self.leeway,
                                options={"require": ["exp", "iat", "iss", "aud", "sub"]})
        except jwt.PyJWTError as e:
            raise AuthError(str(e)) from e
        except (TypeError, ValueError) as e:
            # The header picks the algorithm and the kid picks the key, so anyone can pair ES256 with an RSA key
            # from the provider's JWKS. PyJWT then fails preparing the key with a TypeError ("Expecting a
            # PEM-formatted key") before it looks at the signature: a 500 for a token nobody had to sign.
            raise AuthError(f"algorithm {header.get('alg')!r} does not match the signing key") from e
        # PyJWT checks that sub is a string, but "" or "  " passes: every such token would share one rate
        # limit bucket and one audit identity, so a subject that names nobody is refused.
        if not claims["sub"].strip():
            raise AuthError("token has a blank sub claim")
        email = claims.get("email") if _is_verified(claims.get("email_verified")) else None
        # Only a string is an address. A list, number or object here used to reach email.lower() in the
        # access map and fail with an AttributeError: a 500 for a validly signed token.
        if not isinstance(email, str) or not email.strip():
            email = None
        groups = set(_claim_groups(claims.get(self.groups_claim))) | self.access.groups_for(email) | {"all"}
        return Principal(claims["sub"], email, tuple(sorted(groups)))


def _claim_groups(value: object) -> list[str]:
    """Group names from the groups claim: a list of strings, or one space separated string.

    Anything else gives no groups. A number used to fail with a TypeError (a 500 for a validly signed
    token), an object gave its keys as groups ({"admin": false} made the user an admin), and None or
    nested values in a list became groups named "None" or "['hr']"."""
    if isinstance(value, str):
        return value.split()
    if isinstance(value, list):
        return [g for g in value if isinstance(g, str) and g]
    return []


def _is_verified(value: object) -> bool:
    """True only for a real JSON true, or the string "true" that some providers (Cognito) send.

    A plain truthiness check would read the string "false" as verified and hand an
    unverified email the groups the access file gives that address."""
    return value is True or (isinstance(value, str) and value.strip().lower() == "true")


def _discover_jwks(issuer: str) -> str:
    import urllib.request

    with urllib.request.urlopen(f"{issuer.rstrip('/')}/.well-known/openid-configuration", timeout=10) as r:
        return json.load(r)["jwks_uri"]


class RateLimiter:
    """Token bucket per subject: `rate` requests per minute, bursts up to `burst`."""

    def __init__(self, rate: float = 30, burst: int = 10, clock: Callable[[], float] = time.monotonic):
        # Refused at start up: a rate of 0 made every 429 divide by zero working out Retry-After (a 500),
        # a negative one drained buckets as time passed, and a burst under 1 never lets anyone in.
        if not (math.isfinite(rate) and rate > 0):
            raise ValueError(f"rate must be a positive number of requests per minute, got {rate}")
        if burst < 1:
            raise ValueError(f"burst must be at least 1, got {burst}")
        self.per_second, self.burst, self.clock = rate / 60.0, burst, clock
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()
        # A bucket that has refilled to `burst` is the same as no bucket, so it can be forgotten. Without
        # that the table kept one entry for every subject that ever asked, and grew for as long as the
        # server ran. A sweep runs when the table doubles past its size after the last one, so its cost
        # is spread over the requests that grew it.
        self._sweep_at = self.SWEEP_MIN

    SWEEP_MIN = 1024

    def _sweep(self, now: float) -> None:
        full = [k for k, (tokens, last) in self._buckets.items()
                if tokens + (now - last) * self.per_second >= self.burst]
        for k in full:
            del self._buckets[k]
        self._sweep_at = max(self.SWEEP_MIN, 2 * len(self._buckets))

    def allow(self, key: str) -> bool:
        now = self.clock()
        with self._lock:
            tokens, last = self._buckets.get(key, (float(self.burst), now))
            tokens = min(self.burst, tokens + (now - last) * self.per_second)
            if tokens < 1:
                self._buckets[key] = (tokens, now)
                return False
            self._buckets[key] = (tokens - 1, now)
            if len(self._buckets) >= self._sweep_at:
                self._sweep(now)
            return True

    def retry_after(self, key: str) -> int:
        """Whole seconds until `key` has a token again (0 if it has one now), for a 429's Retry-After."""
        now = self.clock()
        with self._lock:
            tokens, last = self._buckets.get(key, (float(self.burst), now))
            tokens = min(self.burst, tokens + (now - last) * self.per_second)
        return 0 if tokens >= 1 else math.ceil((1 - tokens) / self.per_second)
