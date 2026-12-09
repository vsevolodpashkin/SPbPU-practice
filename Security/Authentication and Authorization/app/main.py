"""Authentication and authorization demo service.

The service shows the two halves of access control on top of one another:

* **authentication** - who is the caller? The password is checked against an
  Argon2id hash, a short-lived JWT is issued, and the refresh token is stored
  only as a hash;
* **authorization** - what is the caller allowed to do? Every business
  endpoint declares the permissions it requires through a dependency, so the
  rule lives in one place and the default is "deny".

The modules around this file hold the primitives: ``config`` reads the
environment, ``security`` hashes passwords and signs tokens, ``storage`` keeps
the data in SQLite. The roles of the demo live in ``storage.ROLE_PERMISSIONS``;
in a real system the same data comes from Active Directory over LDAP.

Start it with::

    uvicorn main:app --host 127.0.0.1 --port 8000

The demo accounts are seeded on the first start: admin, analyst, auditor and
student, all with the password ``DemoPass!2026``.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from config import settings
from security import (
    TokenError,
    decode_access_token,
    generate_refresh_token,
    hash_password,
    hash_refresh_token,
    issue_access_token,
    lockout_store,
    needs_rehash,
    verify_dummy_password,
    verify_password,
)
import storage

VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Structured logging
# ---------------------------------------------------------------------------

_EXTRA_FIELDS = ("event", "username", "user_id", "client_ip", "user_agent", "detail", "jti")


class _StructuredFormatter(logging.Formatter):
    """Append the structured fields of a record to the plain message."""

    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        payload = {
            name: getattr(record, name, None)
            for name in _EXTRA_FIELDS
            if getattr(record, name, None) is not None
        }
        if not payload:
            return base
        return f"{base} " + " ".join(f"{key}={value}" for key, value in payload.items())


logger = logging.getLogger("app.auth")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        _StructuredFormatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)
logger.propagate = False


def audit_event(
    event: str,
    *,
    username: str | None = None,
    user_id: int | None = None,
    client_ip: str | None = None,
    user_agent: str | None = None,
    detail: str | None = None,
) -> None:
    """Record an authentication event in the database and in the log.

    Passwords and tokens are never part of the payload: only identifiers, the
    address of the caller and the outcome of the attempt. A log line that
    leaks a credential is a log line that has to be treated as a leak.
    """
    storage.insert_auth_event(
        event=event,
        username=username,
        user_id=user_id,
        client_ip=client_ip,
        user_agent=user_agent,
        detail=detail,
    )
    logger.info(
        event,
        extra={
            "event": event,
            "username": username,
            "user_id": user_id,
            "client_ip": client_ip,
            "user_agent": user_agent,
            "detail": detail,
        },
    )


def client_ip(request: Request) -> str:
    """Address of the caller.

    ``X-Forwarded-For`` is deliberately ignored: it is written by the client
    and can be forged. Behind a reverse proxy the header may be used, but only
    for proxies that are known to be ours.
    """
    return request.client.host if request.client else "unknown"


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Create the schema and seed the role model at startup."""
    storage.init_db()
    yield


app = FastAPI(
    title="SPbPU Authentication and Authorization demo",
    version=VERSION,
    lifespan=lifespan,
)

# CORS is an explicit allowlist. A wildcard together with credentials would
# let any site read the answers of the API on behalf of the user.
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.middleware("http")
async def security_headers(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Add the headers that make a browser treat the answer safely."""
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path.startswith("/auth/"):
        # Tokens must not be stored by intermediate caches.
        response.headers["Cache-Control"] = "no-store"
    if settings.is_production:
        # HSTS is only meaningful when the service is really reached over
        # TLS: a browser that receives the header over plain HTTP would
        # refuse the host afterwards, even over HTTPS.
        response.headers["Strict-Transport-Security"] = (
            "max-age=31536000; includeSubDomains"
        )
    return response


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class LoginRequest(BaseModel):
    """Credentials sent to the login endpoint."""

    username: str
    password: str


class RefreshRequest(BaseModel):
    """Refresh token sent when the access token has expired."""

    refresh_token: str


class LogoutRequest(BaseModel):
    """Refresh token sent when the client terminates the session."""

    refresh_token: str


class CreateUserRequest(BaseModel):
    """Payload of the user creation endpoint.

    Only the fields declared here are accepted. A field like ``role`` in the
    request body is ignored by the model, so a client cannot promote itself.
    """

    username: str
    password: str
    roles: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Authentication and authorization dependencies
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Principal:
    """The authenticated caller, resolved on every request."""

    user_id: int
    username: str
    roles: tuple[str, ...]
    permissions: frozenset[str]
    jti: str


bearer_scheme = HTTPBearer(auto_error=False)


def get_principal(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> Principal:
    """Authenticate the caller and read its current roles and permissions.

    The roles are read from the database on every request instead of being
    taken from the token: a revoked role has to stop working immediately, not
    when the access token expires.
    """
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="not_authenticated")
    try:
        claims = decode_access_token(credentials.credentials)
    except TokenError:
        raise HTTPException(status_code=401, detail="not_authenticated") from None
    try:
        user_id = int(str(claims["sub"]))
    except (TypeError, ValueError):
        raise HTTPException(status_code=401, detail="not_authenticated") from None
    user = storage.get_user_by_id(user_id)
    if user is None or not user.is_active:
        raise HTTPException(status_code=401, detail="not_authenticated")
    return Principal(
        user_id=user.id,
        username=user.username,
        roles=tuple(storage.get_roles(user.id)),
        permissions=frozenset(storage.get_permissions(user.id)),
        jti=str(claims["jti"]),
    )


def require_permissions(*required: str):
    """Build a dependency that demands the listed permissions.

    Deny by default: a business endpoint always declares what it needs, and a
    caller without those permissions receives 403 (authenticated, but not
    allowed). Missing or invalid credentials are a different case and produce
    401.
    """

    def dependency(
        request: Request,
        principal: Principal = Depends(get_principal),
    ) -> Principal:
        missing = [
            permission
            for permission in required
            if permission not in principal.permissions
        ]
        if missing:
            audit_event(
                "access_denied",
                username=principal.username,
                user_id=principal.user_id,
                client_ip=client_ip(request),
                user_agent=request.headers.get("user-agent", "unknown"),
                detail="missing:" + ",".join(missing),
            )
            raise HTTPException(status_code=403, detail="forbidden")
        return principal

    return dependency


# ---------------------------------------------------------------------------
# Token helpers
# ---------------------------------------------------------------------------

def _issue_token_pair(user: storage.User) -> dict[str, Any]:
    """Issue an access token and a refresh token for a user."""
    access_token = issue_access_token(user.id, user.username)
    refresh_token = generate_refresh_token()
    expires_at = (
        datetime.now(timezone.utc) + timedelta(seconds=settings.refresh_token_ttl)
    ).isoformat()
    storage.insert_refresh_token(
        user.id,
        hash_refresh_token(refresh_token),
        uuid.uuid4().hex,
        expires_at,
    )
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": settings.access_token_ttl,
        "refresh_token": refresh_token,
    }


def _register_failed_login(
    username: str, ip: str, user_agent: str, detail: str
) -> None:
    """Audit a failed login and lock the pair when the threshold is reached."""
    audit_event(
        "login_failed",
        username=username,
        client_ip=ip,
        user_agent=user_agent,
        detail=detail,
    )
    if lockout_store.register_failure(username, ip):
        audit_event(
            "account_locked",
            username=username,
            client_ip=ip,
            user_agent=user_agent,
            detail=f"threshold={settings.lockout_threshold}",
        )


def _public_user(user: storage.User) -> dict[str, Any]:
    """User representation for the API. The password hash never leaves the storage."""
    return {
        "id": user.id,
        "username": user.username,
        "roles": storage.get_roles(user.id),
        "is_active": user.is_active,
        "created_at": user.created_at,
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness probe. Public on purpose: it exposes nothing but the version."""
    return {"status": "ok", "version": VERSION}


@app.post("/auth/login")
def login(body: LoginRequest, request: Request) -> JSONResponse:
    """Exchange a login and a password for a token pair."""
    ip = client_ip(request)
    user_agent = request.headers.get("user-agent", "unknown")

    if lockout_store.is_locked(body.username, ip):
        return JSONResponse(
            status_code=429, content={"detail": "account_temporarily_locked"}
        )

    user = storage.get_user_by_username(body.username)
    if user is None:
        # The password is checked against a dummy hash so that the answer
        # takes the same time for an existing and for a missing account.
        verify_dummy_password(body.password)
        _register_failed_login(body.username, ip, user_agent, "unknown_user")
        return JSONResponse(
            status_code=401, content={"detail": "invalid_credentials"}
        )

    if not verify_password(body.password, user.password_hash):
        _register_failed_login(body.username, ip, user_agent, "bad_password")
        return JSONResponse(
            status_code=401, content={"detail": "invalid_credentials"}
        )

    if not user.is_active:
        # The answer is the same as for a wrong password: the client must not
        # learn that the account exists but is disabled.
        audit_event(
            "login_failed",
            username=user.username,
            user_id=user.id,
            client_ip=ip,
            user_agent=user_agent,
            detail="inactive_account",
        )
        return JSONResponse(
            status_code=401, content={"detail": "invalid_credentials"}
        )

    if needs_rehash(user.password_hash):
        # The parameters of the hash are outdated: the hash is recalculated
        # now, while the plaintext password is still known.
        storage.update_password_hash(user.id, hash_password(body.password))

    lockout_store.reset(body.username, ip)
    tokens = _issue_token_pair(user)
    audit_event(
        "login_success",
        username=user.username,
        user_id=user.id,
        client_ip=ip,
        user_agent=user_agent,
    )
    return JSONResponse(status_code=200, content=tokens)


@app.post("/auth/refresh")
def refresh(body: RefreshRequest, request: Request) -> JSONResponse:
    """Exchange a refresh token for a new token pair.

    The presented token is invalidated (rotation). If it shows up a second
    time, it is treated as a stolen token and the whole family is revoked.
    """
    ip = client_ip(request)
    user_agent = request.headers.get("user-agent", "unknown")

    record = storage.get_refresh_token(hash_refresh_token(body.refresh_token))
    if record is None:
        return JSONResponse(
            status_code=401, content={"detail": "invalid_refresh_token"}
        )

    if record.reused:
        # A legitimate client never presents an already exchanged token, so
        # this is a replay: the whole family of tokens is revoked.
        storage.revoke_family(record.family_id)
        user = storage.get_user_by_id(record.user_id)
        audit_event(
            "refresh_token_reuse",
            username=user.username if user else None,
            user_id=record.user_id,
            client_ip=ip,
            user_agent=user_agent,
            detail="family_revoked",
        )
        return JSONResponse(
            status_code=401, content={"detail": "invalid_refresh_token"}
        )

    if record.revoked:
        return JSONResponse(
            status_code=401, content={"detail": "invalid_refresh_token"}
        )

    if datetime.fromisoformat(record.expires_at) <= datetime.now(timezone.utc):
        return JSONResponse(
            status_code=401, content={"detail": "invalid_refresh_token"}
        )

    user = storage.get_user_by_id(record.user_id)
    if user is None or not user.is_active:
        return JSONResponse(
            status_code=401, content={"detail": "invalid_refresh_token"}
        )

    new_refresh_token = generate_refresh_token()
    expires_at = (
        datetime.now(timezone.utc) + timedelta(seconds=settings.refresh_token_ttl)
    ).isoformat()
    storage.rotate_refresh_token(
        record.token_hash,
        hash_refresh_token(new_refresh_token),
        user.id,
        record.family_id,
        expires_at,
    )
    audit_event(
        "token_refreshed",
        username=user.username,
        user_id=user.id,
        client_ip=ip,
        user_agent=user_agent,
    )
    return JSONResponse(
        status_code=200,
        content={
            "access_token": issue_access_token(user.id, user.username),
            "token_type": "bearer",
            "expires_in": settings.access_token_ttl,
            "refresh_token": new_refresh_token,
        },
    )


@app.post("/auth/logout")
def logout(body: LogoutRequest, request: Request) -> Response:
    """Revoke the refresh token family of the caller.

    The endpoint is idempotent and always answers 204: the client must not
    learn whether the token existed.
    """
    ip = client_ip(request)
    user_agent = request.headers.get("user-agent", "unknown")
    record = storage.get_refresh_token(hash_refresh_token(body.refresh_token))
    if record is not None:
        storage.revoke_family(record.family_id)
        user = storage.get_user_by_id(record.user_id)
        audit_event(
            "logout",
            username=user.username if user else None,
            user_id=record.user_id,
            client_ip=ip,
            user_agent=user_agent,
        )
    return Response(status_code=204)


@app.get("/auth/me")
def me(principal: Principal = Depends(get_principal)) -> dict[str, Any]:
    """Show who the caller is and what it is allowed to do."""
    return {
        "user_id": principal.user_id,
        "username": principal.username,
        "roles": list(principal.roles),
        "permissions": sorted(principal.permissions),
    }


@app.get("/users")
def list_users(
    principal: Principal = Depends(require_permissions("users:read")),
) -> dict[str, Any]:
    """List the users. Requires the permission ``users:read``."""
    return {"users": [_public_user(user) for user in storage.list_users()]}


@app.post("/users")
def create_user(
    body: CreateUserRequest,
    request: Request,
    principal: Principal = Depends(require_permissions("users:write")),
) -> JSONResponse:
    """Create a user. Requires the permission ``users:write``."""
    username = body.username.strip()
    if not username:
        return JSONResponse(status_code=400, content={"detail": "username_required"})
    if len(body.password) < 8:
        return JSONResponse(status_code=400, content={"detail": "password_too_short"})
    try:
        user_id = storage.create_user(username, body.password, body.roles)
    except storage.UsernameTakenError:
        return JSONResponse(status_code=409, content={"detail": "username_taken"})
    except storage.UnknownRoleError as exc:
        return JSONResponse(
            status_code=400, content={"detail": f"unknown_role:{exc}"}
        )
    audit_event(
        "user_created",
        username=username,
        user_id=user_id,
        client_ip=client_ip(request),
        user_agent=request.headers.get("user-agent", "unknown"),
        detail=",".join(body.roles),
    )
    return JSONResponse(
        status_code=201,
        content={"id": user_id, "username": username, "roles": list(body.roles)},
    )


@app.get("/users/{user_id}")
def get_user(
    user_id: int,
    request: Request,
    principal: Principal = Depends(get_principal),
) -> JSONResponse:
    """Show one user.

    The permission to call the endpoint is not the permission to read this
    particular record: a caller without ``users:read`` may only read itself.
    """
    target = storage.get_user_by_id(user_id)
    if target is None:
        return JSONResponse(status_code=404, content={"detail": "user_not_found"})
    if principal.user_id != user_id and "users:read" not in principal.permissions:
        audit_event(
            "access_denied",
            username=principal.username,
            user_id=principal.user_id,
            client_ip=client_ip(request),
            user_agent=request.headers.get("user-agent", "unknown"),
            detail=f"object:{user_id}",
        )
        return JSONResponse(status_code=403, content={"detail": "forbidden"})
    return JSONResponse(status_code=200, content=_public_user(target))


@app.get("/audit/events")
def audit_events(
    principal: Principal = Depends(require_permissions("audit:read")),
) -> dict[str, Any]:
    """Show the audit trail. Requires the permission ``audit:read``."""
    return {"events": storage.list_auth_events()}


@app.get("/reports/finance")
def finance_report(
    principal: Principal = Depends(require_permissions("reports:read")),
) -> dict[str, Any]:
    """Demo business data. Requires the permission ``reports:read``."""
    return {
        "report": "finance",
        "period": "2026-Q4",
        "currency": "USD",
        "rows": [
            {"month": "2026-10", "revenue": 120_000},
            {"month": "2026-11", "revenue": 143_500},
            {"month": "2026-12", "revenue": 98_200},
        ],
    }
