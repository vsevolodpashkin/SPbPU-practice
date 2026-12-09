"""Tests of the authentication and authorization demo service.

The module prepares the environment *before* the application is imported, so
the service starts exactly like a deployed process: a temporary database, a
fixed signing key, a short lockout threshold and one allowed CORS origin.
Nothing is written into the repository.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import jwt
import pytest
from fastapi.testclient import TestClient

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

TEMP_DIR = Path(tempfile.mkdtemp(prefix="auth-demo-tests-"))
os.environ["AUTH_ENV"] = "development"
os.environ["AUTH_SIGNING_KEY"] = "test-signing-key-for-the-demo-service"
os.environ["AUTH_DB_PATH"] = str(TEMP_DIR / "auth.db")
os.environ["AUTH_LOCKOUT_THRESHOLD"] = "3"
os.environ["AUTH_LOCKOUT_COOLDOWN_SECONDS"] = "300"
os.environ["AUTH_CORS_ORIGINS"] = "https://app.example.com"
os.environ["AUTH_SEED_DEMO_USERS"] = "true"

import storage  # noqa: E402  (import after the environment is prepared)
from config import settings  # noqa: E402
from main import app  # noqa: E402

DEMO_PASSWORD = "DemoPass!2026"


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Test client with the application lifespan executed (schema and seed)."""
    with TestClient(app) as test_client:
        yield test_client


def login(
    client: TestClient, username: str = "admin", password: str = DEMO_PASSWORD
) -> dict[str, Any]:
    """Log in and return the token pair."""
    response = client.post(
        "/auth/login", json={"username": username, "password": password}
    )
    assert response.status_code == 200, response.text
    return response.json()


def bearer(tokens: dict[str, Any]) -> dict[str, str]:
    """Authorization header for a token pair."""
    return {"Authorization": f"Bearer {tokens['access_token']}"}


def b64url(payload: dict[str, Any]) -> str:
    """Base64url encoding without padding, as used inside a JWT."""
    raw = json.dumps(payload).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


# ---------------------------------------------------------------------------
# Health and login
# ---------------------------------------------------------------------------

def test_health_is_public(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_login_returns_token_pair(client: TestClient) -> None:
    tokens = login(client, "analyst")
    assert tokens["token_type"] == "bearer"
    assert isinstance(tokens["expires_in"], int)
    assert tokens["access_token"]
    assert tokens["refresh_token"]


def test_login_with_wrong_password_is_401(client: TestClient) -> None:
    response = client.post(
        "/auth/login", json={"username": "admin", "password": "wrong-password"}
    )
    assert response.status_code == 401
    assert response.json() == {"detail": "invalid_credentials"}


def test_login_with_unknown_user_gives_the_same_answer(client: TestClient) -> None:
    """The answer must not tell the attacker which usernames exist."""
    unknown = client.post(
        "/auth/login", json={"username": "no-such-user", "password": "whatever"}
    )
    wrong = client.post(
        "/auth/login", json={"username": "admin", "password": "wrong-password"}
    )
    assert unknown.status_code == wrong.status_code == 401
    assert unknown.json() == wrong.json() == {"detail": "invalid_credentials"}


def test_login_with_injection_in_username_is_not_sql(client: TestClient) -> None:
    response = client.post(
        "/auth/login",
        json={"username": "admin' OR '1'='1", "password": "whatever"},
    )
    assert response.status_code == 401
    assert response.json() == {"detail": "invalid_credentials"}
    # The service is still alive and the real admin still can log in.
    assert login(client, "admin")["access_token"]


# ---------------------------------------------------------------------------
# Access token
# ---------------------------------------------------------------------------

def test_me_without_token_is_401(client: TestClient) -> None:
    response = client.get("/auth/me")
    assert response.status_code == 401
    assert response.json() == {"detail": "not_authenticated"}


def test_me_returns_roles_and_permissions(client: TestClient) -> None:
    tokens = login(client, "admin")
    response = client.get("/auth/me", headers=bearer(tokens))
    assert response.status_code == 200
    body = response.json()
    assert body["username"] == "admin"
    assert body["roles"] == ["admin"]
    assert "users:read" in body["permissions"]
    assert "reports:write" in body["permissions"]


def test_me_rejects_a_tampered_token(client: TestClient) -> None:
    tokens = login(client, "admin")
    token = tokens["access_token"]
    tampered = token[:-1] + ("a" if token[-1] != "a" else "b")
    response = client.get("/auth/me", headers={"Authorization": f"Bearer {tampered}"})
    assert response.status_code == 401


def test_me_rejects_an_expired_token(client: TestClient) -> None:
    now = int(time.time())
    expired = jwt.encode(
        {
            "sub": "1",
            "username": "admin",
            "iss": settings.jwt_issuer,
            "aud": settings.jwt_audience,
            "iat": now - 120,
            "nbf": now - 120,
            "exp": now - 60,
            "jti": "expired-token",
            "token_type": "access",
        },
        settings.signing_key,
        algorithm="HS256",
    )
    response = client.get("/auth/me", headers={"Authorization": f"Bearer {expired}"})
    assert response.status_code == 401


def test_me_rejects_a_token_without_signature(client: TestClient) -> None:
    """The "alg": "none" attack must not pass."""
    now = int(time.time())
    unsigned = (
        b64url({"alg": "none", "typ": "JWT"})
        + "."
        + b64url(
            {
                "sub": "1",
                "iss": settings.jwt_issuer,
                "aud": settings.jwt_audience,
                "iat": now,
                "nbf": now,
                "exp": now + 60,
                "jti": "unsigned-token",
                "token_type": "access",
            }
        )
        + "."
    )
    response = client.get(
        "/auth/me", headers={"Authorization": f"Bearer {unsigned}"}
    )
    assert response.status_code == 401


# ---------------------------------------------------------------------------
# Authorization
# ---------------------------------------------------------------------------

def test_users_requires_permission(client: TestClient) -> None:
    tokens = login(client, "student")
    response = client.get("/users", headers=bearer(tokens))
    assert response.status_code == 403
    assert response.json() == {"detail": "forbidden"}


def test_users_as_admin(client: TestClient) -> None:
    tokens = login(client, "admin")
    response = client.get("/users", headers=bearer(tokens))
    assert response.status_code == 200
    usernames = [user["username"] for user in response.json()["users"]]
    assert "admin" in usernames
    assert "student" in usernames


def test_users_response_never_exposes_the_password_hash(client: TestClient) -> None:
    tokens = login(client, "admin")
    response = client.get("/users", headers=bearer(tokens))
    assert "password_hash" not in response.text
    assert DEMO_PASSWORD not in response.text


def test_user_detail_own_record_is_allowed(client: TestClient) -> None:
    tokens = login(client, "student")
    me = client.get("/auth/me", headers=bearer(tokens)).json()
    response = client.get(f"/users/{me['user_id']}", headers=bearer(tokens))
    assert response.status_code == 200
    assert response.json()["username"] == "student"


def test_user_detail_of_another_user_is_forbidden(client: TestClient) -> None:
    student = login(client, "student")
    admin_tokens = login(client, "admin")
    admin_id = client.get("/auth/me", headers=bearer(admin_tokens)).json()["user_id"]
    response = client.get(f"/users/{admin_id}", headers=bearer(student))
    assert response.status_code == 403
    assert response.json() == {"detail": "forbidden"}


def test_user_detail_is_allowed_for_a_reader(client: TestClient) -> None:
    tokens = login(client, "auditor")
    admin_tokens = login(client, "admin")
    admin_id = client.get("/auth/me", headers=bearer(admin_tokens)).json()["user_id"]
    response = client.get(f"/users/{admin_id}", headers=bearer(tokens))
    assert response.status_code == 200


def test_reports_require_permission(client: TestClient) -> None:
    analyst = login(client, "analyst")
    assert client.get("/reports/finance", headers=bearer(analyst)).status_code == 200
    student = login(client, "student")
    assert client.get("/reports/finance", headers=bearer(student)).status_code == 403


def test_audit_events_require_permission(client: TestClient) -> None:
    admin = login(client, "admin")
    response = client.get("/audit/events", headers=bearer(admin))
    assert response.status_code == 200
    events = [event["event"] for event in response.json()["events"]]
    assert "login_success" in events
    student = login(client, "student")
    assert client.get("/audit/events", headers=bearer(student)).status_code == 403


def test_created_user_can_log_in(client: TestClient) -> None:
    admin = login(client, "admin")
    response = client.post(
        "/users",
        headers=bearer(admin),
        json={
            "username": "new-analyst",
            "password": "AnotherPass!2026",
            "roles": ["analyst"],
        },
    )
    assert response.status_code == 201
    assert response.json()["roles"] == ["analyst"]
    tokens = login(client, "new-analyst", "AnotherPass!2026")
    assert client.get("/reports/finance", headers=bearer(tokens)).status_code == 200


def test_user_creation_rejects_an_unknown_role(client: TestClient) -> None:
    admin = login(client, "admin")
    response = client.post(
        "/users",
        headers=bearer(admin),
        json={
            "username": "ghost-role",
            "password": "AnotherPass!2026",
            "roles": ["superuser"],
        },
    )
    assert response.status_code == 400


# ---------------------------------------------------------------------------
# Refresh tokens
# ---------------------------------------------------------------------------

def test_refresh_rotates_the_token(client: TestClient) -> None:
    tokens = login(client, "analyst")
    response = client.post(
        "/auth/refresh", json={"refresh_token": tokens["refresh_token"]}
    )
    assert response.status_code == 200
    rotated = response.json()
    assert rotated["refresh_token"] != tokens["refresh_token"]
    assert rotated["access_token"] != tokens["access_token"]
    # The new access token works immediately.
    assert client.get("/auth/me", headers=bearer(rotated)).status_code == 200


def test_reuse_of_a_rotated_token_revokes_the_family(client: TestClient) -> None:
    tokens = login(client, "analyst")
    rotated = client.post(
        "/auth/refresh", json={"refresh_token": tokens["refresh_token"]}
    ).json()

    replay = client.post(
        "/auth/refresh", json={"refresh_token": tokens["refresh_token"]}
    )
    assert replay.status_code == 401
    assert replay.json() == {"detail": "invalid_refresh_token"}

    # The family is revoked, so the fresh token does not work either.
    blocked = client.post(
        "/auth/refresh", json={"refresh_token": rotated["refresh_token"]}
    )
    assert blocked.status_code == 401

    admin = login(client, "admin")
    events = client.get("/audit/events", headers=bearer(admin)).json()["events"]
    assert any(event["event"] == "refresh_token_reuse" for event in events)


def test_logout_revokes_the_refresh_token(client: TestClient) -> None:
    tokens = login(client, "auditor")
    response = client.post(
        "/auth/logout", json={"refresh_token": tokens["refresh_token"]}
    )
    assert response.status_code == 204
    blocked = client.post(
        "/auth/refresh", json={"refresh_token": tokens["refresh_token"]}
    )
    assert blocked.status_code == 401


def test_refresh_with_an_unknown_token_is_401(client: TestClient) -> None:
    response = client.post(
        "/auth/refresh", json={"refresh_token": "not-a-real-token"}
    )
    assert response.status_code == 401
    assert response.json() == {"detail": "invalid_refresh_token"}


# ---------------------------------------------------------------------------
# Brute-force protection and storage
# ---------------------------------------------------------------------------

def test_failed_logins_lock_the_account(client: TestClient) -> None:
    admin = login(client, "admin")
    created = client.post(
        "/users",
        headers=bearer(admin),
        json={
            "username": "lockout-victim",
            "password": "VictimPass!2026",
            "roles": ["user"],
        },
    )
    assert created.status_code == 201

    for _ in range(settings.lockout_threshold):
        response = client.post(
            "/auth/login",
            json={"username": "lockout-victim", "password": "wrong-password"},
        )
        assert response.status_code == 401

    blocked = client.post(
        "/auth/login",
        json={"username": "lockout-victim", "password": "VictimPass!2026"},
    )
    assert blocked.status_code == 429
    assert blocked.json() == {"detail": "account_temporarily_locked"}

    events = client.get("/audit/events", headers=bearer(admin)).json()["events"]
    assert any(event["event"] == "account_locked" for event in events)


def test_password_is_stored_as_a_hash(client: TestClient) -> None:
    admin = storage.get_user_by_username("admin")
    analyst = storage.get_user_by_username("analyst")
    assert admin is not None and analyst is not None
    assert admin.password_hash.startswith("$argon2")
    assert DEMO_PASSWORD not in admin.password_hash
    # The same password produces different hashes because of the per-user salt.
    assert admin.password_hash != analyst.password_hash


def test_audit_trail_never_contains_credentials(client: TestClient) -> None:
    admin = login(client, "admin")
    response = client.get("/audit/events", headers=bearer(admin))
    assert DEMO_PASSWORD not in response.text
    assert "access_token" not in response.text


# ---------------------------------------------------------------------------
# Transport level
# ---------------------------------------------------------------------------

def test_security_headers_are_present(client: TestClient) -> None:
    response = client.get("/health")
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Referrer-Policy"] == "no-referrer"


def test_auth_answers_are_not_cached(client: TestClient) -> None:
    response = client.post(
        "/auth/login", json={"username": "admin", "password": DEMO_PASSWORD}
    )
    assert response.headers["Cache-Control"] == "no-store"


def test_cors_allows_only_the_configured_origin(client: TestClient) -> None:
    allowed = client.get("/health", headers={"Origin": "https://app.example.com"})
    assert allowed.headers.get("access-control-allow-origin") == "https://app.example.com"
    denied = client.get("/health", headers={"Origin": "https://evil.example.com"})
    assert "access-control-allow-origin" not in denied.headers
