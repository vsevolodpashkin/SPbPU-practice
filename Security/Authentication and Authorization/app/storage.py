"""SQLite storage: users, roles, permissions, refresh tokens and audit events.

Every statement is parameterized: values never reach the SQL text, so a
username like ``admin' OR '1'='1'`` is just a string and not a query.

The role model of the demo lives here as data. In a real system the same
information is provided by the corporate directory (Active Directory over
LDAP); the shape of the code below is what a service expects from such a
provider: "give me the roles of this user and the permissions they imply".
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from config import settings
from security import hash_password

# ---------------------------------------------------------------------------
# Seed data: the role model of the demo
# ---------------------------------------------------------------------------

ROLE_PERMISSIONS: dict[str, tuple[str, ...]] = {
    "admin": (
        "users:read",
        "users:write",
        "audit:read",
        "reports:read",
        "reports:write",
    ),
    "analyst": ("reports:read", "reports:write"),
    "auditor": ("users:read", "audit:read"),
    # The plain user has no permissions at all: it may only read its own data.
    "user": (),
}

DEMO_USERS: tuple[tuple[str, str, str], ...] = (
    ("admin", "DemoPass!2026", "admin"),
    ("analyst", "DemoPass!2026", "analyst"),
    ("auditor", "DemoPass!2026", "auditor"),
    ("student", "DemoPass!2026", "user"),
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT    UNIQUE NOT NULL,
    password_hash TEXT    NOT NULL,
    is_active     INTEGER NOT NULL DEFAULT 1,
    created_at    TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS roles (
    role_name TEXT PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS permissions (
    role_name   TEXT NOT NULL,
    permission  TEXT NOT NULL,
    PRIMARY KEY (role_name, permission)
);

CREATE TABLE IF NOT EXISTS user_roles (
    user_id   INTEGER NOT NULL,
    role_name TEXT    NOT NULL,
    PRIMARY KEY (user_id, role_name)
);

CREATE TABLE IF NOT EXISTS refresh_tokens (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id         INTEGER NOT NULL,
    token_hash      TEXT    NOT NULL UNIQUE,
    family_id       TEXT    NOT NULL,
    issued_at       TEXT    NOT NULL,
    expires_at      TEXT    NOT NULL,
    revoked         INTEGER NOT NULL DEFAULT 0,
    replaced_by_hash TEXT,
    reused          INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS auth_events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    event      TEXT NOT NULL,
    username   TEXT,
    user_id    INTEGER,
    client_ip  TEXT,
    user_agent TEXT,
    detail     TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_auth_events_event ON auth_events (event);
CREATE INDEX IF NOT EXISTS idx_refresh_tokens_family ON refresh_tokens (family_id);
"""


class UsernameTakenError(Exception):
    """Raised when a username is already used."""


class UnknownRoleError(Exception):
    """Raised when a requested role does not exist in the role model."""


@dataclass(frozen=True)
class User:
    """A user record as stored in the database."""

    id: int
    username: str
    password_hash: str
    is_active: bool
    created_at: str


@dataclass(frozen=True)
class RefreshTokenRecord:
    """A refresh token as stored in the database (hash, never the token)."""

    id: int
    user_id: int
    token_hash: str
    family_id: str
    issued_at: str
    expires_at: str
    revoked: bool
    reused: bool


def _now() -> str:
    """UTC timestamp in ISO 8601, the format used in every stored column."""
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def connection() -> Iterator[sqlite3.Connection]:
    """Open a short-lived connection with the schema conventions applied."""
    conn = sqlite3.connect(settings.db_path, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _to_user(row: sqlite3.Row) -> User:
    return User(
        id=int(row["id"]),
        username=str(row["username"]),
        password_hash=str(row["password_hash"]),
        is_active=bool(row["is_active"]),
        created_at=str(row["created_at"]),
    )


def init_db() -> None:
    """Create the schema and seed the role model (and the demo accounts)."""
    with connection() as conn:
        conn.executescript(SCHEMA)
        for role_name, permissions in ROLE_PERMISSIONS.items():
            conn.execute(
                "INSERT OR IGNORE INTO roles (role_name) VALUES (?)", (role_name,)
            )
            # The permissions of a role are defined by the code, so the table is
            # rewritten from the definition on every start.
            conn.execute("DELETE FROM permissions WHERE role_name = ?", (role_name,))
            for permission in permissions:
                conn.execute(
                    "INSERT OR IGNORE INTO permissions (role_name, permission) VALUES (?, ?)",
                    (role_name, permission),
                )
        if not settings.seed_demo_users:
            return
        for username, password, role_name in DEMO_USERS:
            existing = conn.execute(
                "SELECT id FROM users WHERE username = ?", (username,)
            ).fetchone()
            if existing is not None:
                continue
            conn.execute(
                "INSERT INTO users (username, password_hash, is_active, created_at) "
                "VALUES (?, ?, 1, ?)",
                (username, hash_password(password), _now()),
            )
            user_id = int(
                conn.execute(
                    "SELECT id FROM users WHERE username = ?", (username,)
                ).fetchone()["id"]
            )
            conn.execute(
                "INSERT OR IGNORE INTO user_roles (user_id, role_name) VALUES (?, ?)",
                (user_id, role_name),
            )


# ---------------------------------------------------------------------------
# Users and roles
# ---------------------------------------------------------------------------

def get_user_by_username(username: str) -> User | None:
    """Find a user by name. The value is bound as a parameter, never concatenated."""
    with connection() as conn:
        row = conn.execute(
            "SELECT id, username, password_hash, is_active, created_at "
            "FROM users WHERE username = ?",
            (username,),
        ).fetchone()
    return _to_user(row) if row is not None else None


def get_user_by_id(user_id: int) -> User | None:
    """Find a user by identifier."""
    with connection() as conn:
        row = conn.execute(
            "SELECT id, username, password_hash, is_active, created_at "
            "FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return _to_user(row) if row is not None else None


def list_users() -> list[User]:
    """All users, oldest first."""
    with connection() as conn:
        rows = conn.execute(
            "SELECT id, username, password_hash, is_active, created_at "
            "FROM users ORDER BY id"
        ).fetchall()
    return [_to_user(row) for row in rows]


def get_roles(user_id: int) -> list[str]:
    """Roles of a user, read at request time so that a revocation is immediate."""
    with connection() as conn:
        rows = conn.execute(
            "SELECT role_name FROM user_roles WHERE user_id = ? ORDER BY role_name",
            (user_id,),
        ).fetchall()
    return [str(row["role_name"]) for row in rows]


def get_permissions(user_id: int) -> list[str]:
    """Permissions implied by the roles of a user."""
    with connection() as conn:
        rows = conn.execute(
            "SELECT DISTINCT p.permission FROM permissions p "
            "JOIN user_roles ur ON ur.role_name = p.role_name "
            "WHERE ur.user_id = ? ORDER BY p.permission",
            (user_id,),
        ).fetchall()
    return [str(row["permission"]) for row in rows]


def update_password_hash(user_id: int, password_hash: str) -> None:
    """Replace the stored hash of a user (lazy migration of hash parameters)."""
    with connection() as conn:
        conn.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?", (password_hash, user_id)
        )


def role_exists(role_name: str) -> bool:
    """True when the role is part of the role model."""
    with connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM roles WHERE role_name = ?", (role_name,)
        ).fetchone()
    return row is not None


def create_user(username: str, password: str, roles: Sequence[str]) -> int:
    """Create a user with a hashed password and the given roles."""
    unknown = [role for role in roles if not role_exists(role)]
    if unknown:
        raise UnknownRoleError(", ".join(unknown))
    with connection() as conn:
        existing = conn.execute(
            "SELECT id FROM users WHERE username = ?", (username,)
        ).fetchone()
        if existing is not None:
            raise UsernameTakenError(username)
        cursor = conn.execute(
            "INSERT INTO users (username, password_hash, is_active, created_at) "
            "VALUES (?, ?, 1, ?)",
            (username, hash_password(password), _now()),
        )
        user_id = int(cursor.lastrowid)
        for role_name in roles:
            conn.execute(
                "INSERT OR IGNORE INTO user_roles (user_id, role_name) VALUES (?, ?)",
                (user_id, role_name),
            )
    return user_id


# ---------------------------------------------------------------------------
# Refresh tokens
# ---------------------------------------------------------------------------

def get_refresh_token(token_hash: str) -> RefreshTokenRecord | None:
    """Find a refresh token by the hash of its value."""
    with connection() as conn:
        row = conn.execute(
            "SELECT id, user_id, token_hash, family_id, issued_at, expires_at, revoked, reused "
            "FROM refresh_tokens WHERE token_hash = ?",
            (token_hash,),
        ).fetchone()
    if row is None:
        return None
    return RefreshTokenRecord(
        id=int(row["id"]),
        user_id=int(row["user_id"]),
        token_hash=str(row["token_hash"]),
        family_id=str(row["family_id"]),
        issued_at=str(row["issued_at"]),
        expires_at=str(row["expires_at"]),
        revoked=bool(row["revoked"]),
        reused=bool(row["reused"]),
    )


def insert_refresh_token(user_id: int, token_hash: str, family_id: str, expires_at: str) -> None:
    """Store the hash of a newly issued refresh token."""
    with connection() as conn:
        conn.execute(
            "INSERT INTO refresh_tokens (user_id, token_hash, family_id, issued_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (user_id, token_hash, family_id, _now(), expires_at),
        )


def rotate_refresh_token(
    old_hash: str, new_hash: str, user_id: int, family_id: str, expires_at: str
) -> None:
    """Replace a refresh token by a new one from the same family.

    The old record is marked as used and revoked. If it shows up again later,
    the service treats it as a stolen token and revokes the whole family.
    """
    with connection() as conn:
        conn.execute(
            "UPDATE refresh_tokens SET revoked = 1, reused = 1, replaced_by_hash = ? "
            "WHERE token_hash = ?",
            (new_hash, old_hash),
        )
        conn.execute(
            "INSERT INTO refresh_tokens (user_id, token_hash, family_id, issued_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (user_id, new_hash, family_id, _now(), expires_at),
        )


def revoke_family(family_id: str) -> int:
    """Revoke every refresh token of a family. Returns the number of rows."""
    with connection() as conn:
        cursor = conn.execute(
            "UPDATE refresh_tokens SET revoked = 1 WHERE family_id = ? AND revoked = 0",
            (family_id,),
        )
        return int(cursor.rowcount)


# ---------------------------------------------------------------------------
# Audit trail
# ---------------------------------------------------------------------------

def insert_auth_event(
    event: str,
    username: str | None = None,
    user_id: int | None = None,
    client_ip: str | None = None,
    user_agent: str | None = None,
    detail: str | None = None,
) -> None:
    """Write one authentication event into the audit table."""
    with connection() as conn:
        conn.execute(
            "INSERT INTO auth_events (event, username, user_id, client_ip, user_agent, detail, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (event, username, user_id, client_ip, user_agent, detail, _now()),
        )


def list_auth_events(limit: int = 100) -> list[dict[str, Any]]:
    """The most recent audit events, newest first."""
    with connection() as conn:
        rows = conn.execute(
            "SELECT id, event, username, user_id, client_ip, user_agent, detail, created_at "
            "FROM auth_events ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]
