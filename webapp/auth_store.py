"""Local authentication data, independent of the existing analytics database."""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from werkzeug.security import check_password_hash, generate_password_hash

DEFAULT_AUTH_DB_PATH = Path(__file__).resolve().parent / "auth.db"
SESSION_SECONDS = 12 * 60 * 60
LOGIN_SESSION_SECONDS = 15 * 60
LOGIN_WINDOW_SECONDS = 5 * 60

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    is_admin INTEGER NOT NULL DEFAULT 0,
    enabled INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER REFERENCES users(id),
    csrf_token TEXT NOT NULL,
    expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS login_failures (
    username TEXT NOT NULL,
    address TEXT NOT NULL,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_login_failures_ts ON login_failures(ts);
"""


class LoginThrottled(ValueError):
    """Too many recent failed logins; wait before trying again."""


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _username(value: str) -> str:
    value = value.strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{2,63}", value):
        raise ValueError(
            "Username must be 3–64 letters, numbers, dots, underscores or hyphens."
        )
    return value


def _password(value: str) -> str:
    if not isinstance(value, str) or not 12 <= len(value) <= 1024:
        raise ValueError("Password must be between 12 and 1024 characters.")
    return value


class AuthStore:
    """Accounts, revocable opaque sessions, and persistent login throttling."""

    def __init__(self, path: Path = DEFAULT_AUTH_DB_PATH) -> None:
        self.path = Path(path)
        # Create with restrictive permissions before SQLite writes credentials.
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)
        self._dummy_hash = generate_password_hash(secrets.token_urlsafe(32))

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def list_users(self) -> list[dict]:
        with self._connect() as conn:
            return [
                dict(row)
                for row in conn.execute(
                    "SELECT id, username, is_admin, enabled FROM users ORDER BY username"
                )
            ]

    def create_user(self, username: str, password: str, is_admin: bool = False) -> dict:
        """Create an account; return only non-sensitive account fields."""
        return self._create_user(username, password, is_admin, first=False)

    def create_first_admin(self, username: str, password: str) -> dict:
        """Bootstrap exactly once, before any account exists."""
        return self._create_user(username, password, True, first=True)

    def _create_user(self, username, password, is_admin, first):
        username = _username(username)
        hashed = generate_password_hash(_password(password))
        try:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                if first and conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]:
                    raise ValueError(
                        "Accounts already exist; use the admin account-management page."
                    )
                cursor = conn.execute(
                    "INSERT INTO users (username, password_hash, is_admin) VALUES (?, ?, ?)",
                    (username, hashed, int(is_admin)),
                )
                return {
                    "id": cursor.lastrowid,
                    "username": username,
                    "is_admin": int(is_admin),
                    "enabled": 1,
                }
        except sqlite3.IntegrityError:
            raise ValueError("Username already exists.") from None

    def authenticate(
        self, username: str, password: str, address: str, now: float | None = None
    ) -> dict | None:
        """Verify credentials, limiting failures by username and client address."""
        now = time.time() if now is None else now
        username = username.strip().lower()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "DELETE FROM login_failures WHERE ts <= ?",
                (now - LOGIN_WINDOW_SECONDS,),
            )
            counts = conn.execute(
                "SELECT SUM(username = ?), SUM(address = ?) FROM login_failures",
                (username, address),
            ).fetchone()
            if (counts[0] or 0) >= 5 or (counts[1] or 0) >= 10:
                raise LoginThrottled(
                    "Too many failed attempts. Please try again in five minutes."
                )
            user = conn.execute(
                "SELECT * FROM users WHERE username = ?", (username,)
            ).fetchone()
            candidate = (
                password if isinstance(password, str) and len(password) <= 1024 else ""
            )
            matches = check_password_hash(
                user["password_hash"] if user else self._dummy_hash, candidate
            )
            if matches and user is not None and user["enabled"]:
                conn.execute(
                    "DELETE FROM login_failures WHERE username = ?", (username,)
                )
                return {
                    key: user[key] for key in ("id", "username", "is_admin", "enabled")
                }
            conn.execute(
                "INSERT INTO login_failures VALUES (?, ?, ?)", (username, address, now)
            )
            return None

    def create_session(
        self, user_id: int | None = None, now: float | None = None
    ) -> tuple[str, dict]:
        """Issue a fresh token and CSRF secret; authenticated lifetime is 12 hours."""
        now = time.time() if now is None else now
        token = secrets.token_urlsafe(32)
        csrf = secrets.token_urlsafe(32)
        expires_at = now + (
            SESSION_SECONDS if user_id is not None else LOGIN_SESSION_SECONDS
        )
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
            if user_id is not None:
                user = conn.execute(
                    "SELECT enabled FROM users WHERE id = ?", (user_id,)
                ).fetchone()
                if user is None or not user["enabled"]:
                    raise ValueError("Active user not found.")
            conn.execute(
                "INSERT INTO sessions VALUES (?, ?, ?, ?)",
                (_token_hash(token), user_id, csrf, expires_at),
            )
        return token, {"user_id": user_id, "csrf_token": csrf, "expires_at": expires_at}

    def get_session(self, token: str, now: float | None = None) -> dict | None:
        now = time.time() if now is None else now
        with self._connect() as conn:
            row = conn.execute(
                """SELECT s.*, u.username, u.is_admin, u.enabled FROM sessions s
                LEFT JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ? AND s.expires_at > ?""",
                (_token_hash(token), now),
            ).fetchone()
        if row is None or (row["user_id"] is not None and not row["enabled"]):
            return None
        return dict(row)

    def delete_session(self, token: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),)
            )

    def set_enabled(self, user_id: int, enabled: bool) -> None:
        """Disable/enable an account; disabling revokes all its sessions."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            user = conn.execute(
                "SELECT * FROM users WHERE id = ?", (user_id,)
            ).fetchone()
            if user is None:
                raise ValueError("User not found.")
            if not enabled and user["is_admin"] and user["enabled"]:
                admins = conn.execute(
                    "SELECT COUNT(*) FROM users WHERE is_admin = 1 AND enabled = 1"
                ).fetchone()[0]
                if admins <= 1:
                    raise ValueError("Cannot disable the last active admin.")
            conn.execute(
                "UPDATE users SET enabled = ? WHERE id = ?", (int(enabled), user_id)
            )
            if not enabled:
                conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))

    def reset_password(self, user_id: int, password: str) -> None:
        """Set a new password and revoke every existing login for this account."""
        hashed = generate_password_hash(_password(password))
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE users SET password_hash = ? WHERE id = ?", (hashed, user_id)
            )
            if not cursor.rowcount:
                raise ValueError("User not found.")
            conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
