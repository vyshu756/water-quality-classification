"""Local SQLite-backed authentication for the Streamlit application."""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import sqlite3
import time
from pathlib import Path

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

ROOT = Path(__file__).resolve().parents[1]
PASSWORD_HASHER = PasswordHasher()
DUMMY_PASSWORD_HASH = PASSWORD_HASHER.hash(secrets.token_urlsafe(32))
SESSION_SECONDS = 8 * 60 * 60
EMAIL_PATTERN = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


class AuthError(ValueError):
    """Expected authentication failure suitable for a safe API message."""


def database_path() -> Path:
    configured = os.environ.get("WQ_AUTH_DB")
    return Path(configured).expanduser() if configured else ROOT / "artifacts" / "auth.sqlite3"


def _connect() -> sqlite3.Connection:
    path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email_or_phone TEXT NOT NULL UNIQUE COLLATE NOCASE,
            password_hash TEXT NOT NULL,
            created_at INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS auth_sessions (
            token_hash TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            expires_at INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS auth_sessions_expiry ON auth_sessions(expires_at);
        """
    )
    return conn


def normalize_identifier(value: str) -> str:
    identifier = value.strip()
    if EMAIL_PATTERN.fullmatch(identifier):
        return identifier.casefold()
    digits = re.sub(r"[\s().-]", "", identifier)
    if digits.startswith("+"):
        phone_digits = digits[1:]
    else:
        phone_digits = digits
    if phone_digits.isdigit() and 7 <= len(phone_digits) <= 15:
        return "+" + phone_digits
    raise AuthError("Enter a valid email address or phone number.")


def _safe_user(row: sqlite3.Row) -> dict:
    return {"id": row["id"], "display_name": row["email_or_phone"]}


def signup(email_or_phone: str, password: str, confirm_password: str) -> dict:
    if not email_or_phone.strip() or not password or not confirm_password:
        raise AuthError("Please complete all required fields.")
    if password != confirm_password:
        raise AuthError("Passwords do not match.")
    if len(password) < 12:
        raise AuthError("Use a password with at least 12 characters.")
    if len(password) > 1024:
        raise AuthError("Password is too long.")
    identifier = normalize_identifier(email_or_phone)
    password_hash = PASSWORD_HASHER.hash(password)
    conn = _connect()
    try:
        try:
            cur = conn.execute(
                "INSERT INTO users(email_or_phone, password_hash, created_at) VALUES (?, ?, ?)",
                (identifier, password_hash, int(time.time())),
            )
        except sqlite3.IntegrityError as exc:
            raise AuthError("An account with this email/phone already exists.") from exc
        row = conn.execute("SELECT id, email_or_phone FROM users WHERE id = ?", (cur.lastrowid,)).fetchone()
        conn.commit()
        return _safe_user(row)
    finally:
        conn.close()


def signin(email_or_phone: str, password: str) -> dict:
    if not email_or_phone.strip() or not password:
        raise AuthError("Please complete all required fields.")
    try:
        identifier = normalize_identifier(email_or_phone)
    except AuthError:
        identifier = "invalid-identifier"
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT id, email_or_phone, password_hash FROM users WHERE email_or_phone = ? COLLATE NOCASE",
            (identifier,),
        ).fetchone()
        valid = False
        try:
            valid = PASSWORD_HASHER.verify(row["password_hash"] if row else DUMMY_PASSWORD_HASH, password)
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            valid = False
        valid = bool(row) and valid
        if not valid:
            raise AuthError("Invalid email/phone number or password.")
        now = int(time.time())
        conn.execute("DELETE FROM auth_sessions WHERE expires_at <= ?", (now,))
        token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        expires_at = now + SESSION_SECONDS
        conn.execute(
            "INSERT INTO auth_sessions(token_hash, user_id, expires_at) VALUES (?, ?, ?)",
            (token_hash, row["id"], expires_at),
        )
        conn.commit()
        return {"access_token": token, "token_type": "bearer", "expires_in": SESSION_SECONDS, "user": _safe_user(row)}
    finally:
        conn.close()


def user_for_token(token: str) -> dict | None:
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    now = int(time.time())
    conn = _connect()
    try:
        conn.execute("DELETE FROM auth_sessions WHERE expires_at <= ?", (now,))
        row = conn.execute(
            "SELECT users.id, users.email_or_phone FROM auth_sessions "
            "JOIN users ON users.id = auth_sessions.user_id "
            "WHERE auth_sessions.token_hash = ? AND auth_sessions.expires_at > ?",
            (token_hash, now),
        ).fetchone()
        conn.commit()
        return _safe_user(row) if row else None
    finally:
        conn.close()


def revoke_token(token: str) -> None:
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    conn = _connect()
    try:
        conn.execute("DELETE FROM auth_sessions WHERE token_hash = ?", (token_hash,))
        conn.commit()
    finally:
        conn.close()
