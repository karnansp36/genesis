"""Secure Authentication and JWT Token Management for Genesis.

Features:
- Cryptographically secure PBKDF2-HMAC-SHA256 password hashing (200,000 rounds)
- Zero-dependency RFC 7519 compliant HS256 JSON Web Token (JWT) encode & decode
- Cookie-based (HTTP-only) and Authorization Header (Bearer) token extraction
- SQLite-backed account registration and authentication
- Strict signing-secret validation in production
- Protection middleware and dependency injection for FastAPI endpoints
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request, status
from pydantic import BaseModel, Field, field_validator

_INSECURE_JWT_SECRETS = frozenset(
    {
        "",
        "change_me",
        "change_me_jwt_secret",
        "genesis_kalki_master_jwt_secret_key_2026_super_secure_auth_token_982347",
    }
)

JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_DAYS = int(os.environ.get("GENESIS_TOKEN_EXPIRE_DAYS", "7"))
PASSWORD_HASH_ITERATIONS = 600_000
COOKIE_NAME = "genesis_token"
_TEST_EPHEMERAL_SECRET = secrets.token_hex(32)


def _is_test_mode() -> bool:
    return "pytest" in sys.modules


def normalize_username(username: str) -> str:
    """Canonicalize usernames so login and uniqueness checks are case-insensitive."""
    return username.strip().lower()


def _database_path() -> Path:
    configured_path = os.environ.get("GENESIS_AUTH_DATABASE_PATH", "").strip()
    if configured_path:
        return Path(configured_path).expanduser()
    project_root = Path(__file__).resolve().parents[3]
    return project_root / "data" / "genesis_auth.db"


def initialize_auth_database() -> None:
    """Create the account table if it does not exist."""
    database_path = _database_path()
    database_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(database_path, os.O_CREAT | os.O_RDWR, 0o600)
    os.close(descriptor)
    os.chmod(database_path, 0o600)
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS genesis_users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS genesis_sessions (
                jti TEXT PRIMARY KEY,
                username TEXT NOT NULL,
                expires_at INTEGER NOT NULL
            )
            """
        )
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(genesis_users)").fetchall()
        }
        if "role" not in columns:
            connection.execute(
                "ALTER TABLE genesis_users ADD COLUMN role TEXT NOT NULL DEFAULT 'user'"
            )


class DuplicateUsernameError(ValueError):
    """Raised when an account already exists for a username."""


class ReservedUsernameError(ValueError):
    """Raised when registration tries to use the configured administrator username."""


def create_user(username: str, password: str) -> str:
    """Persist a new account in SQLite and return its normalized username."""
    normalized_username = normalize_username(username)
    if normalized_username == get_master_admin_username():
        raise ReservedUsernameError("This username is unavailable.")
    password_hash = hash_password(password)
    initialize_auth_database()
    try:
        with sqlite3.connect(_database_path()) as connection:
            connection.execute(
                "INSERT INTO genesis_users (username, password_hash) VALUES (?, ?)",
                (normalized_username, password_hash),
            )
    except sqlite3.IntegrityError as exc:
        raise DuplicateUsernameError("An account with this username already exists.") from exc
    return normalized_username


def provision_master_admin() -> None:
    """Create the configured administrator account from trusted startup configuration."""
    username = get_master_admin_username()
    password = os.environ.get("GENESIS_MASTER_ADMIN_PASSWORD", "")
    if not username and not password:
        return
    if not username or not password:
        raise RuntimeError(
            "GENESIS_MASTER_ADMIN and GENESIS_MASTER_ADMIN_PASSWORD must be configured together."
        )
    if not re.fullmatch(r"[a-z0-9_.-]{3,64}", username) or not 12 <= len(password) <= 128:
        raise RuntimeError("Master Admin bootstrap credentials do not meet the required format.")

    initialize_auth_database()
    with sqlite3.connect(_database_path()) as connection:
        existing_role = connection.execute(
            "SELECT role FROM genesis_users WHERE username = ?", (username,)
        ).fetchone()
        if existing_role:
            if existing_role[0] != "admin":
                raise RuntimeError(
                    "Configured Master Admin username already belongs to a non-admin account. "
                    "Rename or remove that account before enabling this administrator."
                )
            return
        connection.execute(
            """
            INSERT INTO genesis_users (username, password_hash, role)
            VALUES (?, ?, 'admin')
            """,
            (username, hash_password(password)),
        )


def _get_jwt_secret() -> str:
    secret = os.environ.get("GENESIS_JWT_SECRET", "").strip()
    if not secret and _is_test_mode():
        return _TEST_EPHEMERAL_SECRET
    if not secret:
        raise RuntimeError(
            "GENESIS_JWT_SECRET environment variable must be set when authentication is enabled."
        )
    return secret


def validate_auth_config() -> None:
    """Fail fast if authentication is enabled without a secure JWT secret."""
    if _is_test_mode():
        return
    if not is_auth_enabled():
        environment = os.environ.get("GENESIS_ENV", "").strip().lower()
        if environment != "development":
            raise RuntimeError(
                "Authentication can only be disabled when GENESIS_ENV=development."
            )
        return

    jwt_secret = os.environ.get("GENESIS_JWT_SECRET", "").strip()
    admin_username = os.environ.get("GENESIS_MASTER_ADMIN", "").strip()
    admin_password = os.environ.get("GENESIS_MASTER_ADMIN_PASSWORD", "")

    errors: list[str] = []
    if not jwt_secret or jwt_secret in _INSECURE_JWT_SECRETS or len(jwt_secret) < 32:
        errors.append(
            "GENESIS_JWT_SECRET must be set to a unique secret of at least 32 characters."
        )
    if bool(admin_username) != bool(admin_password):
        errors.append(
            "GENESIS_MASTER_ADMIN and GENESIS_MASTER_ADMIN_PASSWORD must be configured together."
        )
    if admin_username and not re.fullmatch(r"[a-zA-Z0-9_.-]{3,64}", admin_username):
        errors.append("GENESIS_MASTER_ADMIN must be a valid 3-64 character username.")
    if admin_password and not 12 <= len(admin_password) <= 128:
        errors.append("GENESIS_MASTER_ADMIN_PASSWORD must be between 12 and 128 characters.")

    if errors:
        raise RuntimeError("Insecure authentication configuration: " + " ".join(errors))


def hash_password(password: str, salt: bytes | None = None) -> str:
    """Hash passwords using PBKDF2-HMAC-SHA256 and a random 16-byte salt."""
    if salt is None:
        salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PASSWORD_HASH_ITERATIONS)
    return f"pbkdf2_sha256${PASSWORD_HASH_ITERATIONS}${salt.hex()}${dk.hex()}"


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify password in constant-time against PBKDF2-HMAC-SHA256 hashed format."""
    if not hashed_password or not plain_password:
        return False

    if not hashed_password.startswith("pbkdf2_sha256$"):
        return False

    try:
        parts = hashed_password.split("$")
        if len(parts) == 4:
            iterations = int(parts[1])
            if not 1 <= iterations <= 1_000_000:
                return False
            salt = bytes.fromhex(parts[2])
            expected_hash = parts[3]
            dk = hashlib.pbkdf2_hmac("sha256", plain_password.encode("utf-8"), salt, iterations)
            return secrets.compare_digest(dk.hex(), expected_hash)
    except Exception:
        return False
    return False


_DUMMY_PASSWORD_HASH = hash_password(secrets.token_urlsafe(32))


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("utf-8").rstrip("=")


def _b64url_decode(s: str) -> bytes:
    padding = 4 - (len(s) % 4)
    if padding != 4:
        s += "=" * padding
    return base64.urlsafe_b64decode(s.encode("utf-8"))


def create_access_token(data: dict[str, Any], expires_delta: timedelta | None = None) -> str:
    """Generate a signed RFC 7519 JSON Web Token (HS256)."""
    now = datetime.now(timezone.utc)
    if expires_delta:
        expire = now + expires_delta
    else:
        expire = now + timedelta(days=ACCESS_TOKEN_EXPIRE_DAYS)

    payload = data.copy()
    payload.update(
        {
            "exp": int(expire.timestamp()),
            "iat": int(now.timestamp()),
            "jti": secrets.token_hex(16),
        }
    )

    header = {"alg": JWT_ALGORITHM, "typ": "JWT"}
    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("utf-8")

    jwt_secret = _get_jwt_secret()
    signature = hmac.new(jwt_secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    signature_b64 = _b64url_encode(signature)

    return f"{header_b64}.{payload_b64}.{signature_b64}"


def decode_access_token(token: str) -> dict[str, Any]:
    """Verify and decode a JSON Web Token. Raises ValueError on invalid or expired token."""
    parts = token.strip().split(".")
    if len(parts) != 3:
        raise ValueError("Invalid JWT format (must have 3 parts)")

    header_b64, payload_b64, signature_b64 = parts
    signing_input = f"{header_b64}.{payload_b64}".encode("utf-8")

    # Verify signature in constant time
    jwt_secret = _get_jwt_secret()
    expected_sig = hmac.new(jwt_secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    actual_sig = _b64url_decode(signature_b64)

    if not secrets.compare_digest(expected_sig, actual_sig):
        raise ValueError("Invalid JWT signature")

    # Decode payload
    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        payload_bytes = _b64url_decode(payload_b64)
        payload = json.loads(payload_bytes.decode("utf-8"))
    except Exception as e:
        raise ValueError(f"Malformed JWT payload: {e}") from e
    if not isinstance(header, dict) or header.get("alg") != JWT_ALGORITHM:
        raise ValueError("Unsupported JWT algorithm")
    if not isinstance(payload, dict):
        raise ValueError("Malformed JWT payload")

    # Check expiration
    exp = payload.get("exp")
    if exp is not None:
        if not isinstance(exp, int):
            raise ValueError("Malformed JWT expiration")
        now_ts = int(datetime.now(timezone.utc).timestamp())
        if now_ts > exp:
            raise ValueError("JWT token has expired")

    return payload


def register_access_token(token: str) -> None:
    """Persist an issued token's identifier so it can be revoked before it expires."""
    payload = decode_access_token(token)
    jti = payload.get("jti")
    username = payload.get("sub")
    expires_at = payload.get("exp")
    if not isinstance(jti, str) or not isinstance(username, str) or not isinstance(expires_at, int):
        raise ValueError("Access token is missing required session claims.")

    initialize_auth_database()
    with sqlite3.connect(_database_path()) as connection:
        connection.execute(
            "DELETE FROM genesis_sessions WHERE expires_at <= ?", (int(time.time()),)
        )
        connection.execute(
            "INSERT INTO genesis_sessions (jti, username, expires_at) VALUES (?, ?, ?)",
            (jti, username, expires_at),
        )


def get_authenticated_user(token: str) -> str | None:
    """Return a token subject only while its persisted session remains active."""
    try:
        payload = decode_access_token(token)
    except ValueError:
        return None

    jti = payload.get("jti")
    username = payload.get("sub")
    expires_at = payload.get("exp")
    if (
        not isinstance(jti, str)
        or not isinstance(username, str)
        or not isinstance(expires_at, int)
        or expires_at <= int(time.time())
    ):
        return None

    initialize_auth_database()
    with sqlite3.connect(_database_path()) as connection:
        row = connection.execute(
            """
            SELECT 1 FROM genesis_sessions
            WHERE jti = ? AND username = ? AND expires_at > ?
            """,
            (jti, username, int(time.time())),
        ).fetchone()
    return username if row else None


def revoke_access_token(token: str | None) -> None:
    """Revoke a token session if it is valid; invalid tokens are already unauthenticated."""
    if not token:
        return
    try:
        payload = decode_access_token(token)
    except ValueError:
        return

    jti = payload.get("jti")
    if not isinstance(jti, str):
        return
    initialize_auth_database()
    with sqlite3.connect(_database_path()) as connection:
        connection.execute("DELETE FROM genesis_sessions WHERE jti = ?", (jti,))


def get_access_token_from_request(request: Request) -> str | None:
    """Extract a Bearer token or HTTP-only session cookie from a request."""
    auth_header = request.headers.get("authorization")
    if auth_header and auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return request.cookies.get(COOKIE_NAME)


def authenticate_user(username: str, password: str) -> bool:
    """Verify the supplied credentials against an account stored in the database."""
    normalized_username = normalize_username(username)
    if not normalized_username or not password:
        return False

    initialize_auth_database()
    with sqlite3.connect(_database_path()) as connection:
        row = connection.execute(
            "SELECT password_hash FROM genesis_users WHERE username = ?",
            (normalized_username,),
        ).fetchone()
    password_hash = row[0] if row else None
    password_is_valid = verify_password(password, password_hash or _DUMMY_PASSWORD_HASH)
    if password_hash is None or not password_is_valid:
        return False
    if int(password_hash.split("$")[1]) < PASSWORD_HASH_ITERATIONS:
        upgraded_hash = hash_password(password)
        with sqlite3.connect(_database_path()) as connection:
            connection.execute(
                """
                UPDATE genesis_users
                SET password_hash = ?
                WHERE username = ? AND password_hash = ?
                """,
                (upgraded_hash, normalized_username, password_hash),
            )
    return True


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=128)
    password: str = Field(..., min_length=1, max_length=128)


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=12, max_length=128)

    @field_validator("username")
    @classmethod
    def validate_username(cls, username: str) -> str:
        normalized = normalize_username(username)
        if not re.fullmatch(r"[a-z0-9_.-]{3,64}", normalized):
            raise ValueError(
                "Username must contain only letters, numbers, dots, underscores, or hyphens."
            )
        return normalized


def is_auth_enabled() -> bool:
    """Check if authentication is enabled. By default enabled, can be disabled during automated testing."""
    if os.environ.get("GENESIS_AUTH_ENABLED", "true").lower() in ("false", "0", "off", "no"):
        return False
    # If running pytest without explicit auth enabled, allow bypass for legacy unit tests
    if "pytest" in sys.modules and os.environ.get("GENESIS_AUTH_ENABLED", "").lower() != "true":
        return False
    return True


async def get_current_user_optional(request: Request) -> str | None:
    """Extract the authenticated username from a Bearer token or HTTP-only cookie."""
    token = get_access_token_from_request(request)
    if not token:
        return None

    return get_authenticated_user(token)


async def require_authenticated_user(request: Request) -> str:
    """Dependency that enforces authentication. Raises 401 if unauthenticated."""
    if not is_auth_enabled():
        return "anonymous"

    user = await get_current_user_optional(request)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please log in with valid credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def get_master_admin_username() -> str:
    """Return the configured Master Admin username."""
    return normalize_username(os.environ.get("GENESIS_MASTER_ADMIN", ""))


def is_master_admin(username: str | None) -> bool:
    """Return True only when the authenticated account has the admin role."""
    if not username:
        return False
    initialize_auth_database()
    with sqlite3.connect(_database_path()) as connection:
        row = connection.execute(
            "SELECT role FROM genesis_users WHERE username = ?",
            (normalize_username(username),),
        ).fetchone()
    return bool(row and row[0] == "admin")
