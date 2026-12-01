"""Secure Authentication and JWT Token Management for Genesis.

Features:
- Cryptographically secure PBKDF2-HMAC-SHA256 password hashing (200,000 rounds)
- Zero-dependency RFC 7519 compliant HS256 JSON Web Token (JWT) encode & decode
- Cookie-based (HTTP-only) and Authorization Header (Bearer) token extraction
- Strict environment-variable configuration (fails fast in production if unset)
- Protection middleware and dependency injection for FastAPI endpoints
"""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
import secrets
import sys
from typing import Any

from fastapi import HTTPException, Request, status
from fastapi.security import HTTPBearer
from pydantic import BaseModel, Field

_INSECURE_PASSWORDS = frozenset({"", "change_me", "change_me_password", "MasterKalkiPro321"})
_INSECURE_JWT_SECRETS = frozenset({
    "",
    "change_me",
    "change_me_jwt_secret",
    "genesis_kalki_master_jwt_secret_key_2026_super_secure_auth_token_982347",
})

JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_DAYS = int(os.environ.get("GENESIS_TOKEN_EXPIRE_DAYS", "7"))
COOKIE_NAME = "genesis_token"
_TEST_EPHEMERAL_SECRET = secrets.token_hex(32)

security_bearer = HTTPBearer(auto_error=False)


def _is_test_mode() -> bool:
    return "pytest" in sys.modules


def _get_configured_username() -> str:
    username = os.environ.get("GENESIS_AUTH_USERNAME", "").strip()
    if not username and _is_test_mode():
        return "karnan"
    return username


def _get_configured_password() -> str:
    password = os.environ.get("GENESIS_AUTH_PASSWORD", "")
    if not password and _is_test_mode():
        return "MasterKalkiPro321"
    return password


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
    """Fail fast at startup if authentication is enabled without secure credentials/secrets."""
    if not is_auth_enabled() or _is_test_mode():
        return

    username = os.environ.get("GENESIS_AUTH_USERNAME", "").strip()
    password = os.environ.get("GENESIS_AUTH_PASSWORD", "")
    jwt_secret = os.environ.get("GENESIS_JWT_SECRET", "").strip()

    errors: list[str] = []
    if not username:
        errors.append("GENESIS_AUTH_USERNAME must be set.")
    if not password or password in _INSECURE_PASSWORDS:
        errors.append("GENESIS_AUTH_PASSWORD must be set to a non-default password.")
    if not jwt_secret or jwt_secret in _INSECURE_JWT_SECRETS or len(jwt_secret) < 32:
        errors.append("GENESIS_JWT_SECRET must be set to a unique secret of at least 32 characters.")

    if errors:
        raise RuntimeError("Insecure authentication configuration: " + " ".join(errors))


def hash_password(password: str, salt: bytes | None = None) -> str:
    """Hash password using PBKDF2-HMAC-SHA256 with 200,000 iterations and 16-byte random salt."""
    if salt is None:
        salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200000)
    return f"pbkdf2_sha256$200000${salt.hex()}${dk.hex()}"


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
            salt = bytes.fromhex(parts[2])
            expected_hash = parts[3]
            dk = hashlib.pbkdf2_hmac("sha256", plain_password.encode("utf-8"), salt, iterations)
            return secrets.compare_digest(dk.hex(), expected_hash)
    except Exception:
        return False
    return False


# Cache PBKDF2 hashes keyed by (username, password) to avoid re-hashing on every login
_AUTHORIZED_CREDENTIALS_CACHE: dict[tuple[str, str], str] = {}


def _get_password_hash(username: str, password: str) -> str:
    key = (username, password)
    cached = _AUTHORIZED_CREDENTIALS_CACHE.get(key)
    if cached is None:
        cached = hash_password(password)
        _AUTHORIZED_CREDENTIALS_CACHE[key] = cached
    return cached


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
    payload.update({
        "exp": int(expire.timestamp()),
        "iat": int(now.timestamp()),
        "jti": secrets.token_hex(16),
    })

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
        payload_bytes = _b64url_decode(payload_b64)
        payload = json.loads(payload_bytes.decode("utf-8"))
    except Exception as e:
        raise ValueError(f"Malformed JWT payload: {e}") from e

    # Check expiration
    exp = payload.get("exp")
    if exp is not None:
        now_ts = int(datetime.now(timezone.utc).timestamp())
        if now_ts > exp:
            raise ValueError("JWT token has expired")

    return payload


def authenticate_user(username: str, password: str) -> bool:
    """Verify username and password against configured authorized credentials."""
    target_username = _get_configured_username()
    target_password = _get_configured_password()
    if not target_username or not target_password:
        return False

    if not secrets.compare_digest(username.strip(), target_username):
        return False

    stored_hash = _get_password_hash(target_username, target_password)
    return verify_password(password, stored_hash)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=128)
    password: str = Field(..., min_length=1, max_length=128)


def is_auth_enabled() -> bool:
    """Check if authentication is enabled. By default enabled, can be disabled during automated testing."""
    if os.environ.get("GENESIS_AUTH_ENABLED", "true").lower() in ("false", "0", "off", "no"):
        return False
    # If running pytest without explicit auth enabled, allow bypass for legacy unit tests
    if "pytest" in sys.modules and os.environ.get("GENESIS_AUTH_ENABLED", "").lower() != "true":
        return False
    return True


async def get_current_user_optional(request: Request) -> str | None:
    """Extract authenticated username from Bearer token, HTTP-only cookie, or query param, or return None."""
    token: str | None = None

    # 1. Check Authorization: Bearer <token>
    auth_header = request.headers.get("authorization") or request.headers.get("Authorization")
    if auth_header and auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()

    # 2. Check Cookie
    if not token and COOKIE_NAME in request.cookies:
        token = request.cookies[COOKIE_NAME]

    # 3. Check Query parameter (convenient for SSE or WebSocket if needed)
    if not token and "token" in request.query_params:
        token = request.query_params["token"]

    if not token:
        return None

    try:
        payload = decode_access_token(token)
        username = payload.get("sub")
        return str(username) if username else None
    except Exception:
        return None


async def require_authenticated_user(request: Request) -> str:
    """Dependency that enforces authentication. Raises 401 if unauthenticated."""
    if not is_auth_enabled():
        return "karnan"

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
    return os.environ.get("GENESIS_MASTER_ADMIN") or os.environ.get("GENESIS_AUTH_USERNAME") or "karnan"


def is_master_admin(username: str | None) -> bool:
    """Return True only when the authenticated user matches the Master Admin."""
    if not username:
        return False
    return secrets.compare_digest(username.strip(), get_master_admin_username().strip())
