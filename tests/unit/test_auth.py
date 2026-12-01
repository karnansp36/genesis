"""Unit tests for Genesis Secure Authentication and JWT Token Management."""

from __future__ import annotations

import asyncio
import hashlib
import os
import sqlite3
from datetime import timedelta
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from genesis.api.auth import (
    COOKIE_NAME,
    ReservedUsernameError,
    authenticate_user,
    create_access_token,
    create_user,
    decode_access_token,
    get_authenticated_user,
    get_current_user_optional,
    hash_password,
    initialize_auth_database,
    is_master_admin,
    provision_master_admin,
    register_access_token,
    verify_password,
)
from genesis.api.rate_limit import SlidingWindowRateLimiter
from genesis.api.server import app


@pytest.fixture
def auth_database(monkeypatch, tmp_path):
    database_path = tmp_path / "auth.db"
    monkeypatch.setenv("GENESIS_AUTH_DATABASE_PATH", str(database_path))
    monkeypatch.setenv("GENESIS_AUTH_COOKIE_SECURE", "true")
    initialize_auth_database()
    return database_path


def test_password_hashing():
    pwd = "AnExampleStrongPassword123!"
    hashed = hash_password(pwd)
    assert hashed.startswith("pbkdf2_sha256$600000$")
    assert verify_password(pwd, hashed) is True
    assert verify_password("WrongPassword", hashed) is False


def test_auth_database_is_private_on_posix(monkeypatch, tmp_path):
    database_path = tmp_path / "auth.db"
    monkeypatch.setenv("GENESIS_AUTH_DATABASE_PATH", str(database_path))

    initialize_auth_database()

    if os.name == "posix":
        assert database_path.stat().st_mode & 0o777 == 0o600


def test_authenticate_user_reads_database(auth_database):
    create_user("Operator", "AnExampleStrongPassword123!")
    assert authenticate_user("OPERATOR", "AnExampleStrongPassword123!") is True
    assert authenticate_user("operator", "wrong_password") is False
    assert authenticate_user("admin", "AnExampleStrongPassword123!") is False


def test_login_rehashes_legacy_passwords(auth_database):
    create_user("operator", "AnExampleStrongPassword123!")
    salt = b"legacy-salt-12345"
    old_hash = hashlib.pbkdf2_hmac("sha256", b"AnExampleStrongPassword123!", salt, 200_000).hex()
    with sqlite3.connect(auth_database) as connection:
        connection.execute(
            "UPDATE genesis_users SET password_hash = ? WHERE username = ?",
            (f"pbkdf2_sha256$200000${salt.hex()}${old_hash}", "operator"),
        )

    assert authenticate_user("operator", "AnExampleStrongPassword123!")
    with sqlite3.connect(auth_database) as connection:
        upgraded_hash = connection.execute(
            "SELECT password_hash FROM genesis_users WHERE username = 'operator'"
        ).fetchone()[0]
    assert upgraded_hash.startswith("pbkdf2_sha256$600000$")


def test_jwt_token_encode_decode():
    token = create_access_token({"sub": "karnan", "role": "admin"})
    assert isinstance(token, str)
    assert len(token.split(".")) == 3

    payload = decode_access_token(token)
    assert payload["sub"] == "karnan"
    assert payload["role"] == "admin"
    assert "exp" in payload
    assert "iat" in payload


def test_jwt_token_expiration():
    token = create_access_token({"sub": "karnan"}, expires_delta=timedelta(seconds=-10))
    with pytest.raises(ValueError, match="expired"):
        decode_access_token(token)


def test_jwt_tampered_token():
    token = create_access_token({"sub": "karnan"})
    parts = token.split(".")
    tampered = f"{parts[0]}.eyJuZXdfc3ViIjoiZXZpbCJ9.{parts[2]}"
    with pytest.raises(ValueError):
        decode_access_token(tampered)


def test_api_health_endpoint():
    client = TestClient(app)
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert data["service"] == "genesis"


def test_api_auth_login_success(auth_database):
    create_user("operator", "AnExampleStrongPassword123!")
    client = TestClient(app)
    res = client.post(
        "/api/auth/login",
        json={"username": "operator", "password": "AnExampleStrongPassword123!"},
    )
    assert res.status_code == 200
    data = res.json()
    assert "access_token" in data
    assert data["username"] == "operator"
    assert data["token_type"] == "bearer"
    # Check cookie
    assert COOKIE_NAME in res.cookies
    assert "secure" in res.headers["set-cookie"].lower()


def test_auth_cookie_can_be_insecure_for_local_http_only(auth_database, monkeypatch):
    monkeypatch.setenv("GENESIS_AUTH_COOKIE_SECURE", "false")
    create_user("operator", "AnExampleStrongPassword123!")

    response = TestClient(app).post(
        "/api/auth/login",
        json={"username": "operator", "password": "AnExampleStrongPassword123!"},
    )

    assert response.status_code == 200
    assert "secure" not in response.headers["set-cookie"].lower()


def test_api_auth_login_failure(auth_database):
    create_user("operator", "AnExampleStrongPassword123!")
    client = TestClient(app)
    res = client.post(
        "/api/auth/login",
        json={"username": "operator", "password": "InvalidPassword"},
    )
    assert res.status_code == 401
    assert "Access Denied" in res.json()["detail"]


def test_api_auth_login_wrong_username(auth_database):
    create_user("operator", "AnExampleStrongPassword123!")
    client = TestClient(app)
    res = client.post(
        "/api/auth/login",
        json={"username": "unknown_user", "password": "AnExampleStrongPassword123!"},
    )
    assert res.status_code == 401


def test_api_auth_register_creates_and_logs_in_account(auth_database):
    client = TestClient(app)
    res = client.post(
        "/api/auth/register",
        json={"username": "NewOperator", "password": "AnExampleStrongPassword123!"},
    )
    assert res.status_code == 201
    assert res.json()["username"] == "newoperator"
    assert COOKIE_NAME in res.cookies
    assert authenticate_user("NEWOPERATOR", "AnExampleStrongPassword123!")


def test_api_auth_register_rejects_duplicate_username(auth_database):
    create_user("operator", "AnExampleStrongPassword123!")
    client = TestClient(app)
    res = client.post(
        "/api/auth/register",
        json={"username": "OPERATOR", "password": "AnotherStrongPassword456!"},
    )
    assert res.status_code == 409


def test_admin_bootstrap_assigns_admin_role_and_reserves_username(auth_database, monkeypatch):
    monkeypatch.setenv("GENESIS_MASTER_ADMIN", "RootAdmin")
    monkeypatch.setenv("GENESIS_MASTER_ADMIN_PASSWORD", "SecureAdminPassword123!")

    provision_master_admin()

    assert authenticate_user("rootadmin", "SecureAdminPassword123!")
    assert is_master_admin("ROOTADMIN")
    with pytest.raises(ReservedUsernameError):
        create_user("rootadmin", "AnotherStrongPassword456!")


def test_admin_bootstrap_fails_closed_on_existing_user(auth_database, monkeypatch):
    create_user("rootadmin", "AnExampleStrongPassword123!")
    monkeypatch.setenv("GENESIS_MASTER_ADMIN", "RootAdmin")
    monkeypatch.setenv("GENESIS_MASTER_ADMIN_PASSWORD", "SecureAdminPassword123!")

    with pytest.raises(RuntimeError, match="non-admin account"):
        provision_master_admin()
    assert not is_master_admin("rootadmin")


def test_legacy_account_migration_does_not_grant_admin_role(monkeypatch, tmp_path):
    database_path = tmp_path / "legacy-auth.db"
    monkeypatch.setenv("GENESIS_AUTH_DATABASE_PATH", str(database_path))
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE genesis_users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.execute(
            "INSERT INTO genesis_users (username, password_hash) VALUES (?, ?)",
            ("rootadmin", hash_password("AnExampleStrongPassword123!")),
        )

    monkeypatch.setenv("GENESIS_MASTER_ADMIN", "RootAdmin")
    monkeypatch.setenv("GENESIS_MASTER_ADMIN_PASSWORD", "SecureAdminPassword123!")

    initialize_auth_database()
    assert not is_master_admin("rootadmin")
    with pytest.raises(RuntimeError, match="non-admin account"):
        provision_master_admin()


def test_public_registration_cannot_claim_configured_admin_name(auth_database, monkeypatch):
    monkeypatch.setenv("GENESIS_MASTER_ADMIN", "RootAdmin")
    monkeypatch.setenv("GENESIS_MASTER_ADMIN_PASSWORD", "SecureAdminPassword123!")
    client = TestClient(app)

    response = client.post(
        "/api/auth/register",
        json={"username": "rootadmin", "password": "AnotherStrongPassword456!"},
    )

    assert response.status_code == 409


def test_auth_disabled_websocket_does_not_impersonate_admin(auth_database, monkeypatch):
    from genesis.api.routes.chat_ws import _authenticate_websocket

    monkeypatch.setenv("GENESIS_AUTH_ENABLED", "false")
    monkeypatch.setenv("GENESIS_MASTER_ADMIN", "anonymous")
    monkeypatch.setenv("GENESIS_MASTER_ADMIN_PASSWORD", "SecureAdminPassword123!")
    provision_master_admin()

    user = _authenticate_websocket(MagicMock())

    assert user is None
    assert not is_master_admin(user)


def test_query_string_tokens_are_not_accepted(monkeypatch):
    from genesis.api.routes.chat_ws import _authenticate_websocket

    monkeypatch.setenv("GENESIS_AUTH_ENABLED", "true")
    token = create_access_token({"sub": "operator"})
    request = Request(
        {
            "type": "http",
            "headers": [(b"x-forwarded-for", b"203.0.113.99")],
            "client": ("127.0.0.1", 8000),
            "server": ("testserver", 80),
            "scheme": "http",
            "method": "GET",
            "path": "/api/auth/me",
            "query_string": f"token={token}".encode(),
            "http_version": "1.1",
        }
    )
    websocket = MagicMock()
    websocket.headers = {}
    websocket.cookies = {}
    websocket.query_params = {"token": token}

    assert asyncio.run(get_current_user_optional(request)) is None
    assert _authenticate_websocket(websocket) is None
    assert SlidingWindowRateLimiter.extract_client_ip(request) == "127.0.0.1"


def test_websocket_accepts_active_bearer_session(auth_database, monkeypatch):
    from genesis.api.routes.chat_ws import _authenticate_websocket

    monkeypatch.setenv("GENESIS_AUTH_ENABLED", "true")
    create_user("operator", "AnExampleStrongPassword123!")
    token = create_access_token({"sub": "operator"})
    register_access_token(token)
    websocket = MagicMock()
    websocket.headers = {"authorization": f"Bearer {token}"}
    websocket.cookies = {}

    assert _authenticate_websocket(websocket) == "operator"


def test_websocket_rate_limit_ignores_spoofed_forwarded_ip():
    from genesis.api.routes.chat_ws import _check_ws_rate_limit

    websocket = MagicMock()
    websocket.client.host = "198.51.100.10"
    websocket.headers = {"x-forwarded-for": "203.0.113.99"}
    with patch("genesis.api.routes.chat_ws._ws_rate_limiter.check") as check:
        assert _check_ws_rate_limit(websocket) is None

    fake_request = check.call_args.args[0]
    assert fake_request.client.host == "198.51.100.10"


def test_api_auth_register_rejects_short_password(auth_database):
    client = TestClient(app)
    res = client.post("/api/auth/register", json={"username": "operator", "password": "short"})
    assert res.status_code == 422


def test_api_auth_logout():
    client = TestClient(app)
    res = client.post("/api/auth/logout")
    assert res.status_code == 200
    assert res.json()["status"] == "logged_out"


def test_logout_revokes_bearer_session(auth_database):
    create_user("operator", "AnExampleStrongPassword123!")
    client = TestClient(app)
    login_response = client.post(
        "/api/auth/login",
        json={"username": "operator", "password": "AnExampleStrongPassword123!"},
    )
    bearer_token = login_response.json()["access_token"]
    cookie_token = client.post(
        "/api/auth/login",
        json={"username": "operator", "password": "AnExampleStrongPassword123!"},
    ).json()["access_token"]
    client.cookies.set(COOKIE_NAME, cookie_token)
    assert get_authenticated_user(bearer_token) == "operator"
    assert get_authenticated_user(cookie_token) == "operator"

    logout_response = client.post(
        "/api/auth/logout",
        headers={"Authorization": f"Bearer {bearer_token}"},
    )

    assert logout_response.status_code == 200
    assert get_authenticated_user(bearer_token) is None
    assert get_authenticated_user(cookie_token) is None


def test_login_page_renders():
    client = TestClient(app)
    res = client.get("/login")
    assert res.status_code == 200
    assert "PROJECT GENESIS" in res.text
    assert "Create an account" in res.text


def test_protected_routes_when_auth_enabled(monkeypatch, auth_database):
    monkeypatch.setenv("GENESIS_AUTH_ENABLED", "true")
    create_user("operator", "AnExampleStrongPassword123!")
    client = TestClient(app)

    # 1. Unauthenticated request to /api/brain/graph should be 401
    res = client.get("/api/brain/graph")
    assert res.status_code == 401

    # 2. Login to get token
    login_res = client.post(
        "/api/auth/login",
        json={"username": "operator", "password": "AnExampleStrongPassword123!"},
    )
    assert login_res.status_code == 200
    token = login_res.json()["access_token"]

    # 3. Authenticated via header should succeed
    headers = {"Authorization": f"Bearer {token}"}
    res_authed = client.get("/api/brain/graph", headers=headers)
    assert res_authed.status_code == 200

    # 4. Authenticated via cookie should also succeed
    client.cookies.set(COOKIE_NAME, token)
    res_cookie = client.get("/api/brain/graph")
    assert res_cookie.status_code == 200

    # 5. Access / with cookie should succeed
    res_dash = client.get("/")
    assert res_dash.status_code == 200
    assert "PROJECT GENESIS" in res_dash.text
