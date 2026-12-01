"""Unit tests for Genesis Secure Authentication and JWT Token Management."""

from __future__ import annotations

import os
from datetime import timedelta
import pytest
from fastapi.testclient import TestClient

from genesis.api.auth import (
    authenticate_user,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
    COOKIE_NAME,
)
from genesis.api.server import app


def test_password_hashing():
    pwd = "MasterKalkiPro321"
    hashed = hash_password(pwd)
    assert hashed.startswith("pbkdf2_sha256$200000$")
    assert verify_password(pwd, hashed) is True
    assert verify_password("WrongPassword", hashed) is False


def test_authenticate_user_default():
    assert authenticate_user("karnan", "MasterKalkiPro321") is True
    assert authenticate_user("karnan", "wrong_password") is False
    assert authenticate_user("admin", "MasterKalkiPro321") is False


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


def test_api_auth_login_success():
    client = TestClient(app)
    res = client.post("/api/auth/login", json={"username": "karnan", "password": "MasterKalkiPro321"})
    assert res.status_code == 200
    data = res.json()
    assert "access_token" in data
    assert data["username"] == "karnan"
    assert data["token_type"] == "bearer"
    # Check cookie
    assert COOKIE_NAME in res.cookies


def test_api_auth_login_failure():
    client = TestClient(app)
    res = client.post("/api/auth/login", json={"username": "karnan", "password": "InvalidPassword"})
    assert res.status_code == 401
    assert "Access Denied" in res.json()["detail"]


def test_api_auth_login_wrong_username():
    client = TestClient(app)
    res = client.post("/api/auth/login", json={"username": "unknown_user", "password": "MasterKalkiPro321"})
    assert res.status_code == 401


def test_api_auth_logout():
    client = TestClient(app)
    res = client.post("/api/auth/logout")
    assert res.status_code == 200
    assert res.json()["status"] == "logged_out"


def test_login_page_renders():
    client = TestClient(app)
    res = client.get("/login")
    assert res.status_code == 200
    assert "PROJECT GENESIS" in res.text
    assert "karnan" in res.text


def test_protected_routes_when_auth_enabled(monkeypatch):
    monkeypatch.setenv("GENESIS_AUTH_ENABLED", "true")
    client = TestClient(app)

    # 1. Unauthenticated request to /api/brain/graph should be 401
    res = client.get("/api/brain/graph")
    assert res.status_code == 401

    # 2. Login to get token
    login_res = client.post("/api/auth/login", json={"username": "karnan", "password": "MasterKalkiPro321"})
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
