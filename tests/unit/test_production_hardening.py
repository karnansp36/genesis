"""Tests for production hardening: auth fail-fast, rate limiting, payload bounds, and async pipeline."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from genesis.api import auth
from genesis.api.server import app, chat_rate_limiter, login_rate_limiter
from genesis.cognitive.pipeline.orchestrator import CognitiveOrchestrator


def test_verify_password_rejects_plaintext():
    """Plaintext fallback must be disabled in verify_password."""
    assert auth.verify_password("MasterKalkiPro321", "MasterKalkiPro321") is False


def test_validate_auth_config_fails_fast_in_production(monkeypatch):
    """Production startup must fail fast if default or missing secrets are configured."""
    monkeypatch.setattr(auth, "_is_test_mode", lambda: False)
    monkeypatch.setenv("GENESIS_AUTH_ENABLED", "true")
    monkeypatch.setenv("GENESIS_AUTH_USERNAME", "operator")
    monkeypatch.setenv("GENESIS_AUTH_PASSWORD", "MasterKalkiPro321")
    monkeypatch.setenv("GENESIS_JWT_SECRET", "short")

    with pytest.raises(RuntimeError, match="Insecure authentication configuration"):
        auth.validate_auth_config()

    monkeypatch.setenv("GENESIS_AUTH_PASSWORD", "StrongUniquePass!2026")
    monkeypatch.setenv("GENESIS_JWT_SECRET", "a" * 32)
    auth.validate_auth_config()


def test_login_rate_limiter_enforces_429(monkeypatch):
    """Excessive login attempts from one IP must return 429 with Retry-After."""
    login_rate_limiter.reset()
    monkeypatch.setattr(login_rate_limiter, "max_requests", 2)
    client = TestClient(app)

    r1 = client.post("/api/auth/login", json={"username": "karnan", "password": "bad"})
    r2 = client.post("/api/auth/login", json={"username": "karnan", "password": "bad"})
    r3 = client.post("/api/auth/login", json={"username": "karnan", "password": "bad"})

    assert r1.status_code == 401
    assert r2.status_code == 401
    assert r3.status_code == 429
    assert "Retry-After" in r3.headers
    login_rate_limiter.reset()


def test_chat_payload_bounds_and_rate_limit(monkeypatch):
    """Chat endpoint must reject oversized messages and enforce rate limits."""
    chat_rate_limiter.reset()
    client = TestClient(app)

    too_long = "x" * 4001
    res_long = client.post("/api/chat", json={"message": too_long})
    assert res_long.status_code == 422

    monkeypatch.setattr(chat_rate_limiter, "max_requests", 1)
    r1 = client.post("/api/chat", json={"message": "Hello"})
    r2 = client.post("/api/chat", json={"message": "Hello again"})
    assert r1.status_code == 200
    assert r2.status_code == 429
    chat_rate_limiter.reset()


def test_async_cognitive_pipeline_uses_non_blocking_httpx(monkeypatch):
    """Verify CognitiveOrchestrator.process_turn runs async LLM realization via httpx.AsyncClient."""
    monkeypatch.setenv("COGNITIVE_LLM_MODE", "polish")
    orch = CognitiveOrchestrator(session_id="async_test_sess")
    orch.response_planner._ollama_checked = True

    mock_tags_resp = MagicMock(status_code=200)
    mock_tags_resp.json.return_value = {"models": [{"name": "qwen2.5:0.5b"}]}

    mock_gen_resp = MagicMock(status_code=200)
    mock_gen_resp.json.return_value = {"response": "Async cognitive response is working cleanly."}

    mock_client = AsyncMock()
    mock_client.__aenter__.return_value = mock_client
    mock_client.__aexit__.return_value = None
    mock_client.get.return_value = mock_tags_resp
    mock_client.post.return_value = mock_gen_resp

    with patch("httpx.AsyncClient", return_value=mock_client):
        result = asyncio.run(orch.process_turn("Explain async architecture briefly."))

    assert "Async cognitive response is working cleanly." in result["user_response"]
    assert mock_client.post.called
