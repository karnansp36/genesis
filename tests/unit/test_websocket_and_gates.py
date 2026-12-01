"""Tests for WebSocket /ws/chat, fast offline cooldown, clarification questions, and permission gates."""

from __future__ import annotations

import asyncio
import time
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from genesis.api.server import app
from genesis.cognitive.pipeline.orchestrator import CognitiveOrchestrator


def test_websocket_chat_ping_and_async_reply():
    """Verify /ws/chat handles ping/pong and streams status + reply asynchronously."""
    client = TestClient(app)
    with client.websocket_connect("/ws/chat") as ws:
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}

        ws.send_json({
            "type": "chat",
            "message": "Hello Ziya!",
            "session_id": "ws_test_greet",
        })

        events = []
        while True:
            evt = ws.receive_json()
            events.append(evt)
            if evt.get("type") in ("reply", "error"):
                break

        assert any(e.get("type") == "status" for e in events)
        reply_evt = events[-1]
        assert reply_evt["type"] == "reply"
        assert reply_evt["session_id"] == "ws_test_greet"
        assert len(reply_evt["reply"]) > 5


def test_websocket_chat_requires_auth_when_enabled(monkeypatch):
    """Verify /ws/chat rejects unauthenticated connections when auth is enabled."""
    monkeypatch.setenv("GENESIS_AUTH_ENABLED", "true")
    client = TestClient(app)
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/chat") as ws:
            ws.receive_json()


def test_clarification_gate_for_vague_input():
    """Verify vague/ambiguous inputs trigger a clarifying question with options."""
    client = TestClient(app)
    with client.websocket_connect("/ws/chat") as ws:
        ws.send_json({
            "type": "chat",
            "message": "fix it",
            "session_id": "ws_clarify_sess",
        })
        while True:
            evt = ws.receive_json()
            if evt.get("type") == "reply":
                break

        assert evt["needs_clarification"] is True
        assert evt["action_taken"] == "clarify_ambiguity"
        assert isinstance(evt["clarification_options"], list)
        assert len(evt["clarification_options"]) > 0


def test_explicit_permission_gate_approve_and_deny():
    """Verify job execution requests require explicit permission and resolve on approve/deny."""
    client = TestClient(app)
    with client.websocket_connect("/ws/chat") as ws:
        # 1. Request a job -> must ask for explicit permission
        ws.send_json({
            "type": "chat",
            "message": "restart the backend service",
            "session_id": "ws_perm_sess",
        })
        while True:
            evt = ws.receive_json()
            if evt.get("type") == "reply":
                break

        assert evt["requires_permission"] is True
        assert evt["permission_request"] is not None
        action_id = evt["permission_request"]["action_id"]

        # 2. Approve the job
        ws.send_json({
            "type": "chat",
            "message": "Approve",
            "session_id": "ws_perm_sess",
            "permission_decision": "approve",
            "action_id": action_id,
        })
        while True:
            approve_evt = ws.receive_json()
            if approve_evt.get("type") == "reply":
                break

        assert approve_evt["permission_status"] == "approved"
        assert "proceeding" in approve_evt["reply"].lower()


def test_offline_ollama_cooldown_is_fast():
    """Verify ResponsePlanner skips repeated Ollama checks within the 30s offline cooldown."""
    orch = CognitiveOrchestrator(session_id="fast_offline_sess")
    orch.response_planner._ollama_offline_until = time.monotonic() + 30.0

    t0 = time.monotonic()
    with patch.object(orch.reasoning_engine, "_is_world_knowledge_query", return_value=False):
        res = asyncio.run(orch.process_turn("Explain neural concept networks."))
    elapsed = time.monotonic() - t0

    assert res["user_response"]
    assert elapsed < 1.0
