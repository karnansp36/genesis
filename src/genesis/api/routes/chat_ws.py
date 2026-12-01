"""Asynchronous WebSocket chat endpoint for Genesis / Ziya."""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from genesis.api.auth import (
    COOKIE_NAME,
    decode_access_token,
    get_master_admin_username,
    is_auth_enabled,
    is_master_admin,
)
from genesis.api.rate_limit import SlidingWindowRateLimiter

logger = logging.getLogger("genesis.api.chat_ws")

router = APIRouter(tags=["chat-ws"])

_ws_rate_limiter = SlidingWindowRateLimiter(
    max_requests=int(os.environ.get("GENESIS_CHAT_RATE_LIMIT", "30")),
    window_seconds=60,
)

# Shared per-session cognitive orchestrator cache (imported lazily from server or local fallback)
_WS_ORCHESTRATORS: dict[str, Any] = {}


def _get_orchestrator(session_id: str) -> Any:
    try:
        from genesis.api.server import get_cognitive_orchestrator

        return get_cognitive_orchestrator(session_id)
    except Exception:
        from genesis.cognitive.pipeline.orchestrator import CognitiveOrchestrator

        if session_id not in _WS_ORCHESTRATORS:
            _WS_ORCHESTRATORS[session_id] = CognitiveOrchestrator(session_id=session_id)
        return _WS_ORCHESTRATORS[session_id]


def _authenticate_websocket(websocket: WebSocket) -> str | None:
    """Validate Bearer header, HTTP-only cookie, or ?token= query param on WS handshake."""
    if not is_auth_enabled():
        return get_master_admin_username()

    token: str | None = None
    auth_header = websocket.headers.get("authorization") or websocket.headers.get("Authorization")
    if auth_header and auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
    if not token and COOKIE_NAME in websocket.cookies:
        token = websocket.cookies[COOKIE_NAME]
    if not token and "token" in websocket.query_params:
        token = websocket.query_params["token"]

    if not token:
        return None
    try:
        payload = decode_access_token(token)
        sub = payload.get("sub")
        return str(sub) if sub else None
    except Exception:
        return None


def _check_ws_rate_limit(websocket: WebSocket) -> str | None:
    """Return error detail if rate limited, else None."""
    forwarded = websocket.headers.get("x-forwarded-for")
    ip = forwarded.split(",")[0].strip() if forwarded else (websocket.client.host if websocket.client else "unknown")

    class _FakeReq:
        headers = websocket.headers
        client = type("_C", (), {"host": ip})()

    try:
        _ws_rate_limiter.check(_FakeReq(), scope="ws_chat")  # type: ignore[arg-type]
        return None
    except Exception as exc:
        return getattr(exc, "detail", "Rate limit exceeded.")


@router.websocket("/ws/chat")
async def websocket_chat_endpoint(websocket: WebSocket) -> None:
    """Bi-directional asynchronous WebSocket chat with live status, token streaming, clarification, and permission gates."""
    user = _authenticate_websocket(websocket)
    if not user:
        await websocket.close(code=1008, reason="Authentication required")
        return

    await websocket.accept()
    active_task: asyncio.Task[None] | None = None
    send_lock = asyncio.Lock()

    async def _send_json(payload: dict[str, Any]) -> None:
        async with send_lock:
            await websocket.send_json(payload)

    async def _handle_chat_message(data: dict[str, Any]) -> None:
        raw_msg = str(data.get("message", "")).strip()
        session_id = str(data.get("session_id") or "default")[:128]
        mode = str(data.get("mode") or "autonomous")[:64]
        history = data.get("history") or []
        permission_decision = data.get("permission_decision")

        if not raw_msg or len(raw_msg) > 4000:
            await _send_json({
                "type": "error",
                "code": 422,
                "detail": "Message must be between 1 and 4000 characters.",
                "session_id": session_id,
            })
            return

        if not isinstance(history, list) or len(history) > 50:
            history = history[-50:] if isinstance(history, list) else []

        rate_err = _check_ws_rate_limit(websocket)
        if rate_err:
            await _send_json({
                "type": "error",
                "code": 429,
                "detail": rate_err,
                "session_id": session_id,
            })
            return

        async def _on_event(evt: dict[str, Any]) -> None:
            await _send_json(evt)

        try:
            orch = _get_orchestrator(session_id)
            turn_res = await orch.process_turn(
                raw_msg,
                turn_metadata={
                    "history": history,
                    "mode": mode,
                    "session_id": session_id,
                    "permission_decision": permission_decision,
                    "user_id": user,
                    "is_master_admin": is_master_admin(user),
                },
                on_event=_on_event,
            )
            reply_text = turn_res["user_response"]
            intent_id = turn_res.get("top_intent", "general_conversation")
            action_taken = (
                turn_res["plan"].action_type
                if turn_res.get("plan") is not None
                else "conversational_turn"
            )

            # Sync legacy history & audit log in background thread so WS response is immediate
            try:
                from genesis.api.server import global_conversational_orchestrator, log_event, state

                await asyncio.to_thread(
                    global_conversational_orchestrator.record_message,
                    session_id=session_id,
                    role="user",
                    content=raw_msg,
                )
                await asyncio.to_thread(
                    global_conversational_orchestrator.record_message,
                    session_id=session_id,
                    role="assistant",
                    content=reply_text,
                )
                await asyncio.to_thread(
                    log_event,
                    "HUMAN_CHAT_MESSAGE",
                    {
                        "user_message": raw_msg,
                        "reply": reply_text,
                        "category": "general_conversation",
                        "action_taken": action_taken,
                        "goal": state.current_goal,
                        "mode": mode,
                        "transport": "websocket",
                    },
                )
            except Exception:
                pass

            await _send_json({
                "type": "reply",
                "reply": reply_text,
                "category": "general_conversation",
                "intent": intent_id,
                "action_taken": action_taken,
                "session_id": session_id,
                "mode": mode,
                "latency_ms": turn_res.get("latency_ms", 0),
                "needs_clarification": turn_res.get("needs_clarification", False),
                "clarification_options": turn_res.get("clarification_options", []),
                "requires_permission": turn_res.get("requires_permission", False),
                "permission_request": turn_res.get("permission_request"),
                "permission_status": turn_res.get("permission_status"),
            })
        except asyncio.CancelledError:
            await _send_json({
                "type": "status",
                "stage": "cancelled",
                "session_id": session_id,
            })
        except Exception as exc:
            logger.error("WebSocket chat error: %s", exc)
            await _send_json({
                "type": "error",
                "code": 500,
                "detail": "Failed to process message.",
                "session_id": session_id,
            })

    try:
        while True:
            data = await websocket.receive_json()
            msg_type = str(data.get("type", "chat")).lower()

            if msg_type == "ping":
                await _send_json({"type": "pong"})
                continue

            if msg_type == "cancel":
                if active_task and not active_task.done():
                    active_task.cancel()
                continue

            if active_task and not active_task.done():
                active_task.cancel()

            active_task = asyncio.create_task(_handle_chat_message(data))
    except WebSocketDisconnect:
        if active_task and not active_task.done():
            active_task.cancel()
    except Exception as exc:
        logger.debug("WebSocket connection closed: %s", exc)
        if active_task and not active_task.done():
            active_task.cancel()
