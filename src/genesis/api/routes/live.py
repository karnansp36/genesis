"""Live Agent, Multi-Group Mission, and Background Job Monitoring Routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from genesis.cognitive.modules.live_tracker import global_live_tracker

router = APIRouter(prefix="/api/live", tags=["live-monitoring"])


@router.get("/status")
def get_live_activity_status(limit: int = 50) -> dict[str, Any]:
    """Return a live snapshot of dynamic agents, multi-group missions, and background jobs."""
    return global_live_tracker.snapshot(limit=limit)


@router.get("/stream")
async def stream_live_activity() -> StreamingResponse:
    """Real-time Server-Sent Events (SSE) stream of agent creation, work, and background jobs."""
    return StreamingResponse(
        global_live_tracker.subscribe(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
