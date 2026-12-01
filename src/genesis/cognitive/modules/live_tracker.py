"""Real-Time Live Activity & Agent Telemetry Tracker for Genesis / Ziya.

Provides a thread-safe, async-compatible event hub that tracks:
- Dynamic agent creation, working status, and termination
- Multi-group mission & group lifecycle (Paperclip Org Chart)
- Skill synthesis & sandbox validation progress
- Background jobs (e.g., Ollama mini-model pulls, research crawls)
- Real-time Server-Sent Events (SSE) subscription for live UI monitoring
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, AsyncIterator


@dataclass
class LiveEvent:
    """Single real-time telemetry event."""

    event_id: str
    event_type: str
    entity_type: str  # mission | group | agent | skill | job | model
    entity_id: str
    title: str
    status: str
    detail: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LiveActivityTracker:
    """Thread-safe hub for live agent, group, skill, and background job monitoring."""

    def __init__(self, max_events: int = 250) -> None:
        self._lock = threading.Lock()
        self._events: deque[LiveEvent] = deque(maxlen=max_events)
        self._active_agents: dict[str, dict[str, Any]] = {}
        self._active_groups: dict[str, dict[str, Any]] = {}
        self._active_missions: dict[str, dict[str, Any]] = {}
        self._background_jobs: dict[str, dict[str, Any]] = {}
        self._subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[LiveEvent]]] = []

    def emit(
        self,
        event_type: str,
        entity_type: str,
        entity_id: str,
        title: str,
        status: str,
        detail: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> LiveEvent:
        """Record a live event, update entity state, and push to SSE subscribers."""
        meta = dict(metadata or {})
        evt = LiveEvent(
            event_id=f"evt_{uuid.uuid4().hex[:8]}",
            event_type=event_type,
            entity_type=entity_type,
            entity_id=entity_id,
            title=title,
            status=status,
            detail=detail,
            metadata=meta,
        )
        now = evt.timestamp

        with self._lock:
            self._events.append(evt)
            record = {
                "id": entity_id,
                "title": title,
                "status": status,
                "detail": detail,
                "metadata": meta,
                "updated_at": now,
            }
            if entity_type == "agent":
                if status in ("terminated", "completed", "failed"):
                    existing = self._active_agents.get(entity_id, {})
                    record["started_at"] = existing.get("started_at", now)
                    record["ended_at"] = now
                else:
                    record["started_at"] = self._active_agents.get(entity_id, {}).get("started_at", now)
                self._active_agents[entity_id] = record
            elif entity_type == "group":
                self._active_groups[entity_id] = record
            elif entity_type == "mission":
                self._active_missions[entity_id] = record
            elif entity_type == "job":
                self._background_jobs[entity_id] = record

            subscribers = list(self._subscribers)

        for loop, queue in subscribers:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(queue.put_nowait, evt)
            except Exception:
                pass

        return evt

    def snapshot(self, limit: int = 50) -> dict[str, Any]:
        """Return current snapshot of missions, groups, agents, jobs, and recent events."""
        with self._lock:
            agents = list(self._active_agents.values())
            groups = list(self._active_groups.values())
            missions = list(self._active_missions.values())
            jobs = list(self._background_jobs.values())
            events = [e.to_dict() for e in list(self._events)[-limit:]]

        working_agents = [a for a in agents if a.get("status") in ("spawned", "working", "running")]
        running_jobs = [j for j in jobs if j.get("status") in ("running", "started", "pending")]
        return {
            "summary": {
                "working_agents_count": len(working_agents),
                "total_tracked_agents": len(agents),
                "active_groups_count": len([g for g in groups if g.get("status") == "running"]),
                "active_missions_count": len([m for m in missions if m.get("status") == "running"]),
                "running_jobs_count": len(running_jobs),
            },
            "missions": missions[-10:],
            "groups": groups[-20:],
            "agents": agents[-30:],
            "background_jobs": jobs[-20:],
            "recent_events": events,
        }

    async def subscribe(self) -> AsyncIterator[str]:
        """Async generator yielding SSE-formatted live events."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[LiveEvent] = asyncio.Queue(maxsize=200)
        entry = (loop, queue)
        with self._lock:
            self._subscribers.append(entry)

        try:
            # Send initial snapshot immediately upon connect
            yield f"event: snapshot\ndata: {json.dumps(self.snapshot(limit=25))}\n\n"
            while True:
                try:
                    evt = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"event: {evt.event_type}\ndata: {json.dumps(evt.to_dict())}\n\n"
                except asyncio.TimeoutError:
                    # Keep-alive heartbeat
                    yield ": keep-alive\n\n"
        finally:
            with self._lock:
                if entry in self._subscribers:
                    self._subscribers.remove(entry)

    def clear(self) -> None:
        """Reset tracked state (useful for unit tests)."""
        with self._lock:
            self._events.clear()
            self._active_agents.clear()
            self._active_groups.clear()
            self._active_missions.clear()
            self._background_jobs.clear()


global_live_tracker = LiveActivityTracker()
