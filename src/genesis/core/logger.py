"""Immutable, tamper-evident audit logger (Flight Recorder) for AURA.

Every event is recorded with an immutable timestamp, UUID, and cryptographic hash chain.
No AI agent can alter past entries without breaking the SHA-256 hash chain.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

AUDIT_LOG_FILE = Path("data/audit_log.jsonl")


class AuditEvent(BaseModel):
    """An immutable audit event record."""

    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = Field(default_factory=time.time)
    event_type: str
    payload: dict[str, Any]
    prev_hash: str
    record_hash: str = ""

    def calculate_hash(self) -> str:
        data = {
            "event_id": self.event_id,
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "payload": self.payload,
            "prev_hash": self.prev_hash,
        }
        raw = json.dumps(data, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


_last_hash: str = "GENESIS_ROOT_HASH_AURA_0000"


def log_event(event_type: str, payload: dict[str, Any]) -> AuditEvent:
    """Append a tamper-evident audit event to data/audit_log.jsonl."""
    global _last_hash
    AUDIT_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    # If log file exists and has entries, read the last hash
    if AUDIT_LOG_FILE.exists() and _last_hash == "GENESIS_ROOT_HASH_AURA_0000":
        try:
            with open(AUDIT_LOG_FILE, encoding="utf-8") as f:
                lines = f.readlines()
                if lines:
                    last_obj = json.loads(lines[-1].strip())
                    _last_hash = last_obj.get("record_hash", _last_hash)
        except Exception:
            pass

    event = AuditEvent(
        event_type=event_type,
        payload=payload,
        prev_hash=_last_hash,
    )
    event.record_hash = event.calculate_hash()
    _last_hash = event.record_hash

    with open(AUDIT_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(event.model_dump_json() + "\n")

    return event


def read_recent_audit_logs(limit: int = 50) -> list[dict[str, Any]]:
    """Read the most recent tamper-evident audit logs."""
    if not AUDIT_LOG_FILE.exists():
        return []
    try:
        with open(AUDIT_LOG_FILE, encoding="utf-8") as f:
            lines = f.readlines()
            recent = lines[-limit:]
            logs: list[dict[str, Any]] = [json.loads(line.strip()) for line in reversed(recent)]
            return logs
    except Exception:
        return []
