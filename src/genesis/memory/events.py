"""Epistemic Event Ledger schemas and cryptographic event definitions."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class EventType(str, Enum):
    OBSERVATION = "OBSERVATION"
    ACTION = "ACTION"
    PREDICTION = "PREDICTION"
    PREDICTION_ERROR = "PREDICTION_ERROR"
    HYPOTHESIS_FORMED = "HYPOTHESIS_FORMED"
    HYPOTHESIS_VERIFIED = "HYPOTHESIS_VERIFIED"
    HYPOTHESIS_REFUTED = "HYPOTHESIS_REFUTED"
    EXPERIMENT = "EXPERIMENT"
    CONSOLIDATION = "CONSOLIDATION"
    PRIMITIVE_REGISTERED = "PRIMITIVE_REGISTERED"
    ANOMALY_DETECTED = "ANOMALY_DETECTED"
    SELF_MUTATION = "SELF_MUTATION"


class EpistemicEvent(BaseModel):
    """An immutable, cryptographically chained event in the episodic ledger."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    sequence_number: int = 0
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    event_type: EventType
    actor: str = "genesis_core"  # e.g., "agent", "environment", "mentor"
    payload: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)
    prev_hash: str = "0" * 64
    event_hash: str = ""

    def calculate_hash(self) -> str:
        """Compute SHA-256 hash of event fields including previous hash."""
        data = {
            "id": self.id,
            "sequence_number": self.sequence_number,
            "timestamp": self.timestamp,
            "event_type": self.event_type.value,
            "actor": self.actor,
            "payload": self.payload,
            "provenance": self.provenance,
            "prev_hash": self.prev_hash,
        }
        serialized = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def seal(self, sequence_number: int, prev_hash: str) -> EpistemicEvent:
        """Seal event with sequence number and previous hash, returning self."""
        self.sequence_number = sequence_number
        self.prev_hash = prev_hash
        self.event_hash = self.calculate_hash()
        return self
