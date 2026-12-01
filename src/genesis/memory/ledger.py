"""Append-only cryptographic event ledger for episodic memory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from genesis.memory.events import EpistemicEvent, EventType


class LedgerIntegrityError(Exception):
    """Raised when an integrity violation or hash mismatch is detected."""
    pass


class EpisodicLedger:
    """Tamper-evident, hash-chained episodic memory ledger."""

    def __init__(self, persistence_path: Path | str | None = None) -> None:
        self.persistence_path = Path(persistence_path) if persistence_path else None
        self._events: list[EpistemicEvent] = []
        self._last_hash: str = "0" * 64

        if self.persistence_path and self.persistence_path.exists():
            self._load()

    @property
    def length(self) -> int:
        return len(self._events)

    @property
    def latest_hash(self) -> str:
        return self._last_hash

    def append(
        self,
        event_type: EventType,
        payload: dict | None = None,
        actor: str = "genesis_core",
        provenance: dict | None = None,
    ) -> EpistemicEvent:
        """Create, cryptographically seal, and append an event to the ledger."""
        if self.persistence_path and self.persistence_path.exists():
            self._sync_with_disk()

        event = EpistemicEvent(
            event_type=event_type,
            actor=actor,
            payload=payload or {},
            provenance=provenance or {},
        )
        seq = len(self._events)
        event.seal(sequence_number=seq, prev_hash=self._last_hash)
        self._events.append(event)
        self._last_hash = event.event_hash

        if self.persistence_path:
            self._persist_event(event)

        return event

    def _sync_with_disk(self) -> None:
        """Lightweight sync to ensure in-memory state matches disk before appending."""
        if not self.persistence_path or not self.persistence_path.exists():
            return
        try:
            with open(self.persistence_path, "r", encoding="utf-8") as f:
                line_count = sum(1 for line in f if line.strip())
            if line_count != len(self._events):
                self._load(auto_recover=True)
        except Exception:
            pass

    def verify_integrity(self) -> bool:
        """Verify the cryptographic hash chain across the entire ledger."""
        expected_prev = "0" * 64
        for idx, event in enumerate(self._events):
            if event.sequence_number != idx:
                raise LedgerIntegrityError(
                    f"Sequence discontinuity at index {idx}: event has sequence {event.sequence_number}"
                )
            if event.prev_hash != expected_prev:
                raise LedgerIntegrityError(
                    f"Hash break at sequence {idx}: expected prev {expected_prev}, got {event.prev_hash}"
                )
            computed_hash = event.calculate_hash()
            if event.event_hash != computed_hash:
                raise LedgerIntegrityError(
                    f"Tamper detected at sequence {idx}: hash {event.event_hash} != {computed_hash}"
                )
            expected_prev = event.event_hash
        return True

    def get_events(
        self,
        event_type: EventType | None = None,
        since_seq: int = 0,
        until_seq: int | None = None,
    ) -> list[EpistemicEvent]:
        """Query events matching filter criteria."""
        end = until_seq if until_seq is not None else len(self._events)
        filtered: list[EpistemicEvent] = []
        for ev in self._events[since_seq:end]:
            if event_type is None or ev.event_type == event_type:
                filtered.append(ev)
        return filtered

    def iterate_episodes(self, chunk_size: int = 10) -> Iterator[list[EpistemicEvent]]:
        """Yield episodic memory chunks for wake-sleep consolidation."""
        for i in range(0, len(self._events), chunk_size):
            yield self._events[i : i + chunk_size]

    def _persist_event(self, event: EpistemicEvent) -> None:
        assert self.persistence_path is not None
        self.persistence_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.persistence_path, "a", encoding="utf-8") as f:
            f.write(event.model_dump_json() + "\n")

    def _load(self, auto_recover: bool = True) -> None:
        assert self.persistence_path is not None
        self._events.clear()
        self._last_hash = "0" * 64
        raw_events: list[EpistemicEvent] = []
        with open(self.persistence_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    ev = EpistemicEvent(**data)
                    raw_events.append(ev)
                except Exception:
                    continue

        valid_events: list[EpistemicEvent] = []
        expected_prev = "0" * 64
        has_error = False
        error_msg = ""

        for idx, ev in enumerate(raw_events):
            if ev.sequence_number != idx or ev.prev_hash != expected_prev or ev.calculate_hash() != ev.event_hash:
                has_error = True
                error_msg = (
                    f"Sequence discontinuity or hash break at index {idx}: "
                    f"event has sequence {ev.sequence_number} (expected {idx})"
                )
                break
            valid_events.append(ev)
            expected_prev = ev.event_hash

        if has_error:
            if auto_recover and valid_events:
                import shutil
                import time

                backup_path = self.persistence_path.with_suffix(
                    f".fork_backup_{int(time.time())}.jsonl"
                )
                try:
                    shutil.copy2(self.persistence_path, backup_path)
                except Exception:
                    pass

                self._events = valid_events
                self._last_hash = valid_events[-1].event_hash
                with open(self.persistence_path, "w", encoding="utf-8") as f:
                    for ev in valid_events:
                        f.write(ev.model_dump_json() + "\n")
                return
            elif not auto_recover:
                self._events = raw_events
                self._last_hash = raw_events[-1].event_hash if raw_events else ("0" * 64)
                raise LedgerIntegrityError(error_msg)

        self._events = valid_events
        self._last_hash = valid_events[-1].event_hash if valid_events else ("0" * 64)
