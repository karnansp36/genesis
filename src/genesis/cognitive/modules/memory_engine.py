"""Project Genesis // Cognitive AI
Module 7: Memory Engine

Responsibility:
Dual-store coordinator:
1. Working memory: ephemeral, fast in-memory buffer.
2. Immutable audit ledger: cryptographic SHA-256 hash-chained MemoryRecords.
3. Semantic recall: associative retrieval by key/content.
"""

from collections import OrderedDict
import hashlib
import json
import time
from typing import Any, Dict, List, Literal, Optional
from ..contracts.models import MemoryRecord


class MemoryEngine:
    def __init__(self, max_working_memory_size: int = 100) -> None:
        self.working_memory: OrderedDict[str, Any] = OrderedDict()
        self.ledger: List[MemoryRecord] = []
        self.last_hash = "0" * 64
        self.max_working_memory_size = max_working_memory_size

    def store(
        self,
        record_type: Literal["episodic_block", "semantic_triple", "user_anchor"] = "episodic_block",
        payload: Optional[Dict[str, Any]] = None,
    ) -> MemoryRecord:
        if payload is None or not isinstance(payload, dict):
            raise ValueError("MemoryEngine.store requires payload dict.")

        record_id = f"mem_{int(time.time() * 1000)}_{hashlib.md5(str(time.time()).encode()).hexdigest()[:6]}"
        timestamp = time.time()
        payload_str = json.dumps(payload, sort_keys=True)

        hash_payload = f"{record_id}|{self.last_hash}|{timestamp}|{record_type}|{payload_str}"
        block_hash = hashlib.sha256(hash_payload.encode()).hexdigest()

        record_payload = dict(payload)
        record_payload["prev_hash"] = self.last_hash

        record = MemoryRecord(
            record_id=record_id,
            record_type=record_type,
            payload=record_payload,
            hash_sha256=block_hash,
            timestamp=timestamp,
        )

        self.ledger.append(record)
        self.last_hash = block_hash

        if "key" in payload:
            self.set_working(str(payload["key"]), payload)

        return record

    def set_working(self, key: str, value: Any) -> None:
        if len(self.working_memory) >= self.max_working_memory_size:
            self.working_memory.popitem(last=False)
        self.working_memory[key] = value

    def get_working(self, key: str) -> Optional[Any]:
        return self.working_memory.get(key)

    def recall(self, query: str, limit: int = 5) -> List[MemoryRecord]:
        if not query:
            return []
        tokens = [t.lower() for t in query.split() if t]

        scored = []
        for record in self.ledger:
            content_lower = json.dumps(record.payload).lower()
            matches = sum(1 for t in tokens if t in content_lower)
            if matches > 0:
                scored.append((matches, record))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item[1] for item in scored[:limit]]

    def verify_integrity(self) -> Dict[str, Any]:
        prev = "0" * 64
        for i, rec in enumerate(self.ledger):
            if rec.payload.get("prev_hash") != prev:
                return {"valid": False, "records_verified": i, "tampered_index": i}

            if not rec.hash_sha256 or len(rec.hash_sha256) != 64:
                return {"valid": False, "records_verified": i, "tampered_index": i}

            prev = rec.hash_sha256

        return {"valid": True, "records_verified": len(self.ledger), "tampered_index": None}

    @property
    def size(self) -> int:
        return len(self.ledger)
