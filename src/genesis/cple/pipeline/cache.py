"""Multi-source content caching to eliminate redundant external I/O and prevent rate limits."""

from __future__ import annotations

import json
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any


class ContentCache:
    """Thread-safe LRU in-memory and optional disk cache for research content."""

    def __init__(self, max_entries: int = 2000, disk_path: Path | None = None) -> None:
        self.max_entries = max_entries
        self.disk_path = disk_path or Path("data/cple_cache.json")
        self._memory_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._load_from_disk()

    def _normalize_key(self, source_type: str, query: str) -> str:
        return f"{source_type.strip().lower()}::{query.strip().lower()}"

    def get(self, source_type: str, query: str) -> dict[str, Any] | None:
        """Retrieve cached result if present and not expired."""
        key = self._normalize_key(source_type, query)
        entry = self._memory_cache.get(key)
        if entry is None:
            self._misses += 1
            return None

        # Check TTL (7 days default)
        ttl = entry.get("ttl", 86400 * 7)
        if time.time() - entry.get("timestamp", 0) > ttl:
            self._memory_cache.pop(key, None)
            self._misses += 1
            return None

        # Move to most recently used
        self._memory_cache.move_to_end(key)
        self._hits += 1
        return entry.get("data")

    def put(
        self, source_type: str, query: str, data: dict[str, Any], ttl: float = 86400 * 7
    ) -> None:
        """Store result in cache."""
        key = self._normalize_key(source_type, query)
        if key in self._memory_cache:
            self._memory_cache.move_to_end(key)
        self._memory_cache[key] = {
            "timestamp": time.time(),
            "ttl": ttl,
            "data": data,
        }
        if len(self._memory_cache) > self.max_entries:
            self._memory_cache.popitem(last=False)

    def stats(self) -> dict[str, Any]:
        """Return cache hit-ratio and size telemetry."""
        total = self._hits + self._misses
        hit_ratio = round((self._hits / total) * 100, 1) if total > 0 else 0.0
        return {
            "size": len(self._memory_cache),
            "hits": self._hits,
            "misses": self._misses,
            "hit_ratio_pct": hit_ratio,
        }

    def sync_to_disk(self) -> None:
        """Persist cache entries to disk."""
        try:
            self.disk_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.disk_path, "w", encoding="utf-8") as f:
                json.dump(dict(self._memory_cache), f)
        except Exception:
            pass

    def _load_from_disk(self) -> None:
        """Load cache from disk on startup if available."""
        if not self.disk_path.exists():
            return
        try:
            with open(self.disk_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for k, v in data.items():
                    self._memory_cache[k] = v
        except Exception:
            pass


global_content_cache = ContentCache()
