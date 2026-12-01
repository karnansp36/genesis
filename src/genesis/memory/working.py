"""Working Memory: Bounded-capacity cognitive scratchpad."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel


class WorkingMemoryItem(BaseModel):
    key: str
    value: Any
    priority: float = 1.0
    epistemic_tag: str = "active"


class WorkingMemory:
    """Bounded-capacity active memory following Miller's law (capacity ~ 7 +/- 2)."""

    def __init__(self, capacity: int = 9) -> None:
        self.capacity = capacity
        self._items: dict[str, WorkingMemoryItem] = {}
        self.active_goal: str | None = None
        self.scratchpad: dict[str, Any] = {}

    @property
    def current_load(self) -> int:
        return len(self._items)

    def set_goal(self, goal: str) -> None:
        self.active_goal = goal

    def store(self, key: str, value: Any, priority: float = 1.0, epistemic_tag: str = "active") -> None:
        """Store item in working memory, evicting lowest-priority item if at capacity."""
        if len(self._items) >= self.capacity and key not in self._items:
            # Evict lowest priority
            lowest_key = min(self._items.keys(), key=lambda k: self._items[k].priority)
            del self._items[lowest_key]

        self._items[key] = WorkingMemoryItem(
            key=key, value=value, priority=priority, epistemic_tag=epistemic_tag
        )

    def retrieve(self, key: str) -> Any | None:
        item = self._items.get(key)
        return item.value if item else None

    def clear(self) -> None:
        self._items.clear()
        self.scratchpad.clear()
        self.active_goal = None
