"""Continuous Asynchronous Priority Task Queue for CPLE."""

from __future__ import annotations

import asyncio
import heapq
from typing import Any

from .task import LearningTask, TaskState


class ContinuousTaskQueue:
    """Non-blocking, prioritized, deduplicating task queue for streaming workers."""

    def __init__(self, max_queue_size: int = 5000) -> None:
        self.max_queue_size = max_queue_size
        self._heap: list[tuple[int, float, str, LearningTask]] = []
        self._tasks_by_id: dict[str, LearningTask] = {}
        self._enqueued_keys: set[str] = set()
        self._completed_keys: set[str] = set()
        self._condition = asyncio.Condition()

        # Telemetry
        self.total_enqueued = 0
        self.total_completed = 0
        self.total_deduplicated = 0

    def put_nowait(self, task: LearningTask) -> bool:
        """Synchronously enqueue a task without awaiting."""
        key = task.canonical_key
        if key in self._completed_keys or key in self._enqueued_keys:
            self.total_deduplicated += 1
            task.transition_to(TaskState.DUPLICATE, reason="Canonical concept already known")
            return False

        if len(self._heap) >= self.max_queue_size:
            return False

        self._enqueued_keys.add(key)
        self._tasks_by_id[task.task_id] = task
        task.transition_to(TaskState.QUEUED)
        heapq.heappush(self._heap, (task.priority.value, task.created_at, task.task_id, task))
        self.total_enqueued += 1

        try:
            self._condition.notify()
        except RuntimeError:
            pass

        return True

    async def put(self, task: LearningTask) -> bool:
        """Enqueue a new learning task if not already known or active."""
        async with self._condition:
            result = self.put_nowait(task)
            if result:
                self._condition.notify()
            return result

    async def put_batch(self, tasks: list[LearningTask]) -> int:
        """Enqueue multiple tasks atomically."""
        added = 0
        for t in tasks:
            if await self.put(t):
                added += 1
        return added

    async def get(self) -> LearningTask:
        """Wait for and retrieve the next highest-priority task."""
        async with self._condition:
            while not self._heap:
                await self._condition.wait()

            _, _, _, task = heapq.heappop(self._heap)
            task.transition_to(TaskState.RESEARCHING)
            return task

    def mark_completed(self, task: LearningTask, accepted: bool = True) -> None:
        """Record task completion and free active key."""
        key = task.canonical_key
        if key in self._enqueued_keys:
            self._enqueued_keys.remove(key)
        self._completed_keys.add(key)
        self.total_completed += 1
        task.transition_to(TaskState.ACCEPTED if accepted else TaskState.REJECTED)

    def mark_failed(self, task: LearningTask, reason: str = "") -> None:
        """Mark task as failed or retry if attempts remain."""
        key = task.canonical_key
        if task.retry_count < task.max_retries:
            task.retry_count += 1
            task.transition_to(TaskState.RETRYING, reason=reason)
            # Reinsert into heap with slight penalty
            heapq.heappush(self._heap, (task.priority.value + 1, task.created_at, task.task_id, task))
        else:
            if key in self._enqueued_keys:
                self._enqueued_keys.remove(key)
            task.transition_to(TaskState.FAILED, reason=reason)

    def size(self) -> int:
        """Number of items waiting in queue."""
        return len(self._heap)

    def is_known(self, domain: str, concept: str) -> bool:
        """Check if concept is currently queued or already completed."""
        key = f"{domain.strip().lower()}::{concept.strip().lower()}"
        return key in self._completed_keys or key in self._enqueued_keys

    def telemetry(self) -> dict[str, Any]:
        """Live queue metrics."""
        return {
            "queue_depth": len(self._heap),
            "total_enqueued": self.total_enqueued,
            "total_completed": self.total_completed,
            "total_deduplicated": self.total_deduplicated,
            "completed_knowledge_keys": len(self._completed_keys),
        }
