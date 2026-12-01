"""Central Intelligence Controller for Continuous Parallel Learning (CPLE).

Coordinates goal setting, dynamic topic discovery, continuous streaming workers,
knowledge gap identification, and episodic memory integration.
"""

from __future__ import annotations

import asyncio
import time

from pydantic import BaseModel

from ..discovery.topic_discovery import UniversalTopicDiscoverer
from ..knowledge.store import DomainAgnosticKnowledgeStore, global_knowledge_store
from ..pipeline.queue import ContinuousTaskQueue
from ..pipeline.task import LearningTask
from ..workers.reusable_pool import ReusableWorkerPool
from genesis.memory.dual_memory import DualMemorySystem
from genesis.memory.events import EventType


class CPLEStatus(BaseModel):
    """Real-time telemetry and status of the CPLE learning engine."""

    active_goal: str
    is_running: bool
    queue_depth: int
    total_tasks_completed: int
    total_accepted: int
    total_rejected: int
    total_deduplicated: int
    throughput_per_minute: float
    elapsed_seconds: float
    stored_concepts_count: int


class CentralIntelligenceController:
    """Master controller managing the continuous parallel learning lifecycle."""

    def __init__(
        self,
        concurrency: int | None = None,
        store: DomainAgnosticKnowledgeStore | None = None,
        memory: DualMemorySystem | None = None,
    ) -> None:
        self.concurrency = concurrency
        self.store = store or global_knowledge_store
        self.memory = memory or DualMemorySystem(persistence_dir="data/genesis")
        self.discoverer = UniversalTopicDiscoverer()
        self.queue = ContinuousTaskQueue(max_queue_size=5000)
        self.worker_pool = ReusableWorkerPool(
            queue=self.queue,
            concurrency=concurrency,
            on_concept_accepted=self._on_concept_accepted,
        )

        self.active_goal: str = "English Communication"
        self._is_running: bool = False
        self._supervisor_task: asyncio.Task | None = None
        self.start_time: float = time.time()

    def set_goal(self, goal: str) -> None:
        """Update active learning goal and populate initial concept discovery."""
        self.active_goal = goal
        self._discover_initial_tasks(goal)

    def _discover_initial_tasks(self, goal: str) -> None:
        """Decompose goal into initial task graph."""
        known_concepts = set()
        dom_concepts = self.store.get_all_concepts_in_domain(goal)
        for c in dom_concepts:
            known_concepts.add(c.name.lower())

        tasks = self.discoverer.discover_tasks(goal, existing_concepts=known_concepts)
        for t in tasks:
            self.queue.put_nowait(t)

    def _on_concept_accepted(self, task: LearningTask) -> None:
        """Callback invoked immediately whenever any worker validates a concept."""
        # 1. Commit to domain-agnostic knowledge store
        self.store.store_task_result(task)

        # 2. Record experience in episodic ledger
        try:
            self.memory.record_experience(
                EventType.OBSERVATION,
                {
                    "type": "cple_concept_learned",
                    "domain": task.domain,
                    "concept": task.concept,
                    "concept_type": task.concept_type,
                    "findings_count": len(task.extracted_findings),
                    "interpretation": task.interpretation,
                },
                actor="cple_worker_pool",
            )
        except Exception:
            pass

        # 3. Dynamic Knowledge Gap Discovery: extract subconcepts from raw text chunks
        for chunk in task.raw_text_chunks:
            known = {c.name.lower() for c in self.store.get_all_concepts_in_domain(task.domain)}
            subtasks = self.discoverer.discover_subconcepts_from_text(
                domain=task.domain,
                parent_concept=task.concept,
                text=chunk,
                existing_concepts=known,
            )
            for sub in subtasks:
                self.queue.put_nowait(sub)

    def start(self) -> None:
        """Start the continuous parallel learning engine."""
        if self._is_running:
            return
        self._is_running = True
        self.start_time = time.time()
        self.worker_pool.start()
        self._discover_initial_tasks(self.active_goal)
        self._supervisor_task = asyncio.create_task(self._supervisor_loop())

    async def stop(self) -> None:
        """Stop the learning engine."""
        self._is_running = False
        if self._supervisor_task:
            self._supervisor_task.cancel()
        await self.worker_pool.stop()

    async def _supervisor_loop(self) -> None:
        """Continuous supervisor ensuring the queue never starves."""
        while self._is_running:
            try:
                # If queue depth drops low, discover more concepts
                if self.queue.size() < 10:
                    self._discover_initial_tasks(self.active_goal)

                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(5.0)

    def get_status(self) -> CPLEStatus:
        """Return real-time telemetry."""
        now = time.time()
        elapsed = max(1.0, now - self.start_time)
        q_telemetry = self.queue.telemetry()
        pool_telemetry = self.worker_pool.telemetry()

        return CPLEStatus(
            active_goal=self.active_goal,
            is_running=self._is_running,
            queue_depth=q_telemetry["queue_depth"],
            total_tasks_completed=q_telemetry["total_completed"],
            total_accepted=pool_telemetry["total_accepted"],
            total_rejected=pool_telemetry["total_rejected"],
            total_deduplicated=q_telemetry["total_deduplicated"],
            throughput_per_minute=pool_telemetry["throughput_per_minute"],
            elapsed_seconds=round(elapsed, 1),
            stored_concepts_count=self.store.get_summary()["total_concepts"],
        )
