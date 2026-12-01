"""Unit tests for Dynamic, Elastic Self-Sizing Multi-Agent Concurrency."""

import asyncio
import os

from genesis.cple.pipeline.queue import ContinuousTaskQueue
from genesis.cple.pipeline.task import LearningTask
from genesis.cple.workers.reusable_pool import ReusableWorkerPool
from genesis.research.agents import ParallelResearchSwarm, ResearchTask


def test_system_capacity_calculation():
    """Verify system capacity dynamically scales with CPU cores and clamps safely."""
    capacity = ReusableWorkerPool.calculate_system_capacity()
    cores = os.cpu_count() or 4
    expected = max(2, min(16, cores * 3))
    assert capacity == expected
    assert 2 <= capacity <= 16


def test_reusable_pool_auto_scale_defaults():
    """Verify pool defaults to auto_scaling when concurrency is not hardcoded."""
    queue = ContinuousTaskQueue()
    pool = ReusableWorkerPool(queue=queue, concurrency=None, min_workers=1)

    assert pool.auto_scale is True
    assert pool.min_workers == 1
    assert pool.max_workers == pool.system_capacity
    assert len(pool.workers) == 1  # Starts with min_workers


def test_calculate_required_workers():
    """Verify worker requirement formula responds directly to queue depth."""
    queue = ContinuousTaskQueue()
    pool = ReusableWorkerPool(queue=queue, concurrency=None, min_workers=2, max_workers=8)

    # Empty queue requires min_workers
    assert pool.calculate_required_workers() == 2

    # Put 3 tasks into queue
    for i in range(3):
        queue.put_nowait(LearningTask(domain="English", concept=f"word_{i}"))

    # Required workers should be queue size + 1 (clamped to max_workers)
    # 3 + 1 = 4
    assert pool.calculate_required_workers() == 4

    # Put 20 tasks into queue -> clamped at max_workers = 8
    for i in range(20):
        queue.put_nowait(LearningTask(domain="English", concept=f"extra_{i}"))
    assert pool.calculate_required_workers() == 8


def test_reusable_pool_elastic_scale_up():
    """Verify worker pool dynamically scales up new workers when work arrives."""
    async def _run():
        queue = ContinuousTaskQueue()
        pool = ReusableWorkerPool(queue=queue, concurrency=None, min_workers=1, max_workers=6)

        # Start pool
        pool.start()
        assert len(pool.workers) == 1

        # Enqueue 4 tasks
        for i in range(4):
            await queue.put(LearningTask(domain="English", concept=f"concept_{i}"))

        # Trigger scaling logic
        pool._scale_workers_if_needed()

        # Active workers should have scaled up to match demand (up to min(4+1, 6) = 5)
        assert len(pool.workers) >= 4
        assert len(pool.workers) <= 6

        await pool.stop()

    asyncio.run(_run())


def test_parallel_research_swarm_dynamic_sizing(monkeypatch):
    """Verify ParallelResearchSwarm dynamically sizes workers to match task count."""
    async def _run():
        swarm = ParallelResearchSwarm(concurrency=None)
        assert swarm.auto_scale is True
        assert swarm.system_capacity == ReusableWorkerPool.calculate_system_capacity()

        # Mock execute on researcher
        async def mock_execute(task):
            from genesis.research.agents import ResearchBundle
            from genesis.research.lexicon import LexiconEntry

            entry = LexiconEntry(
                word=task.subject, part_of_speech="noun", definition="test"
            )
            return ResearchBundle(
                task=task,
                findings=[],
                lexicon_entry=entry,
                duration_seconds=0.01,
                sources_visited=[],
                raw_text_length=10,
            )

        monkeypatch.setattr(swarm.researcher, "investigate_bundle", mock_execute)

        # Execute batch with 3 tasks -> only 3 workers should be utilized
        tasks = [
            ResearchTask(subject=f"subj_{i}", goal="test", rationale="test", hypothesis="test")
            for i in range(3)
        ]

        results = await swarm.execute_batch(tasks)
        assert len(results) == 3

        # Concurrency in status should reflect the batch size
        status = swarm.get_swarm_status()
        assert status["active_workers"] == 3

    asyncio.run(_run())
