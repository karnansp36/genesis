"""End-to-end streaming pipeline test for CPLE."""

import asyncio
from genesis.cple.pipeline.task import LearningTask, TaskPriority
from genesis.cple.pipeline.queue import ContinuousTaskQueue
from genesis.cple.workers.reusable_pool import ReusableWorkerPool
from genesis.cple.knowledge.store import DomainAgnosticKnowledgeStore


def test_end_to_end_streaming_learning(tmp_path):
    async def _run():
        queue = ContinuousTaskQueue()
        store = DomainAgnosticKnowledgeStore(persistence_path=tmp_path / "kb.json")

        accepted_tasks: list[LearningTask] = []

        def on_accepted(task: LearningTask):
            store.store_task_result(task)
            accepted_tasks.append(task)

        # 3 concurrent workers in pool
        pool = ReusableWorkerPool(queue=queue, concurrency=3, on_concept_accepted=on_accepted)

        # Enqueue 4 tasks across different domains
        tasks = [
            LearningTask(domain="Python", concept="functions and parameters", priority=TaskPriority.CRITICAL_PREREQUISITE),
            LearningTask(domain="Python", concept="iteration with loops", priority=TaskPriority.HIGH_FOUNDATION),
            LearningTask(domain="Physics", concept="gravitational acceleration", priority=TaskPriority.NORMAL_CONCEPT),
            LearningTask(domain="English", concept="active listening skills", priority=TaskPriority.NORMAL_CONCEPT),
        ]
        for t in tasks:
            queue.put_nowait(t)

        assert queue.size() == 4

        # Start streaming workers
        pool.start()

        # Let workers process streaming tasks (fast synthetic fallback/cache)
        max_wait = 10.0
        start = asyncio.get_event_loop().time()
        while len(accepted_tasks) < 4 and (asyncio.get_event_loop().time() - start) < max_wait:
            await asyncio.sleep(0.1)

        await pool.stop()

        assert len(accepted_tasks) >= 3
        assert queue.size() == 0

        # Check domain store has multi-domain concepts
        py_concepts = store.get_all_concepts_in_domain("Python")
        phys_concepts = store.get_all_concepts_in_domain("Physics")
        assert len(py_concepts) >= 1
        assert len(phys_concepts) >= 1

        # Check telemetry
        telem = pool.telemetry()
        assert telem["total_accepted"] >= 3
        assert telem["throughput_per_minute"] > 0

    asyncio.run(_run())
