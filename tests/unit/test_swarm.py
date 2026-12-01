"""Unit tests for Paperclip-inspired Multi-Agent Parallel Swarm (15 concurrent agents)."""

from __future__ import annotations

import asyncio

from genesis.research.agents import (
    ExplorerAgent,
    ParallelResearchSwarm,
    ResearchTask,
    ReviewerJudge,
    SWARM_AGENT_ROLES,
    SwarmWorkerStatus,
)


def test_swarm_worker_roles_initialized() -> None:
    """Verify that 15 distinct specialist agents are configured."""
    assert len(SWARM_AGENT_ROLES) == 15
    swarm = ParallelResearchSwarm(concurrency=15)
    assert len(swarm.workers) == 15
    assert swarm.concurrency == 15

    worker_ids = [w.worker_id for w in swarm.workers]
    assert len(set(worker_ids)) == 15
    assert worker_ids[0] == "Worker-01"
    assert worker_ids[14] == "Worker-15"


def test_explorer_generates_batch_of_15_distinct_tasks() -> None:
    """Verify that ExplorerAgent produces 15 non-overlapping tasks in one call."""
    explorer = ExplorerAgent()
    kb = {
        "english_knowledge": {
            "vocabulary": ["clarity", "rapport", "nuance", "concise"],
            "relations": [],
            "definitions": {},
        }
    }
    tasks = explorer.generate_batch_tasks(kb, count=15, current_goal="English Communication")
    assert len(tasks) == 15

    # Ensure all 15 tasks have distinct subjects
    subjects = [t.subject.lower() for t in tasks]
    assert len(set(subjects)) == 15

    # Ensure tasks are well-formed
    for t in tasks:
        assert isinstance(t, ResearchTask)
        assert len(t.hypothesis) > 10
        assert len(t.subject) > 1


def test_judge_evaluates_batch() -> None:
    """Verify that ReviewerJudge evaluates a batch of task findings concurrently."""
    judge = ReviewerJudge()
    explorer = ExplorerAgent()
    kb = {"english_knowledge": {"vocabulary": [], "relations": [], "definitions": {}}}
    tasks = explorer.generate_batch_tasks(kb, count=3, current_goal="Physics")

    batch_input = [(t, []) for t in tasks]
    results = judge.evaluate_batch(batch_input, kb)
    assert len(results) == 3
    for t, verdicts in results:
        assert isinstance(verdicts, list)


def test_swarm_parallel_batch_execution() -> None:
    """Verify that the swarm executes tasks concurrently across its worker pool."""
    async def run() -> None:
        swarm = ParallelResearchSwarm(concurrency=15)
        explorer = ExplorerAgent()
        kb = {"english_knowledge": {"vocabulary": [], "relations": [], "definitions": {}}}
        tasks = explorer.generate_batch_tasks(kb, count=3, current_goal="General Science")

        results = await swarm.execute_batch(tasks)
        assert len(results) == 3

        # Check that workers executed their assigned tasks
        for worker, bundle in results:
            assert isinstance(worker, SwarmWorkerStatus)
            assert bundle.task is not None
            assert worker.tasks_completed >= 1

        status = swarm.get_swarm_status()
        assert status["concurrency"] == 15
        assert status["total_tasks_executed"] == 3
        assert len(status["workers"]) == 15

    asyncio.run(run())
