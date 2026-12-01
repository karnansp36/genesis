"""Unit tests for Continuous Parallel Learning Engine (CPLE)."""

import asyncio
from genesis.cple.pipeline.task import LearningTask, TaskPriority
from genesis.cple.pipeline.queue import ContinuousTaskQueue
from genesis.cple.pipeline.cache import ContentCache
from genesis.cple.discovery.topic_discovery import UniversalTopicDiscoverer
from genesis.cple.knowledge.store import DomainAgnosticKnowledgeStore
from genesis.cple.intelligence.controller import CentralIntelligenceController


class TestCPLEQueue:
    def test_priority_ordering(self):
        async def _run():
            queue = ContinuousTaskQueue()
            t_low = LearningTask(domain="English", concept="detail", priority=TaskPriority.LOW_DETAIL)
            t_crit = LearningTask(domain="English", concept="syntax", priority=TaskPriority.CRITICAL_PREREQUISITE)
            t_norm = LearningTask(domain="English", concept="speech", priority=TaskPriority.NORMAL_CONCEPT)

            await queue.put(t_low)
            await queue.put(t_crit)
            await queue.put(t_norm)

            first = await queue.get()
            second = await queue.get()
            third = await queue.get()

            assert first.concept == "syntax"
            assert second.concept == "speech"
            assert third.concept == "detail"

        asyncio.run(_run())

    def test_deduplication(self):
        async def _run():
            queue = ContinuousTaskQueue()
            t1 = LearningTask(domain="Python", concept="functions")
            t2 = LearningTask(domain="Python", concept="functions")

            added1 = await queue.put(t1)
            added2 = await queue.put(t2)

            assert added1 is True
            assert added2 is False
            assert queue.size() == 1
            assert queue.telemetry()["total_deduplicated"] == 1

        asyncio.run(_run())


class TestCPLECache:
    def test_cache_hit_and_lru(self, tmp_path):
        cache = ContentCache(max_entries=3, disk_path=tmp_path / "cache.json")
        cache.put("wiki", "python", {"text": "A programming language."})
        cache.put("wiki", "java", {"text": "A compiled language."})

        hit = cache.get("wiki", "python")
        assert hit is not None
        assert "programming language" in hit["text"]

        miss = cache.get("wiki", "c++")
        assert miss is None

        stats = cache.stats()
        assert stats["hits"] == 1
        assert stats["misses"] == 1


class TestUniversalDiscovery:
    def test_domain_agnostic_discovery(self):
        discoverer = UniversalTopicDiscoverer()

        # 1. English
        eng_tasks = discoverer.discover_tasks("English Communication")
        assert len(eng_tasks) >= 10
        assert any("syntax" in t.concept for t in eng_tasks)

        # 2. Python
        py_tasks = discoverer.discover_tasks("Python Programming")
        assert len(py_tasks) >= 8
        assert any("function" in t.concept or "variables" in t.concept for t in py_tasks)

        # 3. Physics
        phys_tasks = discoverer.discover_tasks("Classical Physics")
        assert len(phys_tasks) >= 5
        assert any("mechanics" in t.concept or "energy" in t.concept for t in phys_tasks)

    def test_subconcept_discovery_from_text(self):
        discoverer = UniversalTopicDiscoverer()
        text = "In computer science, Recursion is defined as a method of solving problems. A Call Stack is a memory structure."
        subtasks = discoverer.discover_subconcepts_from_text(
            domain="Computer Science",
            parent_concept="algorithms",
            text=text,
            existing_concepts=set(),
        )
        assert len(subtasks) >= 1
        assert any(t.concept in ["recursion", "call stack"] for t in subtasks)


class TestDomainAgnosticKnowledgeStore:
    def test_multi_domain_storage(self, tmp_path):
        store = DomainAgnosticKnowledgeStore(persistence_path=tmp_path / "kb.json")

        task_eng = LearningTask(domain="English", concept="active listening", interpretation="Engaged listening.")
        task_py = LearningTask(domain="Python", concept="generator", interpretation="Yield-based iterator.")

        store.store_task_result(task_eng)
        store.store_task_result(task_py)

        eng_concepts = store.get_all_concepts_in_domain("English")
        py_concepts = store.get_all_concepts_in_domain("Python")

        assert len(eng_concepts) == 1
        assert len(py_concepts) == 1
        assert eng_concepts[0].name == "active listening"
        assert py_concepts[0].name == "generator"

        summary = store.get_summary()
        assert summary["total_concepts"] == 2
        assert summary["domains_count"] == 2


class TestCPLEController:
    def test_controller_initialization_and_status(self, tmp_path):
        async def _run():
            from genesis.memory.dual_memory import DualMemorySystem
            memory = DualMemorySystem(persistence_dir=tmp_path / "genesis")
            store = DomainAgnosticKnowledgeStore(persistence_path=tmp_path / "kb.json")
            controller = CentralIntelligenceController(concurrency=3, store=store, memory=memory)

            controller.set_goal("Python Programming")
            assert controller.queue.size() > 0

            status = controller.get_status()
            assert status.active_goal == "Python Programming"
            assert status.queue_depth > 0

        asyncio.run(_run())
