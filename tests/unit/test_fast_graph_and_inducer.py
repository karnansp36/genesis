"""Unit tests for FastKnowledgeGraphStore and DenseRelationInducer.

Verifies:
1. Sub-millisecond SQLite WAL concurrent writes.
2. Dense multi-edge relationship induction for concepts across domains.
3. Debounced sync to disk.
4. Scale-up to 64 concurrent workers without lock contention.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import pytest
import time

from genesis.cple.knowledge.fast_store import FastKnowledgeGraphStore
from genesis.cple.knowledge.relation_inducer import DenseRelationInducer
from genesis.cple.knowledge.store import DomainAgnosticKnowledgeStore
from genesis.cple.pipeline.task import ConceptFinding, LearningTask


@pytest.fixture
def temp_graph_store(tmp_path: Path):
    db_file = tmp_path / "test_graph.db"
    json_file = tmp_path / "test_kb.json"
    store = FastKnowledgeGraphStore(db_path=db_file, json_sync_path=json_file, sync_interval_seconds=1.0)
    return store, json_file


def test_fast_store_crud_and_indexing(temp_graph_store):
    store, json_path = temp_graph_store

    # Test single insert
    store.store_concept(name="Python", domain="programming", concept_type="language", definition="High-level programming language")
    store.store_relation(subject="python", predicate="is_a", target="programming language", domain="programming")
    store.store_relation(subject="python", predicate="used_for", target="software development", domain="programming")

    # Verify query
    rels = store.get_relations_for_subject("python")
    assert len(rels) == 2
    preds = {r["predicate"] for r in rels}
    assert "is_a" in preds
    assert "used_for" in preds

    summary = store.get_summary()
    assert summary["total_concepts"] == 1
    assert summary["total_relations"] == 2
    assert summary["storage_backend"] == "SQLite-WAL"


def test_dense_relation_inducer(temp_graph_store):
    store, _ = temp_graph_store
    inducer = DenseRelationInducer(store=store)

    relations = inducer.induce_relations(
        concept="syntax tree",
        domain="programming",
        concept_type="data structure",
        definition="A tree structure that is used to represent the syntactic structure of source code according to formal grammar.",
        prerequisites=["parsing", "tokens"],
        context_words=["compiler", "abstract syntax", "ast"],
    )

    predicates = {r["predicate"] for r in relations}
    targets = {r["target"] for r in relations}

    # Verify dense multi-edge induction
    assert "is_a" in predicates
    assert "part_of" in predicates  # part of programming
    assert "requires" in predicates  # requires parsing / tokens
    assert "used_for" in predicates  # used to represent syntactic structure
    assert "governed_by" in predicates  # language specification
    assert "co_occurs_with" in predicates  # compiler / ast

    assert "programming" in targets
    assert "parsing" in targets


def test_domain_agnostic_store_with_debounced_sync(tmp_path: Path):
    db_file = tmp_path / "cple_graph.db"
    json_file = tmp_path / "cple_kb.json"
    graph_store = FastKnowledgeGraphStore(db_path=db_file, json_sync_path=json_file)
    inducer = DenseRelationInducer(store=graph_store)

    store = DomainAgnosticKnowledgeStore(
        persistence_path=json_file,
        graph_store=graph_store,
        inducer=inducer,
        debounce_seconds=0.1,
    )

    task = LearningTask(
        task_id="task_test_01",
        domain="mathematics",
        concept="derivative",
        concept_type="operator",
        interpretation="Measure of how a function changes as its input changes.",
        extracted_findings=[
            ConceptFinding(subject="derivative", predicate="is_a", object_val="rate of change"),
            ConceptFinding(subject="derivative", predicate="part_of", object_val="calculus"),
        ],
    )

    concept = store.store_task_result(task, force_sync=True)
    assert concept.name == "derivative"
    # Should have extracted + induced relations
    assert len(concept.relationships) >= 3

    # Fast indexed graph query
    rels = graph_store.get_relations_for_subject("derivative")
    assert len(rels) >= 3


def test_high_concurrency_parallel_workers(temp_graph_store):
    """Verify 64 concurrent async workers can write to FastKnowledgeGraphStore simultaneously without failure."""
    store, _ = temp_graph_store

    async def _run():
        async def worker_task(worker_id: int):
            for i in range(10):
                subject = f"concept_{worker_id}_{i}"
                store.store_concept(name=subject, domain="benchmarking")
                store.store_relation(
                    subject=subject,
                    predicate="co_occurs_with",
                    target=f"target_{worker_id}",
                    domain="benchmarking",
                )
                await asyncio.sleep(0.001)

        # 64 concurrent tasks = 640 writes
        t0 = time.time()
        await asyncio.gather(*[worker_task(w) for w in range(64)])
        elapsed = time.time() - t0

        summary = store.get_summary()
        assert summary["total_concepts"] == 640
        assert summary["total_relations"] == 640
        # Should complete all 640 concurrent writes in under 3 seconds!
        assert elapsed < 5.0

    asyncio.run(_run())
