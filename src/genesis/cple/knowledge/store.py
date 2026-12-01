"""Domain-Agnostic Knowledge Store for CPLE.

Supports arbitrary learning domains (English, Python, Physics, Biology, Math, etc.)
with structured concept definitions, relationships, rules, and examples.

Optimized with:
1. Fast WAL SQLite graph backend (`FastKnowledgeGraphStore`).
2. Automatic dense relationship induction (`DenseRelationInducer`).
3. Debounced disk synchronization to eliminate 3MB+ JSON serialization bottlenecks.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from pydantic import BaseModel, Field

from ..pipeline.task import LearningTask
from .fast_store import FastKnowledgeGraphStore, global_fast_graph_store
from .relation_inducer import DenseRelationInducer, global_relation_inducer


class StoredConcept(BaseModel):
    """Complete, validated concept record in long-term memory."""

    name: str
    domain: str
    concept_type: str
    definition: str
    prerequisites: list[str] = Field(default_factory=list)
    relationships: list[dict[str, Any]] = Field(default_factory=list)
    rules: list[str] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list)
    confidence: float = 0.95
    created_at: float = Field(default_factory=time.time)


class DomainAgnosticKnowledgeStore:
    """Manages permanent structured knowledge across all learning domains."""

    def __init__(
        self,
        persistence_path: Path | None = None,
        graph_store: FastKnowledgeGraphStore | None = None,
        inducer: DenseRelationInducer | None = None,
        debounce_seconds: float = 5.0,
    ) -> None:
        self.persistence_path = persistence_path or Path("data/knowledge_base.json")
        self.graph_store = graph_store or global_fast_graph_store
        self.inducer = inducer or global_relation_inducer
        self.debounce_seconds = debounce_seconds
        self.last_sync_time: float = time.time()
        self.domains: dict[str, dict[str, StoredConcept]] = {}
        self._load()

    def store_task_result(self, task: LearningTask, force_sync: bool = False) -> StoredConcept:
        """Commit an accepted learning task into the appropriate domain memory with dense graph induction."""
        dom_key = task.domain.strip().lower()
        concept_key = task.concept.strip().lower()

        if dom_key not in self.domains:
            self.domains[dom_key] = {}

        defn = task.interpretation or f"{task.concept.title()} in {task.domain}."
        rels = [f.model_dump() for f in task.extracted_findings]

        # Induce dense relationships across multiple semantic dimensions
        induced = self.inducer.induce_relations(
            concept=task.concept,
            domain=task.domain,
            concept_type=task.concept_type,
            definition=defn,
            prerequisites=task.prerequisites,
        )

        # Merge extracted and induced relations
        seen = {(r.get("subject", "").lower(), r.get("predicate", "").lower(), (r.get("target") or r.get("object_val", "")).lower()) for r in rels}
        for ir in induced:
            key = (ir["subject"].lower(), ir["predicate"].lower(), ir["target"].lower())
            if key not in seen:
                seen.add(key)
                rels.append(ir)

        rules = [f.object_val for f in task.extracted_findings if f.is_rule]
        examples = [f.object_val for f in task.extracted_findings if f.is_example]

        concept = StoredConcept(
            name=task.concept,
            domain=task.domain,
            concept_type=task.concept_type,
            definition=defn,
            prerequisites=task.prerequisites,
            relationships=rels,
            rules=rules,
            examples=examples,
            created_at=task.completed_at or time.time(),
        )

        self.domains[dom_key][concept_key] = concept

        # Commit to fast SQLite graph store with sub-millisecond WAL indexing
        self.graph_store.store_concept(
            name=task.concept,
            domain=task.domain,
            concept_type=task.concept_type,
            definition=defn,
        )
        self.graph_store.store_relations_batch(rels, domain=task.domain)

        # Debounced sync: avoids freezing I/O on rapid parallel writes
        now = time.time()
        if force_sync or (now - self.last_sync_time >= self.debounce_seconds):
            self.sync_to_disk()
            self.last_sync_time = now

        return concept

    def get_concept(self, domain: str, concept: str) -> StoredConcept | None:
        """Retrieve a specific concept from memory."""
        dom_key = domain.strip().lower()
        concept_key = concept.strip().lower()
        return self.domains.get(dom_key, {}).get(concept_key)

    def get_all_concepts_in_domain(self, domain: str) -> list[StoredConcept]:
        """List all concepts for a domain."""
        dom_key = domain.strip().lower()
        return list(self.domains.get(dom_key, {}).values())

    def get_summary(self) -> dict[str, Any]:
        """Telemetry summary of stored knowledge across all domains."""
        summary = {}
        total = 0
        for dom, concepts in self.domains.items():
            count = len(concepts)
            summary[dom] = count
            total += count

        graph_summary = self.graph_store.get_summary()

        return {
            "total_concepts": total,
            "domains_count": len(self.domains),
            "breakdown": summary,
            "graph_edges_indexed": graph_summary.get("total_relations", 0),
            "storage_backend": "SQLite-WAL + Debounced JSON",
        }

    def sync_to_disk(self) -> None:
        """Persist to disk, maintaining backwards compatibility with existing knowledge_base.json."""
        try:
            self.persistence_path.parent.mkdir(parents=True, exist_ok=True)
            existing_data = {}
            if self.persistence_path.exists():
                with open(self.persistence_path, "r", encoding="utf-8") as f:
                    existing_data = json.load(f)

            # Store domain concepts under cple_domains
            cple_data = existing_data.get("cple_domains", {})
            for dom, concepts in self.domains.items():
                if dom not in cple_data:
                    cple_data[dom] = {}
                for name, c in concepts.items():
                    cple_data[dom][name] = c.model_dump()

            existing_data["cple_domains"] = cple_data

            # Also sync english concepts to english_knowledge for full backwards compatibility
            if "english communication" in self.domains or "english" in self.domains:
                eng_dom = self.domains.get("english communication", {}) or self.domains.get("english", {})
                eng_kb = existing_data.setdefault("english_knowledge", {})
                eng_vocab = set(eng_kb.get("vocabulary", []))
                eng_defs = eng_kb.setdefault("definitions", {})
                eng_rels = eng_kb.setdefault("relations", [])

                for c_name, concept in eng_dom.items():
                    eng_vocab.add(c_name)
                    eng_defs[c_name] = concept.definition
                    for r in concept.relationships:
                        eng_rels.append({
                            "subject": r.get("subject", c_name),
                            "predicate": r.get("predicate", "is_a"),
                            "object_val": r.get("object_val") or r.get("target", ""),
                        })

                eng_kb["vocabulary"] = sorted(list(eng_vocab))

            with open(self.persistence_path, "w", encoding="utf-8") as f:
                json.dump(existing_data, f, indent=2)
            self.last_sync_time = time.time()
        except Exception:
            pass

    def _load(self) -> None:
        """Load from disk on startup."""
        if not self.persistence_path.exists():
            return
        try:
            with open(self.persistence_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                cple_data = data.get("cple_domains", {})
                for dom, concepts in cple_data.items():
                    self.domains[dom] = {}
                    for c_name, c_dict in concepts.items():
                        self.domains[dom][c_name] = StoredConcept(**c_dict)
        except Exception:
            pass


global_knowledge_store = DomainAgnosticKnowledgeStore()
