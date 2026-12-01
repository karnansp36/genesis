"""Unified Memory Coordinator for Genesis (Section 5.4 & Priority 3).

Provides a centralized, standardized interface uniting Working Memory, Episodic Ledger,
Semantic Memory, Procedural Memory, and Meta/Epistemic Memory.
Ensures every knowledge record carries full provenance, uncertainty calibration,
relational structure, and version history.
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Callable

from pydantic import BaseModel, Field

from genesis.memory.working import WorkingMemory
from genesis.memory.semantic import SemanticMemory
from genesis.memory.procedural import ProceduralMemory, ExecutablePrimitive, PrimitiveContract
from genesis.memory.meta import MetaMemory
from genesis.memory.epistemic import EpistemicTracker
from genesis.memory.ledger import EpisodicLedger, EventType
from genesis.cple.knowledge.fast_store import FastKnowledgeGraphStore, global_fast_graph_store


class KnowledgeRecord(BaseModel):
    """Standardized unified memory record specification (plan.md Section 5.4)."""

    record_id: str
    concept_or_skill: str
    category: str = "concept"  # concept, skill, fact, hypothesis, observation
    source: str = "autonomous_learning"
    evidence: str = ""
    confidence: float = 0.95
    uncertainty: float = 0.05
    relationships: list[dict[str, str]] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    validation_status: str = "empirically_verified"  # unvalidated, hypothesized, empirically_verified, refuted
    counterexamples: list[str] = Field(default_factory=list)
    version: int = 1
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    provenance_history: list[dict[str, Any]] = Field(default_factory=list)


class UnifiedMemoryCoordinator:
    """Central coordinator for all 5 cognitive memory systems in Genesis."""

    def __init__(
        self,
        persistence_dir: Path | str = "data/genesis_memory",
        fast_store: FastKnowledgeGraphStore | None = None,
    ) -> None:
        self.persistence_dir = Path(persistence_dir)
        self.persistence_dir.mkdir(parents=True, exist_ok=True)
        self.records_file = self.persistence_dir / "unified_knowledge_records.json"
        self.db_path = self.persistence_dir / "unified_records.db"
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._init_sqlite()

        # The 5 cognitive memory stores
        self.working = WorkingMemory(capacity=30)
        self.episodic = EpisodicLedger(self.persistence_dir / "episodic_ledger.jsonl")
        self.semantic = SemanticMemory()
        self.procedural = ProceduralMemory(preload_core_primitives=True)
        self.meta = MetaMemory()
        self.epistemic = EpistemicTracker()
        self.fast_store = fast_store or global_fast_graph_store

        # Master record registry
        self._records: dict[str, KnowledgeRecord] = {}
        self.load_all()

    def _init_sqlite(self) -> None:
        """Initialize SQLite WAL table and indices for fast, non-blocking ACID records."""
        cur = self._conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute("PRAGMA synchronous=NORMAL;")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS unified_records (
                record_id TEXT PRIMARY KEY,
                concept_or_skill TEXT NOT NULL,
                category TEXT NOT NULL,
                source TEXT NOT NULL,
                confidence REAL NOT NULL,
                uncertainty REAL NOT NULL,
                validation_status TEXT NOT NULL,
                version INTEGER NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                record_json TEXT NOT NULL
            );
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_rec_concept ON unified_records (concept_or_skill);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_rec_category ON unified_records (category);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_rec_confidence ON unified_records (confidence);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_rec_status ON unified_records (validation_status);")
        self._conn.commit()

    def commit_knowledge(
        self,
        concept_or_skill: str,
        category: str = "concept",
        source: str = "continuous_cycle",
        evidence: str = "",
        confidence: float = 0.95,
        relationships: list[dict[str, str]] | None = None,
        dependencies: list[str] | None = None,
        validation_status: str = "empirically_verified",
        counterexamples: list[str] | None = None,
    ) -> KnowledgeRecord:
        """Atomically commit a verified piece of knowledge across all memory layers."""
        c_clean = concept_or_skill.strip().lower()
        now_ts = time.time()
        record_id = f"rec_{c_clean.replace(' ', '_')}"

        existing = self._records.get(record_id)
        ver = (existing.version + 1) if existing else 1
        history = list(existing.provenance_history) if existing else []
        history.append({
            "version": ver,
            "timestamp": now_ts,
            "source": source,
            "evidence": evidence,
            "confidence": confidence,
            "status": validation_status,
        })

        rec = KnowledgeRecord(
            record_id=record_id,
            concept_or_skill=c_clean,
            category=category,
            source=source,
            evidence=evidence,
            confidence=confidence,
            uncertainty=round(1.0 - confidence, 3),
            relationships=relationships or [],
            dependencies=dependencies or [],
            validation_status=validation_status,
            counterexamples=counterexamples or [],
            version=ver,
            created_at=existing.created_at if existing else now_ts,
            updated_at=now_ts,
            provenance_history=history,
        )
        self._records[record_id] = rec

        # Atomic SQLite write
        try:
            cur = self._conn.cursor()
            cur.execute("""
                INSERT OR REPLACE INTO unified_records 
                (record_id, concept_or_skill, category, source, confidence, uncertainty, validation_status, version, created_at, updated_at, record_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                rec.record_id,
                rec.concept_or_skill,
                rec.category,
                rec.source,
                rec.confidence,
                rec.uncertainty,
                rec.validation_status,
                rec.version,
                rec.created_at,
                rec.updated_at,
                rec.model_dump_json(),
            ))
            self._conn.commit()
        except Exception:
            pass

        # 1. Update Epistemic Tracker
        obs_rec = self.epistemic.record_observation(
            subject=c_clean,
            predicate="is_a" if category == "concept" else "implements_skill",
            target=category,
            source=source,
            raw_evidence=evidence,
        )
        if validation_status == "empirically_verified":
            self.epistemic.promote_to_validated_knowledge(
                obs_rec.record_id,
                experimental_outcome={"source": source, "confidence": confidence},
            )

        # 2. Update Semantic Memory & Fast Graph Store
        if relationships:
            for r in relationships:
                subj = r.get("subject", c_clean)
                pred = r.get("predicate", "related_to")
                obj = r.get("object", r.get("target", r.get("object_val", "")))
                if subj and obj:
                    try:
                        self.semantic.assert_relation(
                            subject=subj,
                            predicate=pred,
                            target=obj,
                            confidence=confidence,
                            provenance={"source": source},
                        )
                    except Exception:
                        pass
                    self.fast_store.store_relation(subj, pred, obj, confidence=confidence)

        # 3. Update Episodic Ledger
        self.episodic.append(
            event_type=EventType.CONSOLIDATION,
            payload={
                "record_id": record_id,
                "concept": c_clean,
                "version": ver,
                "source": source,
                "validation_status": validation_status,
            },
            actor="unified_memory",
        )

        # 4. Working Memory tracking
        self.working.store(
            key=f"committed_{category}_{c_clean}",
            value=f"Committed {category} '{c_clean}' v{ver}",
            priority=confidence,
        )

        self.persist_all()
        return rec

    def record_experience(
        self,
        event_type: str,
        payload: dict[str, Any],
        actor: str = "cognitive_system",
    ) -> str:
        """Record an episodic experience with hash-chain integrity."""
        # Map string to EventType enum if possible
        et = EventType.OBSERVATION
        for candidate in EventType:
            if candidate.value == event_type or candidate.name.lower() == event_type.lower():
                et = candidate
                break

        event = self.episodic.append(
            event_type=et,
            payload=payload,
            actor=actor,
        )
        self.working.add(f"Experience: {et.value} by {actor}", priority=0.8)
        return event.event_id

    def register_skill(
        self,
        name: str,
        executable: Callable[..., Any],
        contract: PrimitiveContract,
        description: str = "",
        dependencies: list[str] | None = None,
    ) -> None:
        """Register an executable procedural skill with strict contract verification."""
        prim = ExecutablePrimitive(
            name=name,
            executable=executable,
            contract=contract,
            description=description,
        )
        self.procedural.register(prim)
        self.commit_knowledge(
            concept_or_skill=name,
            category="skill",
            source="procedural_registration",
            evidence=f"Contract verification: {contract.input_types} -> {contract.output_type}",
            dependencies=dependencies or [],
            validation_status="empirically_verified",
        )

    def retrieve(self, query: str, top_k: int = 5) -> list[KnowledgeRecord]:
        """Retrieve most relevant knowledge records matching query tokens."""
        q_clean = query.lower().strip()
        tokens = set(q_clean.split())
        scored: list[tuple[float, KnowledgeRecord]] = []

        for rec in self._records.values():
            score = 0.0
            rec_text = f"{rec.concept_or_skill} {rec.evidence}".lower()
            if q_clean in rec.concept_or_skill:
                score += 3.0
            if any(t in rec.concept_or_skill for t in tokens):
                score += 1.5
            if any(t in rec_text for t in tokens):
                score += 0.5
            score *= rec.confidence

            if score > 0.0:
                scored.append((score, rec))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in scored[:top_k]]

    def get_knowledge_record(self, concept_or_skill: str) -> KnowledgeRecord | None:
        """Look up record by canonical identifier."""
        rec_id = f"rec_{concept_or_skill.strip().lower().replace(' ', '_')}"
        return self._records.get(rec_id)

    get_record = get_knowledge_record

    def get_active_context(self) -> dict[str, Any]:
        """Return the current working memory state, recent focus, and active hypotheses."""
        return {
            "working_memory_load": self.working.current_load,
            "active_goal": self.working.active_goal,
            "total_knowledge_records": len(self._records),
            "epistemic_summary": self.epistemic.get_epistemic_summary(),
        }

    def verify_integrity(self) -> bool:
        """Verify hash-chain integrity of the episodic ledger."""
        return self.episodic.verify_integrity()

    def persist_all(self) -> None:
        """Persist unified knowledge records to disk."""
        data = {k: v.model_dump() for k, v in self._records.items()}
        with open(self.records_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    save_all = persist_all

    def load_all(self) -> None:
        """Restore unified records from SQLite WAL database, with JSON migration fallback."""
        try:
            cur = self._conn.cursor()
            cur.execute("SELECT record_json FROM unified_records;")
            rows = cur.fetchall()
            for (r_json,) in rows:
                rec = KnowledgeRecord.model_validate_json(r_json)
                self._records[rec.record_id] = rec
        except Exception:
            pass

        # If SQLite had no records but JSON file exists, migrate JSON into SQLite
        if not self._records and self.records_file.exists():
            try:
                with open(self.records_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    cur = self._conn.cursor()
                    for k, v in data.items():
                        rec = KnowledgeRecord.model_validate(v)
                        self._records[k] = rec
                        cur.execute("""
                            INSERT OR REPLACE INTO unified_records 
                            (record_id, concept_or_skill, category, source, confidence, uncertainty, validation_status, version, created_at, updated_at, record_json)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """, (
                            rec.record_id,
                            rec.concept_or_skill,
                            rec.category,
                            rec.source,
                            rec.confidence,
                            rec.uncertainty,
                            rec.validation_status,
                            rec.version,
                            rec.created_at,
                            rec.updated_at,
                            rec.model_dump_json(),
                        ))
                    self._conn.commit()
            except Exception:
                pass

    def commit_linguistic_unit(
        self,
        word: str,
        primary_role: str,
        frequency: int,
        morphological_variants: list[str] | None = None,
        contexts: list[str] | None = None,
    ) -> KnowledgeRecord:
        """Store discovered word and its syntactic role in semantic memory with provenance."""
        evidence_str = f"Observed {frequency} times; primary syntactic role: {primary_role}"
        if contexts:
            evidence_str += f"; contexts: {', '.join(contexts[:3])}"

        rels: list[dict[str, str]] = [{"predicate": "has_role", "target": primary_role}]
        if morphological_variants:
            for v in morphological_variants:
                rels.append({"predicate": "morphological_variant", "target": v})

        return self.commit_knowledge(
            concept_or_skill=f"lex_{word.lower().strip()}",
            category="linguistic_unit",
            source="vocabulary_induction",
            evidence=evidence_str,
            confidence=min(0.95, 0.5 + (frequency * 0.05)),
            relationships=rels,
            validation_status="hypothesized" if frequency < 3 else "empirically_verified",
        )

    def commit_grammar_hypothesis(
        self,
        pattern_id: str,
        template: str,
        support_count: int,
        examples: list[str],
    ) -> KnowledgeRecord:
        """Store discovered grammatical pattern in unified memory with evidence."""
        return self.commit_knowledge(
            concept_or_skill=f"grammar_{pattern_id.lower()}",
            category="grammar_hypothesis",
            source="grammar_induction",
            evidence=f"Induced pattern '{template}' supported by {support_count} examples: {'; '.join(examples[:2])}",
            confidence=min(0.95, 0.6 + (support_count * 0.05)),
            validation_status="hypothesized" if support_count < 2 else "empirically_verified",
            dependencies=examples[:3],
        )

    def get_linguistic_units(self) -> list[KnowledgeRecord]:
        """Retrieve all learned lexical units."""
        return [r for r in self._records.values() if r.category == "linguistic_unit"]

    def get_grammar_hypotheses(self) -> list[KnowledgeRecord]:
        """Retrieve all learned grammar patterns."""
        return [r for r in self._records.values() if r.category == "grammar_hypothesis"]



# Global singleton instance
global_unified_memory = UnifiedMemoryCoordinator()
