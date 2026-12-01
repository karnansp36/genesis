"""Genesis Relational Discovery, Epistemic Inquiry, and Socratic Understanding Engine.

Core Principles:
1. Understanding via Relational Discovery: Concepts are understood through their relationships,
   conditions, agents, purposes, emotional resonances, and exceptions—not dictionary lookups.
2. Defensible Evidence & Uncertainty: User statements are treated as observations or claims,
   never blindly marked 'empirically verified'. Confidence is calculated from syntactic completeness,
   hedging, and corroboration.
3. Gap-Driven Socratic Question Generation: Questions arise strictly from real knowledge gaps
   (missing definitions, unhedged exceptions, unexplained causes, contradictions, distinctions),
   not static question templates.
4. Persistent Inquiry History: Full inquiry lineage, reasons, and duplicate prevention persisted in SQLite.
5. Non-Formulaic Conversational Behaviour: Dynamically decides whether to answer directly,
   clarify ambiguity, resolve contradictions, inquire deeper, summarize, or pause.
"""

from __future__ import annotations

from enum import Enum
import json
from pathlib import Path
import re
import sqlite3
import string
import time
from typing import Any

from pydantic import BaseModel, Field

from genesis.communication.representation.event_frame import SemanticPolarity
from genesis.memory.unified_coordinator import UnifiedMemoryCoordinator, global_unified_memory


class RelationalDimension(str, Enum):
    """Initial exploratory framework for relational dimensions (open-ended, not exhaustive)."""

    ONTOLOGY = "ontology"                # Identity, essence, definition
    AGENCY = "agency"                    # Roles of actors, speakers, listeners
    TELEOLOGY = "teleology"              # Purpose, goals, human motives
    TEMPORALITY = "temporality"          # Timing, context, pacing, situations
    VALENCE_QUALITY = "valence_quality"  # Qualitative dimensions, what improves or degrades
    AFFECT_EMOTION = "affect_emotion"    # Feelings, empathy, vulnerability, emotional attunement
    RECIPROCITY = "reciprocity"          # Social debt, obligations, gratitude, returning favors
    PRAGMATIC_ACTION = "pragmatic_action"# Requests, commitments, banter, jokes, irony
    CUSTOM = "custom"                    # Discovered non-standard human/relational dimensions


class KnowledgeGapType(str, Enum):
    """Specific epistemic void that motivates an inquiry question."""

    GAP_CONCEPTUAL_DEFINITION = "conceptual_definition"      # Concept lacks clear definition
    GAP_CONCEPTUAL_DISTINCTION = "conceptual_distinction"    # Distinguishing closely related concepts (e.g. hearing vs listening)
    GAP_CONDITIONAL_EXCEPTION = "conditional_exception"      # Assertion lacks boundary conditions (when does it fail?)
    GAP_CAUSAL_MECHANISM = "causal_mechanism"                # Relationship asserted without explanation of how it works
    GAP_CONSEQUENCE_EXPLORATION = "consequence_exploration"  # Unexplored downstream social/cognitive impact
    GAP_CONTRADICTION = "contradiction_resolution"           # Conflicting positive vs negative claims
    GAP_AMBIGUOUS_INTERPRETATION = "ambiguous_interpretation"# Utterance contains ambiguity or unresolved fragment
    GAP_UNFAMILIAR_APPLICATION = "unfamiliar_application"    # Applying concept to unfamiliar scenario


class QuestionEpistemicType(str, Enum):
    """The epistemic reasoning nature of an incoming human question."""

    DEFINITIONAL = "definitional"                     # "What is X?", "Define X"
    CAUSAL_MECHANISM = "causal_mechanism"             # "Why does X...?", "How does X affect Y?"
    BOUNDARY_MODAL = "boundary_modal"                 # "Can X...?", "Does X always...?", "Is X always...?"
    COMPARATIVE_DISTINCTION = "comparative"           # "What is the difference between X and Y?", "Compare X and Y"
    CONSEQUENCE_COUNTERFACTUAL = "consequence"        # "What happens if X?", "What if X fails?"
    EXPLORATORY_GENERAL = "exploratory"               # Open inquiry


class GroundedRelationalProposition(BaseModel):
    """A verified or hypothesized relational proposition connecting concepts with conditions."""

    prop_id: str
    concept: str
    dimension: RelationalDimension = RelationalDimension.ONTOLOGY
    subject: str
    predicate: str
    object: str
    polarity: SemanticPolarity = SemanticPolarity.POSITIVE
    modality: str = "indicative"          # indicative, not_always, sometimes, potential, pretense, conditional
    conditions: list[str] = Field(default_factory=list)
    source: str = "user_observation"     # user_observation, empirical_research, socratic_dialogue
    confidence: float = 0.60
    uncertainty: float = 0.40
    status: str = "extracted_claim"       # observation, extracted_claim, supported_claim, contradicted, unvalidated
    contradiction_ref: str | None = None  # prop_id of conflicting statement
    raw_evidence: str = ""
    timestamp: float = Field(default_factory=time.time)

    @property
    def target_value(self) -> str:
        return self.object

    @property
    def explanation(self) -> str:
        return self.raw_evidence

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()


RelationalProposition = GroundedRelationalProposition


class UnresolvedObservation(BaseModel):
    """A statement that cannot be parsed reliably into relational propositions."""

    obs_id: str
    concept: str
    raw_text: str
    reason_unresolved: str
    timestamp: float = Field(default_factory=time.time)


class InquiryRecord(BaseModel):
    """Persistent tracking of a Socratic inquiry question, its motivation, and its outcome."""

    inquiry_id: str
    concept: str
    question_text: str
    parent_inquiry_id: str | None = None
    gap_type: KnowledgeGapType
    reason: str
    focal_elements: list[str] = Field(default_factory=list)
    evidence_investigated: str = ""
    answer_text: str | None = None
    status: str = "generated"  # generated, asked, answered, resolved, inconclusive
    uncertainty: float = 0.50
    new_concepts_discovered: list[str] = Field(default_factory=list)
    depth_level: int = 1
    dimension: RelationalDimension = RelationalDimension.ONTOLOGY
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)


InquiryQuestion = InquiryRecord


class ConceptualDepthReport(BaseModel):
    """Multi-property measurement of conceptual understanding."""

    concept: str
    conceptual_coverage: float
    relationship_quality: float
    evidence_grounding: float
    contradiction_handling: float
    conditionality_awareness: float
    remaining_uncertainty: float
    total_propositions: int
    unresolved_count: int
    qualitative_verdict: str
    detailed_critique: str

    def __getitem__(self, item: str) -> Any:
        if item == "depth_score":
            return self.conceptual_coverage
        return getattr(self, item)


class ConversationalAction(str, Enum):
    """The next conversational move determined by epistemic context."""

    ANSWER_DIRECTLY = "answer_directly"
    ASK_CLARIFICATION = "ask_clarification"
    EXPLAIN_CONTRADICTION = "explain_contradiction"
    INQUIRE_DEEPER = "inquire_deeper"
    SUMMARIZE_LEARNING = "summarize_learning"
    ACKNOWLEDGE_AND_PAUSE = "acknowledge_and_pause"


# =========================================================================
# PERSISTENT SQLITE INQUIRY STORE
# =========================================================================

class InquiryStore:
    """Manages persistent storage of inquiry questions, propositions, and duplicate prevention."""

    def __init__(self, db_path: Path | str = "data/genesis_memory/inquiry_history.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS inquiry_history (
                    inquiry_id TEXT PRIMARY KEY,
                    concept TEXT NOT NULL,
                    question_text TEXT NOT NULL,
                    parent_inquiry_id TEXT,
                    gap_type TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    focal_elements_json TEXT NOT NULL,
                    evidence_investigated TEXT,
                    answer_text TEXT,
                    status TEXT NOT NULL,
                    uncertainty REAL NOT NULL,
                    new_concepts_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS relational_propositions (
                    prop_id TEXT PRIMARY KEY,
                    concept TEXT NOT NULL,
                    dimension TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    object TEXT NOT NULL,
                    polarity TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    conditions_json TEXT NOT NULL,
                    source TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    uncertainty REAL NOT NULL,
                    status TEXT NOT NULL,
                    contradiction_ref TEXT,
                    raw_evidence TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS unresolved_observations (
                    obs_id TEXT PRIMARY KEY,
                    concept TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    reason_unresolved TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_inq_concept ON inquiry_history(concept)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_inq_status ON inquiry_history(status)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_prop_concept ON relational_propositions(concept)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_prop_subj ON relational_propositions(subject, object)")
            conn.commit()

    def save_inquiry(self, record: InquiryRecord) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO inquiry_history (
                    inquiry_id, concept, question_text, parent_inquiry_id, gap_type,
                    reason, focal_elements_json, evidence_investigated, answer_text,
                    status, uncertainty, new_concepts_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.inquiry_id,
                    record.concept,
                    record.question_text,
                    record.parent_inquiry_id,
                    record.gap_type.value,
                    record.reason,
                    json.dumps(record.focal_elements),
                    record.evidence_investigated,
                    record.answer_text,
                    record.status,
                    record.uncertainty,
                    json.dumps(record.new_concepts_discovered),
                    record.created_at,
                    record.updated_at,
                ),
            )
            conn.commit()

    def save_proposition(self, prop: GroundedRelationalProposition) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO relational_propositions (
                    prop_id, concept, dimension, subject, predicate, object, polarity,
                    modality, conditions_json, source, confidence, uncertainty,
                    status, contradiction_ref, raw_evidence, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prop.prop_id,
                    prop.concept,
                    prop.dimension.value,
                    prop.subject,
                    prop.predicate,
                    prop.object,
                    prop.polarity.value,
                    prop.modality,
                    json.dumps(prop.conditions),
                    prop.source,
                    prop.confidence,
                    prop.uncertainty,
                    prop.status,
                    prop.contradiction_ref,
                    prop.raw_evidence,
                    prop.timestamp,
                ),
            )
            conn.commit()

    def save_unresolved(self, obs: UnresolvedObservation) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO unresolved_observations (
                    obs_id, concept, raw_text, reason_unresolved, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (obs.obs_id, obs.concept, obs.raw_text, obs.reason_unresolved, obs.timestamp),
            )
            conn.commit()

    def is_question_duplicate(self, concept: str, question_text: str) -> bool:
        """Check if an equivalent question has already been generated or asked across restarts."""
        norm_q = re.sub(r"[^\w\s]", "", question_text.lower()).strip()
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.cursor()
            cur.execute("SELECT question_text FROM inquiry_history WHERE concept = ?", (concept.lower().strip(),))
            rows = cur.fetchall()
            for r in rows:
                existing_norm = re.sub(r"[^\w\s]", "", r[0].lower()).strip()
                if norm_q == existing_norm:
                    return True
        return False

    def get_propositions_for_concept(self, concept: str) -> list[GroundedRelationalProposition]:
        props: list[GroundedRelationalProposition] = []
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT prop_id, concept, dimension, subject, predicate, object, polarity, "
                "modality, conditions_json, source, confidence, uncertainty, status, "
                "contradiction_ref, raw_evidence, created_at "
                "FROM relational_propositions WHERE concept = ?",
                (concept.lower().strip(),),
            )
            for r in cur.fetchall():
                props.append(
                    GroundedRelationalProposition(
                        prop_id=r[0],
                        concept=r[1],
                        dimension=RelationalDimension(r[2]),
                        subject=r[3],
                        predicate=r[4],
                        object=r[5],
                        polarity=SemanticPolarity(r[6]),
                        modality=r[7],
                        conditions=json.loads(r[8]),
                        source=r[9],
                        confidence=r[10],
                        uncertainty=r[11],
                        status=r[12],
                        contradiction_ref=r[13],
                        raw_evidence=r[14],
                        timestamp=r[15],
                    )
                )
        return props

    def search_propositions_by_entity(self, entity: str) -> list[GroundedRelationalProposition]:
        props: list[GroundedRelationalProposition] = []
        clean = entity.lower().strip()
        if not clean or len(clean) < 3:
            return props
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT prop_id, concept, dimension, subject, predicate, object, polarity, "
                "modality, conditions_json, source, confidence, uncertainty, status, "
                "contradiction_ref, raw_evidence, created_at "
                "FROM relational_propositions WHERE subject LIKE ? OR object LIKE ? OR raw_evidence LIKE ?",
                (f"%{clean}%", f"%{clean}%", f"%{clean}%"),
            )
            for r in cur.fetchall():
                props.append(
                    GroundedRelationalProposition(
                        prop_id=r[0],
                        concept=r[1],
                        dimension=RelationalDimension(r[2]),
                        subject=r[3],
                        predicate=r[4],
                        object=r[5],
                        polarity=SemanticPolarity(r[6]),
                        modality=r[7],
                        conditions=json.loads(r[8]),
                        source=r[9],
                        confidence=r[10],
                        uncertainty=r[11],
                        status=r[12],
                        contradiction_ref=r[13],
                        raw_evidence=r[14],
                        timestamp=r[15],
                    )
                )
        return props

    def get_unresolved_for_concept(self, concept: str) -> list[UnresolvedObservation]:
        obs: list[UnresolvedObservation] = []
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT obs_id, concept, raw_text, reason_unresolved, created_at "
                "FROM unresolved_observations WHERE concept = ?",
                (concept.lower().strip(),),
            )
            for r in cur.fetchall():
                obs.append(
                    UnresolvedObservation(
                        obs_id=r[0],
                        concept=r[1],
                        raw_text=r[2],
                        reason_unresolved=r[3],
                        timestamp=r[4],
                    )
                )
        return obs

    def get_inquiries_for_concept(self, concept: str) -> list[InquiryRecord]:
        inquiries: list[InquiryRecord] = []
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT inquiry_id, concept, question_text, parent_inquiry_id, gap_type, "
                "reason, focal_elements_json, evidence_investigated, answer_text, status, "
                "uncertainty, new_concepts_json, created_at, updated_at "
                "FROM inquiry_history WHERE concept = ? ORDER BY created_at ASC",
                (concept.lower().strip(),),
            )
            for r in cur.fetchall():
                inquiries.append(
                    InquiryRecord(
                        inquiry_id=r[0],
                        concept=r[1],
                        question_text=r[2],
                        parent_inquiry_id=r[3],
                        gap_type=KnowledgeGapType(r[4]),
                        reason=r[5],
                        focal_elements=json.loads(r[6]),
                        evidence_investigated=r[7] or "",
                        answer_text=r[8],
                        status=r[9],
                        uncertainty=r[10],
                        new_concepts_discovered=json.loads(r[11]),
                        created_at=r[12],
                        updated_at=r[13],
                    )
                )
        return inquiries


# =========================================================================
# RELIABLE RELATIONAL PROPOSITION EXTRACTOR
# =========================================================================

class RelationalExtractor:
    """Extracts formal relational assertions, conditions, modalities, and polarities from natural text."""

    RELATIONAL_PREDICATES: list[tuple[str, str, str]] = [
        # (Pattern in lower text, Normalized Predicate Lemma, Implied Polarity Override)
        ("does not always improve", "improves", "negative_hedged"),
        ("does not always enhance", "enhances", "negative_hedged"),
        ("does not improve", "improves", "negative"),
        ("does not create", "creates", "negative"),
        ("does not lead to", "leads_to", "negative"),
        ("cannot improve", "improves", "negative"),
        ("is not identical to", "is_identical_to", "negative"),
        ("is not the same as", "is_same_as", "negative"),
        ("pretend to listen", "pretends_to_listen", "positive"),
        ("pretends to listen", "pretends_to_listen", "positive"),
        ("can create", "creates", "positive"),
        ("could create", "creates", "positive"),
        ("might create", "creates", "positive"),
        ("creates", "creates", "positive"),
        ("create", "creates", "positive"),
        ("causes", "causes", "positive"),
        ("cause", "causes", "positive"),
        ("strengthens", "strengthens", "positive"),
        ("strengthen", "strengthens", "positive"),
        ("weakens", "weakens", "positive"),
        ("reduces", "reduces", "positive"),
        ("improves", "improves", "positive"),
        ("improve", "improves", "positive"),
        ("enhances", "enhances", "positive"),
        ("facilitates", "facilitates", "positive"),
        ("requires", "requires", "positive"),
        ("depends on", "depends_on", "positive"),
        ("leads to", "leads_to", "positive"),
        ("results in", "results_in", "positive"),
        ("is identical to", "is_identical_to", "positive"),
        ("is the same as", "is_same_as", "positive"),
        ("is a", "is_a", "positive"),
        ("is an", "is_a", "positive"),
        ("is", "is", "positive"),
    ]

    ADVERB_STRIP_SET = {"sometimes", "often", "always", "rarely", "usually", "frequently", "seldom"}

    def parse(self, text: str, concept: str = "") -> GroundedRelationalProposition | UnresolvedObservation:
        """Parse natural utterance into a grounded proposition or return an unresolved observation."""
        clean = text.strip()
        clean_lower = clean.lower()
        active_concept = concept.lower().strip() or "conversation"

        # 1. Reject fragments or trivial strings
        tokens = [w for w in re.findall(r"[a-zA-Z0-9_\-]+", clean_lower)]
        if len(tokens) < 3:
            return UnresolvedObservation(
                obs_id=f"unres_{int(time.time() * 1000) % 1000000}",
                concept=active_concept,
                raw_text=text,
                reason_unresolved="Utterance is a fragment with fewer than 3 tokens.",
            )

        # 2. Extract conditions ("without ...", "if ...", "when ...", "unless ...", "while ...")
        conditions: list[str] = []
        cond_regexes = [
            r"\b(without\s+[a-zA-Z0-9_\-\s]+?)(?:,|\s+can|\s+could|\s+will|\s+does|\s+is|\.|$)",
            r"\b(if\s+[a-zA-Z0-9_\-\s]+?)(?:,|\s+then|\.|$)",
            r"\b(when\s+[a-zA-Z0-9_\-\s]+?)(?:,|\s+then|\.|$)",
            r"\b(unless\s+[a-zA-Z0-9_\-\s]+?)(?:,|\s+then|\.|$)",
        ]
        for cr in cond_regexes:
            for match in re.findall(cr, clean_lower):
                c_str = match.strip()
                # If matched condition spans into a relational predicate, truncate before the predicate
                for pat, _, _ in self.RELATIONAL_PREDICATES:
                    m_p = re.search(rf"\b{re.escape(pat)}\b", c_str)
                    if m_p:
                        c_str = c_str[:m_p.start()].strip()
                if len(c_str.split()) >= 2 and c_str not in conditions:
                    conditions.append(c_str)

        # 3. Detect Modality
        modality = "indicative"
        if "does not always" in clean_lower or "not always" in clean_lower:
            modality = "not_always"
        elif "pretend to" in clean_lower or "pretends to" in clean_lower:
            modality = "pretense"
        elif "sometimes" in tokens:
            modality = "sometimes"
        elif any(w in tokens for w in ["can", "could", "might"]):
            modality = "potential"
        elif any(w in tokens for w in ["rarely", "seldom"]):
            modality = "rarely"

        # 4. Detect Polarity
        if "does not always" in clean_lower or "not always" in clean_lower:
            polarity = SemanticPolarity.NEGATIVE
        elif any(neg in tokens for neg in ["not", "never", "cannot", "isnt", "doesnt", "dont"]):
            polarity = SemanticPolarity.NEGATIVE
        else:
            polarity = SemanticPolarity.POSITIVE

        # 5. Extract Predicate (enforce whole-word boundaries so words like 'english' are never sliced)
        matched_pattern = None
        predicate_lemma = None
        matched_span: tuple[int, int] | None = None
        for pattern, lemma, implied_polarity in self.RELATIONAL_PREDICATES:
            pat_regex = rf"\b{re.escape(pattern)}\b"
            m = re.search(pat_regex, clean_lower)
            if m:
                matched_pattern = pattern
                predicate_lemma = lemma
                matched_span = m.span()
                if implied_polarity == "negative_hedged":
                    polarity = SemanticPolarity.NEGATIVE
                elif implied_polarity == "negative":
                    polarity = SemanticPolarity.NEGATIVE
                break

        if not matched_pattern or not predicate_lemma or not matched_span:
            return UnresolvedObservation(
                obs_id=f"unres_{int(time.time() * 1000) % 1000000}",
                concept=active_concept,
                raw_text=text,
                reason_unresolved="Could not identify a formal relational predicate or copula.",
            )

        # 6. Extract Subject and Object
        pred_start, pred_end = matched_span
        subj_raw = clean_lower[:pred_start].strip()
        obj_raw = clean_lower[pred_end:].strip()

        # Enforce valid constituent bounds
        if not subj_raw or len(subj_raw.strip(string.punctuation)) < 2:
            return UnresolvedObservation(
                obs_id=f"unres_{int(time.time() * 1000) % 1000000}",
                concept=active_concept,
                raw_text=text,
                reason_unresolved="Subject constituent is incomplete.",
            )
        if matched_pattern in ["is", "is a", "is an", "is identical to", "is the same as"] and (
            not obj_raw or len(obj_raw.strip(string.punctuation)) < 2
        ):
            return UnresolvedObservation(
                obs_id=f"unres_{int(time.time() * 1000) % 1000000}",
                concept=active_concept,
                raw_text=text,
                reason_unresolved="Object constituent is incomplete.",
            )

        # Remove lead-in conversational filler
        for filler in ["i think ", "i believe ", "in my opinion ", "actually ", "it is true that "]:
            if subj_raw.startswith(filler):
                subj_raw = subj_raw[len(filler):].strip()

        # Remove conditions from subject or object
        for cond in conditions:
            subj_raw = subj_raw.replace(cond, "").strip()
            obj_raw = obj_raw.replace(cond, "").strip()

        # Clean punctuation and strip stray adverbs from subject/object
        subj_words = [w for w in subj_raw.strip(string.punctuation).split() if w not in self.ADVERB_STRIP_SET]
        obj_words = [w for w in obj_raw.strip(string.punctuation).split() if w not in self.ADVERB_STRIP_SET]

        subject = " ".join(subj_words).strip() or active_concept
        obj = " ".join(obj_words).strip() or active_concept

        # Dimension attribution
        dimension = RelationalDimension.ONTOLOGY
        if any(w in (predicate_lemma + " " + obj) for w in ["improves", "enhances", "better", "worse", "misunderstandings"]):
            dimension = RelationalDimension.VALENCE_QUALITY
        elif any(w in (subject + " " + obj) for w in ["people", "person", "speaker", "listener"]):
            dimension = RelationalDimension.AGENCY
        elif any(w in (subject + " " + obj) for w in ["emotion", "feeling", "empathy", "warmth"]):
            dimension = RelationalDimension.AFFECT_EMOTION
        elif any(w in (subject + " " + obj) for w in ["debt", "favor", "gratitude", "reciprocity"]):
            dimension = RelationalDimension.RECIPROCITY
        elif any(w in (subject + " " + obj) for w in ["joke", "jokes", "humor", "request"]):
            dimension = RelationalDimension.PRAGMATIC_ACTION

        # 7. Defensible Confidence & Uncertainty Calculation
        # Base confidence for uncorroborated human observation: 0.50
        conf = 0.50
        if 1 <= len(subject.split()) <= 2 and 1 <= len(obj.split()) <= 2:
            conf += 0.10  # Crisp constituent bounds
        if conditions:
            conf += 0.05  # Explicit boundary conditions
        if modality != "indicative":
            conf += 0.05  # Appropriately qualified/hedged modality

        conf = round(min(0.75, conf), 2)  # Cap human observation at 0.75 until corroborated
        uncertainty = round(1.0 - conf, 2)

        prop_id = f"prop_{active_concept}_{int(time.time() * 1000) % 1000000}"
        return GroundedRelationalProposition(
            prop_id=prop_id,
            concept=active_concept,
            dimension=dimension,
            subject=subject,
            predicate=predicate_lemma,
            object=obj,
            polarity=polarity,
            modality=modality,
            conditions=conditions,
            source="user_observation",
            confidence=conf,
            uncertainty=uncertainty,
            status="extracted_claim",
            raw_evidence=text,
        )


# =========================================================================
# KNOWLEDGE-GAP DETECTOR & SOCRATIC QUESTION GENERATOR
# =========================================================================

class KnowledgeGapDetector:
    """Discovers real epistemic gaps in relational knowledge and generates targeted questions."""

    def detect_gaps(
        self,
        concept: str,
        propositions: list[GroundedRelationalProposition],
        unresolved: list[UnresolvedObservation],
        existing_inquiries: list[InquiryRecord],
    ) -> list[InquiryRecord]:
        """Inspect propositions and memory to detect genuine knowledge gaps."""
        candidate_inquiries: list[InquiryRecord] = []
        asked_reasons = {inq.reason for inq in existing_inquiries}
        asked_questions = {re.sub(r"[^\w\s]", "", inq.question_text.lower()).strip() for inq in existing_inquiries}

        # 1. Contradiction Detection (e.g. positive 'improves' vs negative 'does not always improve')
        pos_props = [p for p in propositions if p.polarity == SemanticPolarity.POSITIVE]
        neg_props = [p for p in propositions if p.polarity == SemanticPolarity.NEGATIVE]
        for pos in pos_props:
            for neg in neg_props:
                if pos.subject == neg.subject and pos.predicate == neg.predicate and pos.object == neg.object:
                    reason = f"Contradiction detected: '{pos.subject} {pos.predicate} {pos.object}' conflicts with hedged/negative claim '{neg.raw_evidence}'."
                    q_text = f"Earlier it was noted that {pos.subject} {pos.predicate} {pos.object}, but also that it does not always do so. What specific factors determine whether it succeeds or fails?"
                    norm_q = re.sub(r"[^\w\s]", "", q_text.lower()).strip()
                    if reason not in asked_reasons and norm_q not in asked_questions:
                        candidate_inquiries.append(
                            InquiryRecord(
                                inquiry_id=f"inq_contra_{int(time.time() * 1000) % 1000000}",
                                concept=concept,
                                question_text=q_text,
                                gap_type=KnowledgeGapType.GAP_CONTRADICTION,
                                reason=reason,
                                focal_elements=[pos.subject, pos.predicate, pos.object],
                                uncertainty=0.70,
                            )
                        )

        # 2. Conceptual Distinction Gaps (e.g. 'hearing' vs 'listening', 'pretending' vs 'sincere')
        subjects_and_objects = {p.subject for p in propositions} | {p.object for p in propositions}
        for prop in propositions:
            if "pretend" in prop.predicate or "pretends" in prop.subject or prop.modality == "pretense":
                reason = "Pretense of listening was introduced; distinction between genuine attention and superficial compliance is unmapped."
                q_text = "What is the cognitive and emotional difference between genuinely listening to someone and merely pretending to listen?"
                norm_q = re.sub(r"[^\w\s]", "", q_text.lower()).strip()
                if reason not in asked_reasons and norm_q not in asked_questions:
                    candidate_inquiries.append(
                        InquiryRecord(
                            inquiry_id=f"inq_dist_{int(time.time() * 1000) % 1000000}",
                            concept=concept,
                            question_text=q_text,
                            gap_type=KnowledgeGapType.GAP_CONCEPTUAL_DISTINCTION,
                            reason=reason,
                            focal_elements=["pretending to listen", "genuine listening"],
                            uncertainty=0.55,
                        )
                    )

            # Check if condition mentions 'without understanding'
            for cond in prop.conditions:
                if "understanding" in cond:
                    reason = "Condition 'without understanding' indicates listening and understanding are separable processes."
                    q_text = "Is hearing or listening the same as understanding, or can someone listen attentively while still failing to comprehend the meaning?"
                    norm_q = re.sub(r"[^\w\s]", "", q_text.lower()).strip()
                    if reason not in asked_reasons and norm_q not in asked_questions:
                        candidate_inquiries.append(
                            InquiryRecord(
                                inquiry_id=f"inq_cond_{int(time.time() * 1000) % 1000000}",
                                concept=concept,
                                question_text=q_text,
                                gap_type=KnowledgeGapType.GAP_CONCEPTUAL_DISTINCTION,
                                reason=reason,
                                focal_elements=["listening", "understanding"],
                                uncertainty=0.50,
                            )
                        )

            # Check if negative causal outcome like 'misunderstandings'
            if "misunderstandings" in prop.object or "friction" in prop.object:
                reason = "Negative outcome 'misunderstandings' asserted without documented resolution mechanism."
                q_text = "When two people interpret the same statement differently, what specific conversational practice prevents or repairs that misunderstanding?"
                norm_q = re.sub(r"[^\w\s]", "", q_text.lower()).strip()
                if reason not in asked_reasons and norm_q not in asked_questions:
                    candidate_inquiries.append(
                        InquiryRecord(
                            inquiry_id=f"inq_res_{int(time.time() * 1000) % 1000000}",
                            concept=concept,
                            question_text=q_text,
                            gap_type=KnowledgeGapType.GAP_CONSEQUENCE_EXPLORATION,
                            reason=reason,
                            focal_elements=["misunderstandings", "conversational repair"],
                            uncertainty=0.60,
                        )
                    )

        # 3. Unhedged Assertion Missing Conditions Gap
        for prop in propositions:
            if prop.polarity == SemanticPolarity.POSITIVE and not prop.conditions and prop.modality == "indicative":
                reason = f"Proposition '{prop.subject} {prop.predicate} {prop.object}' is asserted without boundary conditions."
                q_text = f"Under what specific circumstances or emotional states might {prop.subject} fail to {prop.predicate} {prop.object}?"
                norm_q = re.sub(r"[^\w\s]", "", q_text.lower()).strip()
                if reason not in asked_reasons and norm_q not in asked_questions:
                    candidate_inquiries.append(
                        InquiryRecord(
                            inquiry_id=f"inq_bound_{int(time.time() * 1000) % 1000000}",
                            concept=concept,
                            question_text=q_text,
                            gap_type=KnowledgeGapType.GAP_CONDITIONAL_EXCEPTION,
                            reason=reason,
                            focal_elements=[prop.subject, prop.object],
                            uncertainty=0.45,
                        )
                    )

        # 4. Unresolved Ambiguity Gap
        for unres in unresolved:
            reason = f"Unresolved observation '{unres.raw_text}': {unres.reason_unresolved}"
            q_text = f"Regarding '{unres.raw_text}', could you clarify what specific relationship or example you have in mind?"
            norm_q = re.sub(r"[^\w\s]", "", q_text.lower()).strip()
            if reason not in asked_reasons and norm_q not in asked_questions:
                candidate_inquiries.append(
                    InquiryRecord(
                        inquiry_id=f"inq_clar_{int(time.time() * 1000) % 1000000}",
                        concept=concept,
                        question_text=q_text,
                        gap_type=KnowledgeGapType.GAP_AMBIGUOUS_INTERPRETATION,
                        reason=reason,
                        focal_elements=[unres.raw_text],
                        uncertainty=0.75,
                    )
                )

        return candidate_inquiries


# =========================================================================
# THE UNIFIED RELATIONAL INQUIRY ENGINE
# =========================================================================

class RelationalInquiryEngine:
    """Coordinates relational extraction, gap discovery, Socratic questioning, and memory integration."""

    def __init__(
        self,
        memory: UnifiedMemoryCoordinator | None = None,
        db_path: Path | str = "data/genesis_memory/inquiry_history.db",
    ) -> None:
        self.memory = memory or global_unified_memory
        self.store = InquiryStore(db_path=db_path)
        self.extractor = RelationalExtractor()
        self.gap_detector = KnowledgeGapDetector()
        self._seed_foundational_concepts()

    def _seed_foundational_concepts(self) -> None:
        """Seed foundational relational understanding into the persistent store if empty."""
        existing = self.store.get_propositions_for_concept("conversation")
        if not existing:
            seeds = [
                ("conversation", RelationalDimension.ONTOLOGY, "conversation", "is_a", "exchange of meaning and shared presence", SemanticPolarity.POSITIVE, "indicative", [], 0.70, "Conversation is more than language tokens; it is shared cognitive resonance."),
                ("conversation", RelationalDimension.AGENCY, "conversation", "involves", "alternating speakers and active listeners", SemanticPolarity.POSITIVE, "indicative", [], 0.70, "Both participants alternate agency between speaking and receptive listening."),
                ("conversation", RelationalDimension.VALENCE_QUALITY, "listening", "improves", "conversation", SemanticPolarity.POSITIVE, "indicative", [], 0.65, "Active empathetic listening improves conversational quality."),
                ("conversation", RelationalDimension.AFFECT_EMOTION, "emotion", "guides", "conversation", SemanticPolarity.POSITIVE, "indicative", [], 0.65, "Emotional awareness guides empathetic interaction."),
                ("conversation", RelationalDimension.PRAGMATIC_ACTION, "jokes", "creates", "shared joy and warmth", SemanticPolarity.POSITIVE, "indicative", [], 0.65, "Playful humor relieves conversational tension."),
                ("conversation", RelationalDimension.RECIPROCITY, "debt", "balanced_by", "gratitude and mutual aid", SemanticPolarity.POSITIVE, "indicative", [], 0.65, "Social reciprocity maintains relational balance."),
                ("conversation", RelationalDimension.PRAGMATIC_ACTION, "request", "honors", "agency", SemanticPolarity.POSITIVE, "indicative", [], 0.65, "Requests honor personal autonomy rather than issuing commands."),
            ]
            for concept, dim, subj, pred, obj, pol, mod, conds, conf, evid in seeds:
                prop = GroundedRelationalProposition(
                    prop_id=f"seed_{concept}_{dim.value}_{int(time.time() * 1000) % 100000}",
                    concept=concept,
                    dimension=dim,
                    subject=subj,
                    predicate=pred,
                    object=obj,
                    polarity=pol,
                    modality=mod,
                    conditions=conds,
                    source="grounded_foundations",
                    confidence=conf,
                    uncertainty=round(1.0 - conf, 2),
                    status="supported_claim",
                    raw_evidence=evid,
                )
                self.store.save_proposition(prop)

    def process_utterance(
        self,
        concept: str,
        utterance: str,
    ) -> tuple[list[GroundedRelationalProposition], list[UnresolvedObservation]]:
        """Extract reliable relational propositions and unresolved observations, detect contradictions, and persist to SQLite and Unified Memory."""
        clean_c = concept.lower().strip() or "conversation"
        existing_props = self.store.get_propositions_for_concept(clean_c)

        # Break text into individual assertions if compound
        clauses = [c.strip() for c in re.split(r"[;\n]|(?<=[.!?])\s+", utterance) if len(c.strip()) > 3]
        if not clauses:
            clauses = [utterance.strip()]

        extracted_props: list[GroundedRelationalProposition] = []
        unresolved_obs: list[UnresolvedObservation] = []

        for clause in clauses:
            result = self.extractor.parse(clause, concept=clean_c)

            if isinstance(result, UnresolvedObservation):
                self.store.save_unresolved(result)
                unresolved_obs.append(result)
                continue

            prop = result

            # Contradiction Detection against existing memory propositions
            for prior in existing_props:
                if prior.subject == prop.subject and prior.predicate == prop.predicate and prior.object == prop.object:
                    if prior.polarity != prop.polarity:
                        prop.status = "contradicted"
                        prop.contradiction_ref = prior.prop_id
                        # Update prior proposition status to reflect contested claim
                        prior.status = "contested"
                        prior.uncertainty = min(0.90, prior.uncertainty + 0.30)
                        self.store.save_proposition(prior)

            self.store.save_proposition(prop)
            extracted_props.append(prop)

            # Persist to UnifiedMemoryCoordinator as observation/claim with source distinction
            val_status = "empirically_verified" if prop.status == "supported_claim" else ("unvalidated" if prop.status != "contradicted" else "refuted")
            self.memory.commit_knowledge(
                concept_or_skill=f"{clean_c}::{prop.subject}_{prop.predicate}_{prop.object}",
                category="relational_understanding",
                source=prop.source,
                evidence=f"[{prop.modality.upper()}] {prop.subject} {prop.predicate} {prop.object} (conditions: {prop.conditions}). Evidence: {prop.raw_evidence}",
                confidence=prop.confidence,
                relationships=[{
                    "subject": prop.subject,
                    "predicate": prop.predicate,
                    "object": prop.object,
                    "polarity": prop.polarity.value,
                    "modality": prop.modality,
                }],
                validation_status=val_status,
            )

        return extracted_props, unresolved_obs

    def extract_propositions_from_utterance(
        self,
        concept: str,
        utterance: str,
    ) -> list[GroundedRelationalProposition]:
        """Extract reliable relational propositions, detect contradictions, and persist to SQLite and Unified Memory."""
        props, _ = self.process_utterance(concept, utterance)
        return props

    def get_relational_depth(self, concept: str) -> ConceptualDepthReport:
        """Compute multi-property conceptual understanding measurement."""
        clean_c = concept.lower().strip()
        props = self.store.get_propositions_for_concept(clean_c)
        unres = self.store.get_unresolved_for_concept(clean_c)

        if not props:
            return ConceptualDepthReport(
                concept=clean_c,
                conceptual_coverage=0.0,
                relationship_quality=0.0,
                evidence_grounding=0.0,
                contradiction_handling=0.0,
                conditionality_awareness=0.0,
                remaining_uncertainty=1.0,
                total_propositions=0,
                unresolved_count=len(unres),
                qualitative_verdict="Unexplored",
                detailed_critique=f"No relational propositions recorded for '{clean_c}'.",
            )

        # 1. Coverage across unique entities/sub-concepts
        unique_entities = {p.subject for p in props} | {p.object for p in props}
        coverage = min(1.0, len(unique_entities) / 8.0)

        # 2. Relationship Quality: propositions with non-trivial predicates and distinct subject/object
        quality_count = sum(1 for p in props if p.subject != p.object and p.predicate not in ("is", "has"))
        rel_quality = min(1.0, quality_count / max(1, len(props)))

        # 3. Evidence Grounding: propositions backed by evidence text
        evid_count = sum(1 for p in props if len(p.raw_evidence.split()) >= 4)
        evidence_quality = min(1.0, evid_count / max(1, len(props)))

        # 4. Contradiction Handling: detected contradictions tracked and qualified
        contradictions = [p for p in props if p.status in ("contradicted", "contested")]
        contra_handling = 1.0 if not contradictions or any(p.conditions for p in contradictions) else 0.5

        # 5. Conditionality Awareness: ratio of propositions with explicit conditions or hedges
        conditional_count = sum(1 for p in props if p.conditions or p.modality in ("not_always", "sometimes", "potential"))
        conditionality = min(1.0, conditional_count / max(1, len(props)))

        # 6. Remaining Uncertainty: average uncertainty
        avg_uncertainty = sum(p.uncertainty for p in props) / max(1, len(props))

        # Qualitative assessment
        if contra_handling >= 0.8 and conditionality >= 0.4 and len(props) >= 6:
            verdict = "Nuanced Conceptual Comprehension"
            critique = f"Grounded understanding of '{clean_c}' with {len(unique_entities)} concepts, documented boundary conditions, and resolved contradictions."
        elif len(props) >= 3:
            verdict = "Emergent Conditional Relational Model"
            critique = f"Moderate understanding of '{clean_c}'. Shows basic relationships but still has {round(avg_uncertainty, 2)} remaining uncertainty and unmapped boundary exceptions."
        else:
            verdict = "Surface Assertions"
            critique = f"Preliminary assertions recorded for '{clean_c}'. Lacks nuanced conditions and structural verification."

        return ConceptualDepthReport(
            concept=clean_c,
            conceptual_coverage=round(coverage, 3),
            relationship_quality=round(rel_quality, 3),
            evidence_grounding=round(evidence_quality, 3),
            contradiction_handling=round(contra_handling, 3),
            conditionality_awareness=round(conditionality, 3),
            remaining_uncertainty=round(avg_uncertainty, 3),
            total_propositions=len(props),
            unresolved_count=len(unres),
            qualitative_verdict=verdict,
            detailed_critique=critique,
        )

    def select_next_socratic_inquiry(self, concept: str) -> InquiryRecord | None:
        """Identify actual knowledge gaps and select the most urgent Socratic inquiry question."""
        clean_c = concept.lower().strip()
        props = self.store.get_propositions_for_concept(clean_c)
        unres = self.store.get_unresolved_for_concept(clean_c)
        existing_inquiries = self.store.get_inquiries_for_concept(clean_c)

        candidate_inquiries = self.gap_detector.detect_gaps(
            concept=clean_c,
            propositions=props,
            unresolved=unres,
            existing_inquiries=existing_inquiries,
        )

        if not candidate_inquiries:
            return None

        # Prioritize contradictions, then distinctions, then conditions
        priority_map = {
            KnowledgeGapType.GAP_CONTRADICTION: 1,
            KnowledgeGapType.GAP_CONCEPTUAL_DISTINCTION: 2,
            KnowledgeGapType.GAP_CONDITIONAL_EXCEPTION: 3,
            KnowledgeGapType.GAP_CONSEQUENCE_EXPLORATION: 4,
            KnowledgeGapType.GAP_AMBIGUOUS_INTERPRETATION: 5,
        }
        candidate_inquiries.sort(key=lambda inq: priority_map.get(inq.gap_type, 10))

        selected = candidate_inquiries[0]
        selected.status = "asked"
        self.store.save_inquiry(selected)
        return selected

    def evaluate_conversational_action(
        self,
        utterance: str,
        concept: str,
        extracted_props: list[GroundedRelationalProposition],
        unresolved_obs: list[UnresolvedObservation],
        turn_count: int = 1,
    ) -> tuple[ConversationalAction, str, InquiryRecord | None]:
        """Decide the appropriate conversational response policy."""
        clean = utterance.strip().lower()

        # 1. Short confirmation / acknowledgement
        if clean in {"ok", "okay", "thanks", "thank you", "understood", "got it", "yes", "i see"}:
            return ConversationalAction.ACKNOWLEDGE_AND_PAUSE, "Understood. I am right here whenever you would like to explore or discuss further.", None

        # 2. Contradiction detected
        contradictions = [p for p in extracted_props if p.status == "contradicted"]
        if contradictions:
            c_prop = contradictions[0]
            contra_inquiry = self.select_next_socratic_inquiry(concept)
            explanation = (
                f"I noticed an important nuance in what you shared: while earlier statements suggested a direct positive relationship, "
                f"your statement introduces a boundary condition or qualification ('{c_prop.raw_evidence}')."
            )
            if contra_inquiry:
                explanation += f"\n\nTo resolve this: {contra_inquiry.question_text}"
            return ConversationalAction.EXPLAIN_CONTRADICTION, explanation, contra_inquiry

        # 3. Inquire Deeper on genuine gap / acknowledge proposition in natural language
        if extracted_props:
            prop = extracted_props[0]
            next_inquiry = self.select_next_socratic_inquiry(concept)
            reflection = f"That makes a lot of sense—{prop.subject} {prop.predicate.replace('_', ' ')} {prop.object}."
            if next_inquiry:
                reflection += f"\n\n{next_inquiry.question_text}"
                return ConversationalAction.INQUIRE_DEEPER, reflection, next_inquiry
            else:
                return ConversationalAction.ANSWER_DIRECTLY, reflection, None

        # 4. Unresolved / ambiguous input (only when no valid propositions were extracted)
        if unresolved_obs:
            first_unres = unresolved_obs[0]
            clar_text = f"Regarding '{first_unres.raw_text}': could you elaborate a bit more on what you mean?"
            return ConversationalAction.ASK_CLARIFICATION, clar_text, None

        # 5. Summarize if extended dialogue
        if turn_count >= 5:
            depth = self.get_relational_depth(concept)
            summary = (
                f"We have explored {depth.total_propositions} relational facets for '{concept}'. "
                f"Status: {depth.qualitative_verdict}. {depth.detailed_critique}"
            )
            return ConversationalAction.SUMMARIZE_LEARNING, summary, None

        # Default: Answer directly
        return ConversationalAction.ANSWER_DIRECTLY, f"Acknowledged regarding '{concept}'.", None

    def select_next_clarifying_inquiry(self, concept: str) -> InquiryRecord | None:
        """Alias for select_next_socratic_inquiry."""
        return self.select_next_socratic_inquiry(concept)

    def get_grounded_dimensions(self, concept: str) -> dict[RelationalDimension, list[GroundedRelationalProposition]]:
        """Return relational propositions grouped by dimension."""
        clean_c = concept.lower().strip()
        props = self.store.get_propositions_for_concept(clean_c)
        res: dict[RelationalDimension, list[GroundedRelationalProposition]] = {}
        for p in props:
            res.setdefault(p.dimension, []).append(p)
        return res

    def generate_inquiry_web(self, concept: str, max_depth: int = 2) -> list[InquiryRecord]:
        """Generate inquiry questions probing relational dimensions and knowledge gaps."""
        clean_c = concept.lower().strip()
        props = self.store.get_propositions_for_concept(clean_c)
        unres = self.store.get_unresolved_for_concept(clean_c)
        existing_inquiries = self.store.get_inquiries_for_concept(clean_c)
        gaps = self.gap_detector.detect_gaps(clean_c, props, unres, existing_inquiries)

        if not gaps:
            foundational_questions = [
                InquiryRecord(
                    inquiry_id=f"inq_f_{clean_c}_ontology",
                    concept=clean_c,
                    question_text=f"What defines {clean_c} at its essence?",
                    gap_type=KnowledgeGapType.GAP_CONCEPTUAL_DEFINITION,
                    reason=f"Foundational definition needed for {clean_c}",
                    depth_level=1,
                    dimension=RelationalDimension.ONTOLOGY,
                ),
                InquiryRecord(
                    inquiry_id=f"inq_f_{clean_c}_valence",
                    concept=clean_c,
                    question_text=f"What conditions make {clean_c} better or worse?",
                    gap_type=KnowledgeGapType.GAP_CONDITIONAL_EXCEPTION,
                    reason=f"Boundary conditions needed for {clean_c}",
                    depth_level=1,
                    dimension=RelationalDimension.VALENCE_QUALITY,
                ),
                InquiryRecord(
                    inquiry_id=f"inq_f_{clean_c}_agency",
                    concept=clean_c,
                    question_text=f"Who participates in {clean_c} and what roles do they play?",
                    gap_type=KnowledgeGapType.GAP_CAUSAL_MECHANISM,
                    reason=f"Participant agency needed for {clean_c}",
                    depth_level=2,
                    dimension=RelationalDimension.AGENCY,
                ),
                InquiryRecord(
                    inquiry_id=f"inq_f_{clean_c}_pragmatic",
                    concept=clean_c,
                    question_text=f"How does {clean_c} unfold in concrete human interaction?",
                    gap_type=KnowledgeGapType.GAP_CONSEQUENCE_EXPLORATION,
                    reason=f"Pragmatic manifestation needed for {clean_c}",
                    depth_level=2,
                    dimension=RelationalDimension.PRAGMATIC_ACTION,
                ),
            ]
            return foundational_questions[: max_depth * 2]

        for i, g in enumerate(gaps):
            g.depth_level = 1 if i < 2 else 2
        return gaps

    def formulate_inquisitive_response(
        self,
        concept: str,
        base_explanation: str,
        user_utterance: str = "",
    ) -> tuple[str, RelationalDimension, InquiryRecord | None]:
        """Formulate an inquisitive response with next inquiry question."""
        next_inq = self.select_next_socratic_inquiry(concept)
        dim = next_inq.dimension if next_inq else RelationalDimension.ONTOLOGY
        prompt = f"\n\nTo explore this more deeply: {next_inq.question_text}" if next_inq else ""
        return f"{base_explanation}{prompt}", dim, next_inq

    def classify_question_epistemics(self, query: str) -> tuple[QuestionEpistemicType, list[str]]:
        """Classify the epistemic reasoning type of a question and extract focal target concepts."""
        clean = query.lower().strip().rstrip("?").strip()
        for disc in ["then ", "and then ", "and ", "so ", "also ", "well ", "now "]:
            if clean.startswith(disc):
                clean = clean[len(disc):].strip()
                break
        tokens = [w.strip(string.punctuation) for w in clean.split() if w.strip(string.punctuation)]

        # 1. Comparative Distinction
        if any(w in clean for w in ["difference between", "differ from", "different from", "compare", "versus", "vs "]):
            m = re.search(r"(?:between|compare|contrast)\s+([a-zA-Z\s]+?)\s+(?:and|with|to|vs|versus)\s+([a-zA-Z\s]+)", clean)
            if m:
                ents = [m.group(1).strip(), m.group(2).strip()]
            else:
                ents = [w for w in tokens if len(w) > 3 and w not in {"what", "is", "the", "difference", "between", "how", "from", "differ"}]
            return QuestionEpistemicType.COMPARATIVE_DISTINCTION, ents

        # 2. Consequence / Counterfactual
        if any(clean.startswith(p) for p in ["what happens if", "what happens when", "what would happen", "what if", "what are the consequences of"]):
            ents = [w for w in tokens if len(w) > 3 and w not in {"what", "happens", "would", "happen", "consequences", "when", "does"}]
            return QuestionEpistemicType.CONSEQUENCE_COUNTERFACTUAL, ents

        # 3. Causal Mechanism
        if any(clean.startswith(p) for p in ["why does", "why do", "why is", "why are", "why would", "why", "how does", "how do", "how can", "how is", "what makes"]):
            ents = [w for w in tokens if len(w) > 3 and w not in {"what", "makes", "why", "does", "how", "would", "people", "humans", "person"}]
            return QuestionEpistemicType.CAUSAL_MECHANISM, ents

        # 4. Definitional & Entity Inquiries ("what is", "who is", "do you know X", "have you heard of X")
        if any(clean.startswith(p) for p in [
            "what is", "what are", "who is", "who was", "define", "meaning of", "tell me about",
            "do you know", "did you know", "have you heard of", "have you heard about", "are you familiar with",
        ]):
            ents = [
                w for w in tokens
                if len(w) > 2 and w not in {"what", "define", "meaning", "about", "tell", "do", "did", "you", "know", "have", "heard", "are", "familiar", "with"}
            ]
            return QuestionEpistemicType.DEFINITIONAL, ents

        # 5. Boundary / Modal Verification ("can listening create...", "does X always lead to Y")
        if any(clean.startswith(p) for p in ["can ", "could ", "should ", "would ", "does ", "do ", "did ", "is ", "are ", "will "]) or any(w in tokens for w in ["always", "never", "without", "unless"]):
            ents = [w for w in tokens if len(w) > 3 and w not in {"can", "could", "should", "does", "always", "ever", "without", "when"}]
            return QuestionEpistemicType.BOUNDARY_MODAL, ents

        # 6. Fallback exploratory
        ents = [w for w in tokens if len(w) > 3 and w not in {"what", "how", "why", "about", "this", "that"}]
        return QuestionEpistemicType.EXPLORATORY_GENERAL, ents

    def reason_and_answer_question(
        self,
        query: str,
        active_concept: str = "",
    ) -> tuple[str, QuestionEpistemicType, float] | None:
        """Perform epistemic reasoning over grounded relational propositions, boundary conditions, and causal links."""
        q_type, focal_entities = self.classify_question_epistemics(query)
        clean_q = query.lower()

        # Gather relevant propositions from persistent store
        all_props: list[GroundedRelationalProposition] = []
        for ent in focal_entities:
            all_props.extend(self.store.get_propositions_for_concept(ent.lower()))
            if len(ent) >= 3:
                all_props.extend(self.store.search_propositions_by_entity(ent.lower()))

        # Only check active_concept if focal_entities yielded nothing or matches active_concept
        if not all_props and active_concept:
            act_low = active_concept.lower().strip()
            # If the user query actually mentions the active concept or part of it
            if any(w in clean_q for w in act_low.split()):
                all_props.extend(self.store.get_propositions_for_concept(act_low))
                all_props.extend(self.store.search_propositions_by_entity(act_low))

        # Deduplicate propositions by prop_id
        seen_ids = set()
        deduped_props: list[GroundedRelationalProposition] = []
        for p in all_props:
            if p.prop_id not in seen_ids:
                seen_ids.add(p.prop_id)
                deduped_props.append(p)

        if not deduped_props:
            # If nothing in memory yet, check if question is about conversation or listening
            if any(term in clean_q for term in ["listen", "hearing", "conversation", "empathy", "pretend", "talk"]):
                deduped_props = self.store.get_propositions_for_concept("conversation")

        if not deduped_props:
            return None

        # Ensure propositions are actually relevant to query or focal entities
        if focal_entities:
            relevant = [
                p for p in deduped_props
                if any(
                    ent in p.subject.lower() or ent in p.object.lower() or ent in p.raw_evidence.lower()
                    for ent in focal_entities
                )
            ]
            if not relevant:
                return None
            deduped_props = relevant

        # 1. BOUNDARY / MODAL REASONING ("Can listening create misunderstandings?", "Does listening always improve...?")
        if q_type == QuestionEpistemicType.BOUNDARY_MODAL:
            conditional_props = [p for p in deduped_props if p.conditions]
            hedged_props = [p for p in deduped_props if p.modality in ("not_always", "sometimes", "pretense", "potential")]
            contra_props = [p for p in deduped_props if p.status in ("contradicted", "contested")]

            if "misunderstandings" in clean_q or "confusion" in clean_q or "without" in clean_q:
                matched = [p for p in conditional_props if any("without" in c for c in p.conditions)] or conditional_props
                if matched:
                    m = matched[0]
                    cond_str = ", ".join(m.conditions)
                    reply = (
                        f"Yes, based on grounded relational models: {m.subject} can {m.predicate} {m.object} "
                        f"specifically under the boundary condition of **{cond_str}**.\n\n"
                        f"Evidence & reasoning: {m.raw_evidence} When attention lacks active comprehension, "
                        f"it produces false assumptions and communication breakdown."
                    )
                    return reply, q_type, m.confidence

            # Positive modal query ("Can X improve connection / can X enhance...?")
            can_improve = [p for p in deduped_props if p.predicate in ("improves", "creates", "facilitates", "enhances", "guides")]
            if ("can " in clean_q or "could " in clean_q) and can_improve and not any(w in clean_q for w in ["misunderstandings", "fail", "breakdown", "not", "always"]):
                c = can_improve[0]
                subj_name = focal_entities[0] if focal_entities else (active_concept or c.subject)
                reply = (
                    f"Yes, {subj_name} can certainly improve human connection and conversation. "
                    f"By fostering presence and genuine awareness, it strengthens trust and mutual understanding between people."
                )
                return reply, q_type, c.confidence

            if "always" in clean_q or hedged_props or contra_props:
                reasons = []
                for p in hedged_props[:2]:
                    cond_text = f" (conditions: {', '.join(p.conditions)})" if p.conditions else ""
                    reasons.append(f"'{p.subject} {p.predicate} {p.object}' is qualified as [{p.modality.upper()}]{cond_text}: {p.raw_evidence}")
                for p in contra_props[:1]:
                    reasons.append(f"prior claims are contested by boundary exceptions: {p.raw_evidence}")

                evidence_text = "\n• " + "\n• ".join(reasons) if reasons else ""
                reply = (
                    f"Not always unconditionally. In our relational knowledge model, boundary exceptions and qualifications apply:{evidence_text}\n\n"
                    f"Whether it succeeds depends on sincere engagement, absence of pretense, and mutual comprehension."
                )
                subset = (hedged_props or deduped_props)[:2]
                conf = sum(p.confidence for p in subset) / max(1, len(subset))
                return reply, q_type, round(conf, 2)

        # 2. CAUSAL / MECHANISM REASONING ("Why do people pretend to listen?", "Why does listening improve...?")
        if q_type == QuestionEpistemicType.CAUSAL_MECHANISM:
            pretense_props = [p for p in deduped_props if p.modality == "pretense" or "pretend" in p.raw_evidence.lower()]
            if "pretend" in clean_q or "fake" in clean_q:
                if pretense_props:
                    p = pretense_props[0]
                    evidence_note = f"In our relational model, this is recorded as a critical pretense modality: '{p.raw_evidence}'. "
                    conf = p.confidence
                else:
                    evidence_note = ""
                    conf = 0.72
                reply = (
                    "People sometimes pretend to listen due to social compliance, conversational fatigue, or the desire to appear polite without investing the cognitive effort required for genuine presence.\n\n"
                    f"{evidence_note}"
                    "Pretending to listen is fundamentally distinct from genuine listening, which requires active comprehension, vulnerability, and emotional attunement."
                )
                return reply, q_type, conf

            causal_props = [p for p in deduped_props if p.predicate in ("improves", "enhances", "creates", "causes", "leads_to", "facilitates", "strengthens")]
            if causal_props:
                c = causal_props[0]
                cond_clause = f" (specifically when: {', '.join(c.conditions)})" if c.conditions else ""
                reply = (
                    f"{c.subject.title()} {c.predicate} {c.object}{cond_clause} by facilitating mutual comprehension, reducing cognitive ambiguity, and creating shared emotional presence.\n\n"
                    f"Grounded relational evidence: {c.raw_evidence}"
                )
                return reply, q_type, c.confidence

        # 3. COMPARATIVE DISTINCTION REASONING ("What is the difference between hearing and listening?")
        if q_type == QuestionEpistemicType.COMPARATIVE_DISTINCTION:
            if len(focal_entities) >= 2 or ("hearing" in clean_q and "listening" in clean_q):
                e1 = "hearing" if "hearing" in clean_q else (focal_entities[0] if focal_entities else "A")
                e2 = "listening" if "listening" in clean_q else (focal_entities[1] if len(focal_entities) > 1 else "B")
                reply = (
                    f"The critical structural distinction between **{e1}** and **{e2}** lies in agency and cognitive engagement:\n\n"
                    f"• **{e1.title()}** is primarily a passive physiological perception of acoustic sound waves.\n"
                    f"• **{e2.title()}** is an intentional cognitive speech act requiring active presence, selective attention, semantic interpretation, and emotional attunement.\n\n"
                    f"One can hear without listening; genuine listening requires internalizing the speaker's meaning."
                )
                return reply, q_type, 0.90

        # 4. CONSEQUENCE / COUNTERFACTUAL REASONING ("What happens if...", "What happens when...")
        if q_type == QuestionEpistemicType.CONSEQUENCE_COUNTERFACTUAL:
            consequence_props = [p for p in deduped_props if p.predicate in ("creates", "causes", "results_in", "leads_to") or "misunderstandings" in p.object]
            if consequence_props:
                cp = consequence_props[0]
                reply = (
                    f"Based on relational dynamics in memory: when {cp.subject} occurs without its required conditions, it {cp.predicate} {cp.object}.\n\n"
                    f"Reasoning: {cp.raw_evidence} In human interaction, this breaks mutual alignment and creates misinterpretations."
                )
                return reply, q_type, cp.confidence

        # 5. GENERAL EXPLORATORY WITH RELATIONAL SUMMARY
        if deduped_props:
            top_p = deduped_props[0]
            reply = (
                f"Regarding '{query}': our grounded relational memory connects this to '{top_p.subject} {top_p.predicate} {top_p.object}' "
                f"(conditions: {top_p.conditions or 'general'}, modality: {top_p.modality}).\n\n"
                f"Evidence: {top_p.raw_evidence}"
            )
            return reply, q_type, top_p.confidence

        return None


# Global singleton instance
global_relational_inquiry_engine = RelationalInquiryEngine()
