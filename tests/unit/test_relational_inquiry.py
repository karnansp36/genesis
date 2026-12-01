"""Unit tests for Genesis Relational Inquiry Engine covering all 10 required architectural scenarios.

Scenarios:
1. Positive vs. negative statements
2. Similar words with different meanings
3. Ambiguous statements preserved as unresolved observations
4. Conflicting information detection without silent overwriting
5. New questions generated from newly discovered relationships
6. Repeated question prevention across inquiry cycles
7. Topic relevance and drift prevention
8. Persistence across restarts via SQLite
9. Context-aware conversational action policy
10. Applying learned concepts to unfamiliar examples
"""

from pathlib import Path
import pytest

from genesis.communication.dialogue.inquiry import (
    ConversationalAction,
    GroundedRelationalProposition,
    InquiryRecord,
    InquiryStore,
    KnowledgeGapType,
    RelationalDimension,
    RelationalInquiryEngine,
    RelationalProposition,
    SemanticPolarity,
    UnresolvedObservation,
)
from genesis.communication.orchestrator import (
    ConversationalOrchestrator,
    InteractionCategory,
)
from genesis.memory.unified_coordinator import UnifiedMemoryCoordinator


@pytest.fixture
def test_dir(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture
def memory_coordinator(test_dir: Path) -> UnifiedMemoryCoordinator:
    return UnifiedMemoryCoordinator(persistence_dir=test_dir / "memory")


@pytest.fixture
def inquiry_engine(test_dir: Path, memory_coordinator: UnifiedMemoryCoordinator) -> RelationalInquiryEngine:
    db_file = test_dir / "inquiry_test.db"
    return RelationalInquiryEngine(memory=memory_coordinator, db_path=db_file)


@pytest.fixture
def orchestrator(test_dir: Path, memory_coordinator: UnifiedMemoryCoordinator) -> ConversationalOrchestrator:
    db_file = test_dir / "chat_sessions.db"
    return ConversationalOrchestrator(memory=memory_coordinator, db_path=db_file)


class TestRelationalInquiryScenarios:
    """The 10 Required Rigorous Test Scenarios for RelationalInquiryEngine."""

    # Scenario 1: Positive vs. Negative Statements
    def test_01_positive_vs_negative_statements(self, inquiry_engine: RelationalInquiryEngine):
        """Verify contrasting positive and negative propositions are reliably parsed with polarity and modality."""
        # Positive statement
        pos_props = inquiry_engine.extract_propositions_from_utterance(
            "conversation", "Listening improves conversation."
        )
        assert len(pos_props) > 0
        p_pos = pos_props[0]
        assert p_pos.subject == "listening"
        assert p_pos.predicate == "improves"
        assert p_pos.object == "conversation"
        assert p_pos.polarity == SemanticPolarity.POSITIVE
        assert p_pos.modality == "indicative"

        # Negative / qualified statement
        neg_props = inquiry_engine.extract_propositions_from_utterance(
            "conversation", "Listening does not always improve conversation."
        )
        assert len(neg_props) > 0
        p_neg = neg_props[0]
        assert p_neg.subject == "listening"
        assert p_neg.predicate == "improves"
        assert p_neg.object == "conversation"
        assert p_neg.polarity == SemanticPolarity.NEGATIVE
        assert p_neg.modality == "not_always"

    # Scenario 2: Similar Words with Different Meanings
    def test_02_similar_words_with_different_meanings(self, inquiry_engine: RelationalInquiryEngine):
        """Verify Genesis identifies conceptual distinctions (e.g. genuine listening vs. pretense)."""
        props = inquiry_engine.extract_propositions_from_utterance(
            "conversation", "People sometimes pretend to listen."
        )
        assert len(props) > 0
        prop = props[0]
        assert prop.modality == "pretense"
        assert "pretend" in prop.raw_evidence.lower()

        # Generate Socratic inquiry for conversation
        next_inquiry = inquiry_engine.select_next_socratic_inquiry("conversation")
        assert next_inquiry is not None
        assert next_inquiry.gap_type == KnowledgeGapType.GAP_CONCEPTUAL_DISTINCTION
        assert "pretend" in next_inquiry.question_text.lower() or "genuine" in next_inquiry.question_text.lower()
        assert "distinction" in next_inquiry.reason.lower() or "distinguish" in next_inquiry.reason.lower()

    # Scenario 3: Ambiguous Statements Preserved as Unresolved
    def test_03_ambiguous_statements_preserved_as_unresolved(self, inquiry_engine: RelationalInquiryEngine):
        """Verify incomplete fragments are not assigned fake confidence but stored as unresolved observations."""
        extracted, unresolved = inquiry_engine.process_utterance("conversation", "Conversation is.")
        assert len(extracted) == 0
        assert len(unresolved) == 1
        unres = unresolved[0]
        assert isinstance(unres, UnresolvedObservation)
        assert unres.raw_text == "Conversation is."
        assert len(unres.reason_unresolved) > 0

        # Action policy asks for natural clarification
        action, reply, inq = inquiry_engine.evaluate_conversational_action(
            utterance="Conversation is.",
            concept="conversation",
            extracted_props=extracted,
            unresolved_obs=unresolved,
        )
        assert action == ConversationalAction.ASK_CLARIFICATION
        assert "could you elaborate" in reply.lower() or "regarding 'conversation is.'" in reply.lower()

    # Scenario 4: Conflicting Information Without Silent Overwriting
    def test_04_conflicting_information_handling(self, inquiry_engine: RelationalInquiryEngine):
        """Verify contradiction detection preserves both claims, flags contradiction, and avoids silent overwriting."""
        # Claim 1
        p1_list = inquiry_engine.extract_propositions_from_utterance(
            "conversation", "Listening improves conversation."
        )
        assert len(p1_list) > 0
        p1 = p1_list[0]
        assert p1.polarity == SemanticPolarity.POSITIVE

        # Claim 2 conflicting directly with Claim 1
        p2_list = inquiry_engine.extract_propositions_from_utterance(
            "conversation", "Listening does not improve conversation."
        )
        assert len(p2_list) > 0
        p2 = p2_list[0]
        assert p2.polarity == SemanticPolarity.NEGATIVE
        assert p2.status == "contradicted"
        assert p2.contradiction_ref == p1.prop_id

        # Verify prior proposition is retained and marked contested (no silent overwriting)
        stored_props = inquiry_engine.store.get_propositions_for_concept("conversation")
        assert len(stored_props) >= 2
        p1_updated = [p for p in stored_props if p.prop_id == p1.prop_id][0]
        assert p1_updated.status == "contested"

        # Verify conversational policy flags contradiction
        action, explanation, inq = inquiry_engine.evaluate_conversational_action(
            utterance="Listening does not improve conversation.",
            concept="conversation",
            extracted_props=p2_list,
            unresolved_obs=[],
        )
        assert action == ConversationalAction.EXPLAIN_CONTRADICTION
        assert "nuance" in explanation.lower() or "boundary condition" in explanation.lower()

    # Scenario 5: New Questions from Newly Discovered Relationships
    def test_05_new_questions_from_new_relationships(self, inquiry_engine: RelationalInquiryEngine):
        """Verify conditional relationships generate traceable questions probing boundary conditions."""
        props = inquiry_engine.extract_propositions_from_utterance(
            "communication", "Listening without understanding can create misunderstandings."
        )
        assert len(props) > 0
        prop = props[0]
        assert "without understanding" in prop.conditions or "understanding" in prop.raw_evidence
        assert prop.object == "misunderstandings" or prop.subject == "listening"

        next_inq = inquiry_engine.select_next_socratic_inquiry("communication")
        assert next_inq is not None
        assert next_inq.gap_type in (
            KnowledgeGapType.GAP_CONCEPTUAL_DISTINCTION,
            KnowledgeGapType.GAP_CONSEQUENCE_EXPLORATION,
            KnowledgeGapType.GAP_CONDITIONAL_EXCEPTION,
        )
        assert len(next_inq.reason) > 0
        assert "understanding" in next_inq.question_text.lower() or "misunderstanding" in next_inq.question_text.lower()

    # Scenario 6: Repeated Question Prevention Across Inquiry Cycles
    def test_06_repeated_question_prevention(self, inquiry_engine: RelationalInquiryEngine):
        """Verify asking a question marks it as asked and prevents identical repeat generation."""
        inquiry_engine.extract_propositions_from_utterance(
            "conversation", "Listening improves conversation."
        )
        q1 = inquiry_engine.select_next_socratic_inquiry("conversation")
        assert q1 is not None

        # Request next inquiry: must not be the identical question
        q2 = inquiry_engine.select_next_socratic_inquiry("conversation")
        if q2 is not None:
            assert q2.question_text != q1.question_text
            assert q2.inquiry_id != q1.inquiry_id

    # Scenario 7: Topic Relevance and Drift Prevention
    def test_07_topic_relevance_and_drift_prevention(self, inquiry_engine: RelationalInquiryEngine):
        """Verify inquiries and propositions remain tightly grounded in active topic entities."""
        inquiry_engine.extract_propositions_from_utterance(
            "conversation", "Empathy deepens human conversation."
        )
        depth = inquiry_engine.get_relational_depth("conversation")
        assert depth.concept == "conversation"
        assert depth.total_propositions >= 1

        next_inq = inquiry_engine.select_next_socratic_inquiry("conversation")
        if next_inq:
            # Must reference focal elements related to conversation, empathy, or listening
            assert any(term in next_inq.question_text.lower() for term in ["conversation", "empathy", "listen"])

    # Scenario 8: Persistence Across Restarts via SQLite
    def test_08_persistence_across_restarts(self, test_dir: Path, memory_coordinator: UnifiedMemoryCoordinator):
        """Verify propositions, unresolved observations, and inquiry records persist across engine restarts."""
        shared_db = test_dir / "persistent_inquiry.db"

        # Instance 1: write data
        engine1 = RelationalInquiryEngine(memory=memory_coordinator, db_path=shared_db)
        engine1.extract_propositions_from_utterance("gratitude", "Expressing gratitude strengthens social reciprocity.")
        engine1.process_utterance("gratitude", "Gratitude is.")
        q1 = engine1.select_next_socratic_inquiry("gratitude")
        assert q1 is not None

        # Instance 2: reconstruct fresh engine from SQLite path
        engine2 = RelationalInquiryEngine(memory=memory_coordinator, db_path=shared_db)
        props2 = engine2.store.get_propositions_for_concept("gratitude")
        unres2 = engine2.store.get_unresolved_for_concept("gratitude")
        inqs2 = engine2.store.get_inquiries_for_concept("gratitude")

        assert len(props2) >= 1
        assert "gratitude" in props2[0].subject
        assert len(unres2) >= 1
        assert unres2[0].raw_text == "Gratitude is."
        assert len(inqs2) >= 1
        assert inqs2[0].question_text == q1.question_text

        # Verify duplicate prevention persists across restart
        q_next = engine2.select_next_socratic_inquiry("gratitude")
        if q_next:
            assert q_next.question_text != q1.question_text

    # Scenario 9: Context-Aware Conversational Action Policy
    def test_09_context_aware_conversational_action_policy(self, inquiry_engine: RelationalInquiryEngine):
        """Verify action policy selects appropriate conversational move based on epistemic state."""
        # 1. Acknowledgement
        act1, rep1, _ = inquiry_engine.evaluate_conversational_action(
            utterance="Thank you", concept="conversation", extracted_props=[], unresolved_obs=[]
        )
        assert act1 == ConversationalAction.ACKNOWLEDGE_AND_PAUSE

        # 2. Clarification on ambiguous fragment
        unres = [UnresolvedObservation(obs_id="o1", concept="conversation", raw_text="...", reason_unresolved="Fragment")]
        act2, rep2, _ = inquiry_engine.evaluate_conversational_action(
            utterance="...", concept="conversation", extracted_props=[], unresolved_obs=unres
        )
        assert act2 == ConversationalAction.ASK_CLARIFICATION

        # 3. Contradiction
        contra_prop = GroundedRelationalProposition(
            prop_id="p_contra",
            concept="conversation",
            subject="listening",
            predicate="improves",
            object="conversation",
            polarity=SemanticPolarity.NEGATIVE,
            status="contradicted",
            raw_evidence="Listening does not improve conversation.",
        )
        act3, rep3, _ = inquiry_engine.evaluate_conversational_action(
            utterance="Listening does not improve conversation.",
            concept="conversation",
            extracted_props=[contra_prop],
            unresolved_obs=[],
        )
        assert act3 == ConversationalAction.EXPLAIN_CONTRADICTION

    # Scenario 10: Applying Learned Concepts to Unfamiliar Examples
    def test_10_applying_learned_concepts_to_unfamiliar_examples(self, inquiry_engine: RelationalInquiryEngine):
        """Verify applying learned conditions and distinctions to an unfamiliar dialogue scenario."""
        # Acquire conditional rule: listening without understanding can create misunderstandings
        inquiry_engine.extract_propositions_from_utterance(
            "communication", "Listening without understanding can create misunderstandings."
        )

        # Unfamiliar test example
        unfamiliar_utterance = "Nodding along without understanding causes confusion."
        extracted = inquiry_engine.extractor.parse(unfamiliar_utterance, concept="communication")
        assert isinstance(extracted, GroundedRelationalProposition)
        assert "without understanding" in extracted.conditions
        assert extracted.modality in ("indicative", "sometimes", "conditional")

        # Multi-property depth report reflects conditionality awareness
        depth = inquiry_engine.get_relational_depth("communication")
        assert depth.conditionality_awareness > 0.0
        assert depth.total_propositions >= 1
        assert "communication" in depth.detailed_critique.lower()


class TestOrchestratorInquiryIntegration:
    """End-to-end integration tests through ConversationalOrchestrator."""

    def test_orchestrator_multi_turn_relational_dialogue(self, orchestrator: ConversationalOrchestrator):
        session_id = "test_socratic_session"

        # Turn 1: Knowledge question
        r1 = orchestrator.process("What is conversation?", session_id=session_id)
        assert r1.category == InteractionCategory.KNOWLEDGE_QUESTION
        assert "conversation" in r1.reply.lower()

        # Turn 2: User provides relational insight
        r2 = orchestrator.process(
            "Listening improves conversation when both people speak with sincerity.",
            session_id=session_id,
        )
        assert r2.category == InteractionCategory.GENERAL_CONVERSATION
        assert "listening improves conversation" in r2.reply.lower() or "recorded this connection" in r2.reply.lower()

        # Turn 3: User provides fragment
        r3 = orchestrator.process("Because is.", session_id=session_id)
        assert r3.category == InteractionCategory.GENERAL_CONVERSATION
        assert "could you elaborate" in r3.reply.lower()

    def test_orchestrator_multi_type_epistemic_reasoning(self, orchestrator: ConversationalOrchestrator):
        """Verify Genesis reasons through Modal, Causal, Comparative, and Consequence questions beyond 'what is'."""
        session_id = "test_multi_type_reasoning"

        # Teach background conditional insight
        orchestrator.process(
            "Listening without understanding can create misunderstandings.",
            session_id=session_id,
        )
        orchestrator.process(
            "People sometimes pretend to listen due to fatigue.",
            session_id=session_id,
        )

        # 1. Modal / Boundary Verification question ("Can...")
        r_modal = orchestrator.process("Can listening create misunderstandings?", session_id=session_id)
        assert r_modal.category == InteractionCategory.KNOWLEDGE_QUESTION
        assert "misunderstanding" in r_modal.reply.lower()
        assert "without understanding" in r_modal.reply.lower()

        # 2. Polar / Boundary Exception question ("Does ... always ...?")
        r_polar = orchestrator.process("Does listening always improve conversation?", session_id=session_id)
        assert r_polar.category == InteractionCategory.KNOWLEDGE_QUESTION
        assert "not always" in r_polar.reply.lower() or "boundary" in r_polar.reply.lower()

        # 3. Causal Mechanism question ("Why...")
        r_causal = orchestrator.process("Why do people pretend to listen?", session_id=session_id)
        assert r_causal.category == InteractionCategory.KNOWLEDGE_QUESTION
        assert "pretend" in r_causal.reply.lower()
        assert "genuine listening" in r_causal.reply.lower() or "cognitive effort" in r_causal.reply.lower()

        # 4. Comparative Distinction question ("What is the difference between...")
        r_comp = orchestrator.process("What is the difference between hearing and listening?", session_id=session_id)
        assert r_comp.category == InteractionCategory.KNOWLEDGE_QUESTION
        assert "hearing" in r_comp.reply.lower() and "listening" in r_comp.reply.lower()
        assert "passive" in r_comp.reply.lower() or "active" in r_comp.reply.lower()

        # 5. Consequence / Counterfactual question ("What happens when...")
        r_conseq = orchestrator.process("What happens when listening fails?", session_id=session_id)
        assert r_conseq.category == InteractionCategory.KNOWLEDGE_QUESTION
        assert "misunderstandings" in r_conseq.reply.lower() or "occurs" in r_conseq.reply.lower()
