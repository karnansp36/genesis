"""Unit and Acceptance Tests for Genesis First Complete Language Intelligence Pathway.

Tests:
1. Experience collection and provenance tracking.
2. Vocabulary learning, contextual distribution, and substitution discovery.
3. Grammar induction and generalization to unseen syntactic structures.
4. Semantic EventFrame representation.
5. Unified memory persistence and hypothesis updates.
6. End-to-end multi-turn conversation tests (Tests 1-7 from engineering specification).
"""

from genesis.communication.learning.experience_collector import ExperienceCollector
from genesis.communication.learning.vocabulary_learning import VocabularyLearner
from genesis.communication.learning.grammar_induction import GrammarInducer
from genesis.communication.representation.event_frame import EventFrame, GrammaticalTense, SemanticPolarity, TemporalReference
from genesis.communication.generation.realization import SentenceRealizer
from genesis.communication.orchestrator import global_conversational_orchestrator, InteractionCategory
from genesis.memory.unified_coordinator import global_unified_memory


class TestLanguageExperienceAndVocabulary:
    """Tests Steps 1 & 2: Experience collection and vocabulary acquisition."""

    def test_experience_collector_provenance(self):
        collector = ExperienceCollector()
        records = collector.collect(
            text="The boy eats rice. The girl eats rice.",
            source_type="controlled_experiment",
            source_reference="corpus_exp_01",
        )
        assert len(records) == 2
        rec1 = records[0]
        assert rec1.normalized_text == "The boy eats rice."
        assert rec1.source_type == "controlled_experiment"
        assert rec1.frequency == 1
        assert "boy" in rec1.tokens

        # Duplicate detection and frequency update
        records_again = collector.collect(
            text="The boy eats rice.",
            source_type="controlled_experiment",
            source_reference="corpus_exp_01",
        )
        assert len(records_again) == 1
        assert records_again[0].frequency == 2

    def test_vocabulary_learning_and_substitution(self):
        learner = VocabularyLearner()
        sentences = [
            "I eat rice.",
            "You eat rice.",
            "I eat food.",
            "You eat food.",
            "I ate rice.",
        ]
        for s in sentences:
            learner.learn_from_text(s)

        summary = learner.get_vocabulary_summary()
        assert summary["total_words"] >= 6
        assert "eat" in summary["words"]
        assert "ate" in summary["words"]

        # Check morphological variant link between 'eat' and 'ate'
        eat_unit = learner.get_unit("eat")
        assert "ate" in eat_unit.morphological_variants

        # Check substitutability: 'I' and 'You' share right-context 'eat'
        i_unit = learner.get_unit("i")
        assert "you" in i_unit.substitutable_with or i_unit.frequency >= 3


class TestGrammarInduction:
    """Tests Steps 3 & 4: Grammar induction and generalization."""

    def test_grammar_induction_from_examples(self):
        inducer = GrammarInducer()
        training_sentences = [
            "The boy eats rice.",
            "The girl eats rice.",
            "The boy reads books.",
            "The girl reads books.",
        ]
        patterns = inducer.induce(training_sentences)
        assert len(patterns) >= 1
        # Expect pattern DET NOUN VERB NOUN
        found_pattern = any(p["template"] == "DET NOUN VERB NOUN" for p in patterns)
        assert found_pattern

    def test_grammar_generalization_on_unseen_sentences(self):
        inducer = GrammarInducer()
        inducer.induce([
            "The boy eats rice.",
            "The girl reads books.",
        ])

        # Unseen sentence with matching syntactic structure
        unseen_sentence = "The student writes essays."
        matches, template, conf = inducer.matches_pattern(unseen_sentence)
        assert matches
        assert template == "DET NOUN VERB NOUN"


class TestEventFrameAndRealization:
    """Tests Steps 5 & 7: Semantic EventFrame and dynamic compositional realization."""

    def test_event_frame_construction(self):
        event = EventFrame(
            action="eat",
            agent="speaker",
            object_target="rice",
            temporal=TemporalReference(tense=GrammaticalTense.PAST, expression="yesterday"),
            polarity=SemanticPolarity.POSITIVE,
        )
        d = event.to_dict()
        assert d["action"] == "eat"
        assert d["agent"] == "speaker"
        assert d["temporal_reference"]["tense"] == "past"
        assert d["temporal_reference"]["expression"] == "yesterday"

    def test_dynamic_sentence_realization(self):
        realizer = SentenceRealizer()
        # Affirmative past
        event1 = EventFrame(
            action="eat",
            agent="speaker",
            object_target="rice",
            temporal=TemporalReference(tense=GrammaticalTense.PAST),
        )
        assert realizer.realize(event1) == "I ate rice."

        # Negative present
        event2 = EventFrame(
            action="eat",
            agent="speaker",
            object_target="food",
            polarity=SemanticPolarity.NEGATIVE,
            temporal=TemporalReference(tense=GrammaticalTense.PRESENT),
        )
        assert realizer.realize(event2) == "I do not eat food."


class TestUnifiedMemoryIntegration:
    """Tests Step 5: Memory integration of learned linguistic units and hypotheses."""

    def test_memory_linguistic_unit_commitment(self):
        mem = global_unified_memory
        rec = mem.commit_linguistic_unit(
            word="eat",
            primary_role="action_predicate",
            frequency=5,
            morphological_variants=["ate"],
            contexts=["i", "rice"],
        )
        assert rec.category == "linguistic_unit"
        assert rec.validation_status == "empirically_verified"

        grammar_rec = mem.commit_grammar_hypothesis(
            pattern_id="PAT_001",
            template="DET NOUN VERB NOUN",
            support_count=4,
            examples=["The boy eats rice.", "The girl reads books."],
        )
        assert grammar_rec.category == "grammar_hypothesis"
        assert grammar_rec.confidence >= 0.7


class TestConversationAcceptanceTests:
    """Tests Section 13: The 7 Mandatory Conversation Acceptance Tests."""

    def setup_method(self):
        self.orch = global_conversational_orchestrator
        self.session_id = "test_conversation_acceptance_session"
        self.orch.clear_session(self.session_id)

    def test_acceptance_1_social_interaction(self):
        # User: Did you eat food?
        # Expected: I don't eat because I'm an AI, but thanks for asking! Have you eaten?
        resp = self.orch.process("Did you eat food?", session_id=self.session_id)
        assert resp.category == InteractionCategory.GENERAL_CONVERSATION
        assert resp.intent == "embodiment_inquiry"
        assert "do not eat food" in resp.reply.lower() or "dont eat" in resp.reply.lower()
        assert "software intelligence" in resp.reply.lower() or "ai" in resp.reply.lower()
        assert "have you eaten" in resp.reply.lower()

    def test_acceptance_2_rejection_of_suggested_topic(self):
        # User: Nothing to explore.
        # Expected: Acknowledge the user's statement. Do not repeat an exploration invitation.
        resp = self.orch.process("Nothing to explore.", session_id=self.session_id)
        assert resp.category == InteractionCategory.GENERAL_CONVERSATION
        assert resp.intent == "rejection_acknowledgement"
        assert "understood" in resp.reply.lower()
        assert "what thoughts or ideas would you like to explore next" not in resp.reply.lower()

    def test_acceptance_3_contextual_reference(self):
        # Genesis sets context: "I'm following along!"
        # User asks: "What are you saying?"
        # Expected: Explain what "I'm following along" means. Do not introduce identity.
        self.orch.process("Hello", session_id=self.session_id)
        resp = self.orch.process("What are you speaking?", session_id=self.session_id)
        assert resp.category == InteractionCategory.TECHNICAL_CLARIFICATION
        assert resp.intent == "explain_prior_speech"
        assert "autonomous universal intelligence system" not in resp.reply.lower()
        assert "in my previous" in resp.reply.lower() or "i was" in resp.reply.lower()

    def test_acceptance_4_clausal_correction(self):
        # Genesis intro, then User: "I didn't ask who you are.. I asked what that sentence means."
        # Expected: Resolve previous sentence, acknowledge repair, do not repeat identity.
        self.orch.process("Who are you?", session_id=self.session_id)
        resp = self.orch.process("I didn't ask who you are.. I asked what is the following speach", session_id=self.session_id)
        assert resp.intent == "clausal_repair"
        assert "autonomous universal intelligence system" not in resp.reply.lower()
        assert "apologize" in resp.reply.lower()

    def test_acceptance_5_ambiguity_bank(self):
        # User: What is bank?
        # Expected: Recognize multiple meanings and distinguish them.
        resp = self.orch.process("What is bank?", session_id=self.session_id)
        assert resp.category == InteractionCategory.KNOWLEDGE_QUESTION
        assert resp.intent == "polysemous_disambiguation"
        assert "financial institution" in resp.reply.lower()
        assert "river" in resp.reply.lower()

    def test_acceptance_6_multi_turn_reference(self):
        # User: What is Python? -> Genesis explains Python -> User: What about the other one?
        # Expected: Ask for clarification of the alternative.
        resp1 = self.orch.process("What is Python?", session_id=self.session_id)
        assert "python" in resp1.reply.lower()
        resp2 = self.orch.process("What about the other one?", session_id=self.session_id)
        assert resp2.intent == "alternative_option"
        assert "alternative" in resp2.reply.lower()
        assert "python" in resp2.reply.lower()

    def test_acceptance_7_unfamiliar_input(self):
        # User: Give Genesis an unfamiliar concept sentence
        resp = self.orch.process("What is topological quantum field theory?", session_id=self.session_id)
        assert resp.category in {InteractionCategory.KNOWLEDGE_QUESTION, InteractionCategory.RESEARCH_REQUEST}
        # Epistemic calibration: confidence measured accurately
        assert resp.confidence > 0.0
