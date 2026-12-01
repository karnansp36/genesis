"""Unit tests for Context-Based Language Learning, Multi-Sense Disambiguation,
10-Dimension Communication Skills, Practical Exercises, and 6-Stage Mastery.
"""


from genesis.communication.curriculum.mastery import MasteryEvaluationEngine, MasteryState
from genesis.communication.evaluation.practical_exercises import ExerciseType, PracticalExerciseEngine
from genesis.communication.semantics.contextual_lexicon import ContextualLexiconEntry, WordSense
from genesis.communication.semantics.lexical import LexicalKnowledgeEngine
from genesis.communication.semantics.word_sense import WordSenseDisambiguator
from genesis.communication.skills.manager import CommunicationSkillsManager
from genesis.domains.english import SemanticRelation
from genesis.research.agents import CandidateFinding, ResearchTask, ReviewerJudge


def test_contextual_lexicon_multi_sense_selection():
    """Verify that multi-sense entries correctly disambiguate based on context."""
    entry = ContextualLexiconEntry(
        canonical_word="bank",
        lemma="bank",
        phonetic_ipa="/bæŋk/",
        senses=[
            WordSense(
                sense_id="bank_fin",
                word="bank",
                part_of_speech="noun",
                definition="Financial institution for deposits and loans.",
                context_domain="finance",
                collocations=["bank account", "central bank"],
            ),
            WordSense(
                sense_id="bank_riv",
                word="bank",
                part_of_speech="noun",
                definition="Sloping land beside a river or body of water.",
                context_domain="geography",
                collocations=["river bank", "water edge"],
            ),
        ],
    )

    # Financial context
    fin_sense = entry.select_best_sense("I opened a new bank account to save money.")
    assert fin_sense.sense_id == "bank_fin"

    # River context
    riv_sense = entry.select_best_sense("We picnicked on the river bank watching the boat.")
    assert riv_sense.sense_id == "bank_riv"


def test_lexical_engine_and_lemma_resolution():
    """Verify lemmatization and lookup across inflected word forms."""
    engine = LexicalKnowledgeEngine()

    # Look up irregular/inflected forms resolving to canonical lemma
    res_eng = engine.lookup("English", context="I want to speak and write in English.")
    assert res_eng["canonical_word"] == "english"
    assert res_eng["selected_sense"]["sense_id"] == "english_language"

    # Sports spin context
    res_spin = engine.lookup("English", context="He gave the cue ball reverse english on the shot.")
    assert res_spin["selected_sense"]["sense_id"] == "english_spin"

    # Lemma resolution
    assert engine.get_canonical_lemma("banks") == "bank"
    assert engine.get_canonical_lemma("launching") == "launch"


def test_word_sense_disambiguator():
    """Verify WordSenseDisambiguator dynamically chooses correct sense."""
    lex_engine = LexicalKnowledgeEngine()
    disambiguator = WordSenseDisambiguator(lex_engine._entries)

    sense = disambiguator.disambiguate("launch", "NASA will launch the mission into orbit.")
    assert sense is not None
    assert sense.part_of_speech == "verb"


def test_communication_skills_manager_all_10_skills():
    """Verify evaluation across all 10 interconnected communication skills."""
    manager = CommunicationSkillsManager()

    # 1. Vocabulary
    assert manager.assess_vocabulary("english", "learning the language") is True

    # 2. Grammar
    assert manager.assess_grammar("The student speaks English clearly.") is True
    assert manager.assess_grammar("lowercase missing punctuation") is False

    # 3. Semantics
    assert manager.assess_semantics("student", "learns", "language", "school") is True

    # 4. Phonetics
    assert manager.assess_phonetics("english", "/ˈɪŋɡlɪʃ/") is True
    assert manager.assess_phonetics("english", "not_ipa") is False

    # 5. Listening Comprehension
    assert manager.assess_listening_comprehension("Can we talk?", "capability_inquiry") is True

    # 6. Reading Comprehension
    passage = "AURA investigates facts, verifies consistency, and develops conceptual memory."
    assert manager.assess_reading_comprehension(passage, "What does AURA verify?", "AURA verifies factual consistency.") is True

    # 7. Speaking Fluency
    assert manager.assess_speaking_fluency("Yes! I can communicate in English. What would you like to explore?") is True

    # 8. Writing Cohesion
    para = "Language is an external vehicle of thought. Internal understanding must precede fluent communication."
    assert manager.assess_writing_cohesion(para) is True

    # 9. Pragmatics
    assert manager.assess_pragmatics("can_you_speak", "affirmation") is True

    # 10. Discourse Coherence
    history = [
        {"role": "user", "text": "Hello!"},
        {"role": "assistant", "text": "Hi there!"},
        {"role": "user", "text": "How are you?"},
        {"role": "assistant", "text": "Doing well!"},
    ]
    assert manager.assess_discourse_coherence(history) is True

    # Holistic profile
    profile = manager.get_holistic_profile()
    assert profile.overall_proficiency >= 0.85
    assert len(profile.skills) == 10


def test_practical_exercises_generation_and_grading():
    """Verify generation and objective grading of practical exercises on held-out data."""
    engine = PracticalExerciseEngine()
    test_entry = ContextualLexiconEntry(
        canonical_word="synthesize",
        lemma="synthesize",
        senses=[
            WordSense(
                sense_id="synthesize_combine",
                word="synthesize",
                part_of_speech="verb",
                definition="Combine elements into a coherent, integrated whole.",
            )
        ],
    )

    exercises = engine.generate_exercises_for_concept(test_entry)
    assert len(exercises) >= 5

    # Test grading for explanation without copying
    ex_explain = [e for e in exercises if e.exercise_type == ExerciseType.EXPLAIN_WITHOUT_COPYING][0]
    res_explain = engine.grade_response(
        ex_explain,
        "To synthesize means merging different ideas and concepts together to form a complete understanding.",
        test_entry,
    )
    assert res_explain.passed is True
    assert res_explain.score == 1.0

    # Test grading for sentence construction
    ex_sent = [e for e in exercises if e.exercise_type == ExerciseType.CONSTRUCT_ORIGINAL_SENTENCE][0]
    res_sent = engine.grade_response(
        ex_sent,
        "The cognitive agent can synthesize facts from multiple reliable sources.",
        test_entry,
    )
    assert res_sent.passed is True


def test_mastery_state_machine_strict_gates():
    """Verify that modules are NOT marked mastered without satisfying all 5 gates."""
    engine = MasteryEvaluationEngine()

    # 1. Zero facts -> DISCOVERED
    state, _ = engine.evaluate_state(facts_count=0, words_count=0, exercise_pass_rate=0.0, generalization_score=0.0)
    assert state == MasteryState.DISCOVERED

    # 2. Insufficient facts -> LEARNING
    state, _ = engine.evaluate_state(facts_count=2, words_count=1, exercise_pass_rate=0.0, generalization_score=0.0)
    assert state == MasteryState.LEARNING

    # 3. Facts acquired but exercises pending -> PRACTICING
    state, _ = engine.evaluate_state(facts_count=4, words_count=2, exercise_pass_rate=0.5, generalization_score=0.0)
    assert state == MasteryState.PRACTICING

    # 4. Exercises passed but held-out generalization pending -> VALIDATING
    state, _ = engine.evaluate_state(facts_count=4, words_count=2, exercise_pass_rate=0.9, generalization_score=0.6)
    assert state == MasteryState.VALIDATING

    # 5. All gates satisfied -> MASTERED
    state, _ = engine.evaluate_state(facts_count=4, words_count=2, exercise_pass_rate=0.9, generalization_score=0.85)
    assert state == MasteryState.MASTERED

    # 6. Critical contradiction -> NEEDS_REVIEW
    state, _ = engine.evaluate_state(facts_count=5, words_count=3, exercise_pass_rate=1.0, generalization_score=1.0, contradictions_count=1)
    assert state == MasteryState.NEEDS_REVIEW


def test_reviewer_judge_rewards_polysemy():
    """Verify that ReviewerJudge accepts multiple senses instead of falsely penalizing them as contradictions."""
    judge = ReviewerJudge()
    kb = {"english_knowledge": {"definitions": {"bank": "a financial institution"}}}
    task = ResearchTask(subject="bank", goal="English", rationale="Polysemy", hypothesis="bank is riverbank")

    candidate = CandidateFinding(
        relation=SemanticRelation(
            subject="bank",
            predicate="is_a",
            object_val="the land alongside or sloping down to a river",
            source_sentence="A river bank is the land beside water.",
        ),
        source_count=2,
        consensus=True,
    )

    verdicts = judge.evaluate(task, [candidate], kb)
    assert len(verdicts) == 1
    assert verdicts[0].verdict == "ACCEPTED"
    assert verdicts[0].reward_score > 0
    assert "Polysemous" in verdicts[0].reason or "Alternative" in verdicts[0].reason
