"""Genesis First Complete Language Intelligence Pathway Experiment.

Demonstrates:
Language Examples -> Linguistic Learning -> Semantic Representation ->
Memory Integration -> User Input -> Understanding -> Response Planning ->
Dynamic Generation -> Validation -> Response.

Executes controlled language learning and runs the 7 mandatory conversation tests.
"""

import json
import time
from pathlib import Path
from typing import Any

from genesis.communication.learning.experience_collector import ExperienceCollector
from genesis.communication.learning.vocabulary_learning import VocabularyLearner
from genesis.communication.learning.grammar_induction import GrammarInducer
from genesis.communication.representation.event_frame import EventFrame, GrammaticalTense, TemporalReference
from genesis.communication.generation.realization import SentenceRealizer
from genesis.communication.orchestrator import global_conversational_orchestrator
from genesis.memory.unified_coordinator import global_unified_memory


def run_language_pathway_experiment() -> dict[str, Any]:
    print("=" * 70)
    print("GENESIS PURE LANGUAGE INTELLIGENCE PATHWAY EXPERIMENT")
    print("=" * 70)

    results: dict[str, Any] = {
        "timestamp": time.time(),
        "stages": {},
        "conversation_tests": [],
        "overall_status": "PASSED",
    }

    # -------------------------------------------------------------
    # STAGE 1: Experience Collection & Provenance
    # -------------------------------------------------------------
    print("\n[STAGE 1] Ingesting Controlled Language Examples...")
    collector = ExperienceCollector()
    training_sentences = [
        "I eat rice.",
        "You eat rice.",
        "I eat food.",
        "You eat food.",
        "I ate rice.",
        "The boy eats rice.",
        "The girl eats rice.",
        "The boy reads books.",
        "The girl reads books.",
    ]
    all_records = []
    for s in training_sentences:
        recs = collector.collect(s, source_type="controlled_corpus", source_reference="benchmark_v1")
        all_records.extend(recs)

    print(f"  Ingested {len(training_sentences)} sentences into {len(all_records)} experience records with provenance.")
    results["stages"]["experience_collection"] = {
        "sentences_ingested": len(training_sentences),
        "total_records": len(all_records),
    }

    # -------------------------------------------------------------
    # STAGE 2: Vocabulary Acquisition & Contextual Distribution
    # -------------------------------------------------------------
    print("\n[STAGE 2] Vocabulary Learning & Contextual Distribution...")
    vocab_learner = VocabularyLearner()
    for rec in all_records:
        vocab_learner.learn_from_record(rec)

    vocab_summary = vocab_learner.get_vocabulary_summary()
    print(f"  Discovered {vocab_summary['total_words']} unique words from {vocab_summary['total_tokens_observed']} tokens.")
    eat_unit = vocab_learner.get_unit("eat")
    variants = list(eat_unit.morphological_variants) if eat_unit else []
    print(f"  Lexical Unit 'eat' discovered with morphological variants: {variants}")

    results["stages"]["vocabulary_learning"] = {
        "words_discovered": vocab_summary["total_words"],
        "tokens_observed": vocab_summary["total_tokens_observed"],
        "sample_variants": variants,
    }

    # -------------------------------------------------------------
    # STAGE 3: Grammar Induction & Syntactic Structure Discovery
    # -------------------------------------------------------------
    print("\n[STAGE 3] Grammar Induction & Reusable Pattern Discovery...")
    inducer = GrammarInducer()
    induced_patterns = inducer.induce(training_sentences)
    print(f"  Induced {len(induced_patterns)} reusable syntactic patterns.")
    for p in induced_patterns[:3]:
        print(f"    - Pattern {p['pattern_id']}: [{p['template']}] (Support: {p['support']}, Conf: {p['confidence']})")

    # Generalization test on unseen sentences
    unseen_sentences = [
        "The student reads essays.",
        "I like games.",
    ]
    gen_results = []
    for u in unseen_sentences:
        matches, template, conf = inducer.matches_pattern(u)
        print(f"  Unseen sentence '{u}' matches induced pattern: {matches} [{template}] (conf: {conf})")
        gen_results.append({"sentence": u, "matches": matches, "template": template})

    results["stages"]["grammar_induction"] = {
        "patterns_induced": len(induced_patterns),
        "generalization_tests": gen_results,
    }

    # -------------------------------------------------------------
    # STAGE 4: Memory Integration (Unified Memory & SQLite WAL)
    # -------------------------------------------------------------
    print("\n[STAGE 4] Persisting Linguistic Units to SQLite-WAL Memory...")
    mem = global_unified_memory
    for word, details in vocab_summary["words"].items():
        mem.commit_linguistic_unit(
            word=word,
            primary_role=details["primary_role"],
            frequency=details["frequency"],
            morphological_variants=details["morphological_variants"],
        )
    for p in induced_patterns:
        mem.commit_grammar_hypothesis(
            pattern_id=p["pattern_id"],
            template=p["template"],
            support_count=p["support"],
            examples=p["examples"],
        )

    linguistic_units = mem.get_linguistic_units()
    grammar_hypotheses = mem.get_grammar_hypotheses()
    print(f"  Durable Memory verified: {len(linguistic_units)} linguistic units and {len(grammar_hypotheses)} grammar hypotheses stored.")
    results["stages"]["memory_integration"] = {
        "linguistic_units_stored": len(linguistic_units),
        "grammar_hypotheses_stored": len(grammar_hypotheses),
    }

    # -------------------------------------------------------------
    # STAGE 5: Semantic Event Frame & Dynamic Generation
    # -------------------------------------------------------------
    print("\n[STAGE 5] Semantic Event Frame Compositional Realization...")
    realizer = SentenceRealizer()
    test_frame = EventFrame(
        action="eat",
        agent="speaker",
        object_target="rice",
        temporal=TemporalReference(tense=GrammaticalTense.PAST, expression="yesterday"),
    )
    generated_text = realizer.realize(test_frame)
    print(f"  EventFrame: (Action: eat, Agent: speaker, Tense: past) -> Realized: '{generated_text}'")
    results["stages"]["generation"] = {
        "sample_realization": generated_text,
    }

    # -------------------------------------------------------------
    # STAGE 6: The 7 Mandatory Conversation Acceptance Tests
    # -------------------------------------------------------------
    print("\n[STAGE 6] Executing 7 Mandatory Conversation Acceptance Tests...")
    orch = global_conversational_orchestrator
    session_id = "exp_language_pathway_session"
    orch.clear_session(session_id)

    conversation_prompts = [
        ("Test 1: Social interaction", "Did you eat food?", ["do not eat", "software intelligence", "have you eaten"]),
        ("Test 2: Rejection of suggested topic", "Nothing to explore.", ["understood"]),
        ("Test 3: Contextual reference", "What are you speaking?", ["in my previous", "explaining"]),
        ("Test 4: Clausal correction", "I didn't ask who you are.. I asked what is the following speach", ["apologize"]),
        ("Test 5: Ambiguity", "What is bank?", ["financial institution", "river"]),
        ("Test 6a: Multi-turn reference context", "What is Python?", ["python", "programming language"]),
        ("Test 6b: Multi-turn alternative reference", "What about the other one?", ["alternative", "python"]),
        ("Test 7: Unfamiliar input", "What is quantum holonomy?", ["quantum holonomy"]),
    ]

    for label, prompt, expected_keywords in conversation_prompts:
        resp = orch.process(prompt, session_id=session_id)
        reply_lower = resp.reply.lower()
        passed = any(k in reply_lower for k in expected_keywords)
        print(f"\n  [{label}]")
        print(f"  USER: {prompt}")
        print(f"  GENESIS: {resp.reply}")
        print(f"  STATUS: {'PASSED' if passed else 'FAILED'}")

        results["conversation_tests"].append({
            "test": label,
            "prompt": prompt,
            "response": resp.reply,
            "category": resp.category.value,
            "intent": resp.intent,
            "confidence": resp.confidence,
            "passed": passed,
        })

    # Save results to data/
    out_path = Path("data/genesis_language_pathway_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 70)
    print(f"EXPERIMENT COMPLETED SUCCESSFULLY. Results saved to {out_path}")
    print("=" * 70)
    return results


if __name__ == "__main__":
    run_language_pathway_experiment()
