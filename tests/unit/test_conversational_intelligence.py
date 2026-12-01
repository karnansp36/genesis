"""Unit tests verifying the 5-layer conversational intelligence and failure-mode fixes."""

from __future__ import annotations

from genesis.reasoning.dialogue import HumanDialogueEngine, choose_article, clean_grammatical_fragment


def test_phonetic_articles() -> None:
    assert choose_article("essential") == "an"
    assert choose_article("concept") == "a"
    assert choose_article("apple") == "an"
    assert choose_article("banana") == "a"


def test_clean_grammatical_fragment() -> None:
    assert clean_grammatical_fragment("it is a essential") == "it is an essential component"
    assert "serves to be" in clean_grammatical_fragment("can perform be")


def test_capability_intent_not_dictionary_lookup() -> None:
    engine = HumanDialogueEngine()
    kb = {
        "english_knowledge": {
            "vocabulary": ["english", "dialogue"],
            "definitions": {"english": "spinning motion given to a ball"},
            "relations": [],
        }
    }
    # User asks if AURA knows English
    reply = engine.respond("Do you know English?", kb, current_goal="English Communication")
    assert "Yes, I can communicate in English" in reply
    assert "spinning motion" not in reply


def test_what_is_english_disambiguated() -> None:
    engine = HumanDialogueEngine()
    kb = {
        "english_knowledge": {
            "vocabulary": ["english"],
            "definitions": {"english": "spinning motion given to a ball"},
            "relations": [],
        }
    }
    reply = engine.respond("What is English?", kb, current_goal="English Communication")
    # Should select language sense, not spinning motion
    assert "language" in reply.lower()
    assert "spinning" not in reply.lower()


def test_explain_concepts_meta_explanation() -> None:
    engine = HumanDialogueEngine()
    kb = {"english_knowledge": {"vocabulary": ["concept"], "definitions": {"concept": "a general notion"}, "relations": []}}
    reply = engine.respond("Explain concepts", kb, current_goal="English Communication")
    assert "concept is a verified mental model" in reply or "living concept network" in reply


def test_feedback_error_correction() -> None:
    engine = HumanDialogueEngine()
    kb = {
        "english_knowledge": {
            "vocabulary": ["english"],
            "definitions": {"english": "spinning motion"},
            "relations": [],
        }
    }

    # First turn
    engine.respond("What is English?", kb, current_goal="General Knowledge")

    # User corrects AURA
    correction = "No, English is a major world language for communication."
    reply = engine.respond(correction, kb, current_goal="General Knowledge")

    assert "apologize" in reply.lower() or "thank you for correcting" in reply.lower()
    assert "english" in kb["english_knowledge"]["definitions"]
    assert "world language" in kb["english_knowledge"]["definitions"]["english"].lower()


def test_repeated_question_adaptation() -> None:
    engine = HumanDialogueEngine()
    kb = {
        "english_knowledge": {
            "vocabulary": ["dialogue"],
            "definitions": {"dialogue": "conversation between two or more people"},
            "relations": [{"subject": "dialogue", "predicate": "can_perform", "object_val": "exchange perspectives"}],
        }
    }

    # First ask
    reply1 = engine.respond("What is dialogue?", kb, current_goal="Communication")

    # Repeated ask
    reply2 = engine.respond("What is dialogue?", kb, current_goal="Communication")

    assert reply1 != reply2
    assert "notice you asked about" in reply2 or "different angle" in reply2
