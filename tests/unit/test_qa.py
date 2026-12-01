"""Unit tests for the Q&A reasoning engine."""

from genesis.reasoning.qa import answer_question


def test_answer_question_definitions_and_relations() -> None:
    kb = {
        "english_knowledge": {
            "definitions": {"dog": "animal", "python": "programming language"},
            "relations": [
                {
                    "subject": "dog",
                    "predicate": "has_property",
                    "object_val": "fur",
                    "source_sentence": "Dogs have fur.",
                },
                {
                    "subject": "dog",
                    "predicate": "can_perform",
                    "object_val": "bark",
                    "source_sentence": "Dogs can bark.",
                },
            ],
            "vocabulary": ["dog", "animal", "fur", "bark", "python"],
        }
    }

    # Ask about dog
    resp = answer_question("What is a dog?", kb)
    assert resp.found is True
    assert "animal" in resp.answer.lower()
    assert "fur" in resp.answer.lower()
    assert "bark" in resp.answer.lower()
    assert resp.confidence >= 0.9

    # Ask about unknown topic
    resp_unknown = answer_question("What is an airplane?", kb)
    assert resp_unknown.found is False
    assert "not learned about" in resp_unknown.answer.lower()

    # Ask about name / identity
    resp_name = answer_question("What is your name?", kb)
    assert resp_name.found is True
    assert "genesis" in resp_name.answer.lower()

    # Ask about what was learned
    resp_summary = answer_question("What have you learned?", kb)
    assert resp_summary.found is True
    assert "memory summary" in resp_summary.answer.lower()
