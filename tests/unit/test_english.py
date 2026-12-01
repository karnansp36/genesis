"""Unit tests for the English Language & Knowledge learner."""

from genesis.domains.english import EnglishLanguageLearner


def test_english_relation_extraction() -> None:
    text = (
        "A dog is an animal. Dogs have fur. Dogs can bark. "
        "Python is a programming language. Python has libraries. Python can automate tasks."
    )
    learner = EnglishLanguageLearner()
    report = learner.learn_from_text(text)

    assert report.sentences_analyzed >= 4
    assert report.words_learned > 10

    # Check relation types
    predicates = [r.predicate for r in report.extracted_relations]
    assert "is_a" in predicates
    assert "has_property" in predicates
    assert "can_perform" in predicates

    # Check specific definitions
    assert report.definitions.get("dog") == "animal"
    assert report.definitions.get("python") == "programming" or "language" in report.vocabulary


def test_empty_english_input() -> None:
    learner = EnglishLanguageLearner()
    report = learner.learn_from_text("")
    assert report.words_learned == 0
    assert report.sentences_analyzed == 0
    assert len(report.extracted_relations) == 0
