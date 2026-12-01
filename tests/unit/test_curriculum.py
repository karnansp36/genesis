"""Unit tests for the generalized syllabus and curriculum generator."""

from genesis.research.curriculum import build_syllabus
from genesis.research.search import sanitize_query


def test_generalized_query_sanitizer() -> None:
    raw = "learn more about english vocabulary, grammer, etc.."
    cleaned = sanitize_query(raw)
    assert "learn" not in cleaned
    assert "about" not in cleaned
    assert "etc" not in cleaned
    assert "vocabulary" in cleaned


def test_generalized_syllabus_any_domain() -> None:
    topics = [
        "English Communication and Vocabulary",
        "Quantum Computing",
        "Cellular Biology",
    ]

    for topic in topics:
        syl = build_syllabus(topic)
        assert len(syl.modules) == 6
        assert syl.modules[0].module_id == 1
        assert "Foundations" in syl.modules[0].title
        assert "Applications" in syl.modules[5].title
        assert len(syl.modules[0].focus_concepts) > 0
