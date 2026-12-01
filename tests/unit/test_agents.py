"""Unit tests for Multi-Agent Continuous Epistemic Learning System."""

from __future__ import annotations

from genesis.domains.english import SemanticRelation
from genesis.research.agents import (
    CandidateFinding,
    ExplorerAgent,
    ResearcherAgent,
    ResearchTask,
    ReviewerJudge,
    RewardEngine,
)
from genesis.research.cleaner import filter_clean_sentences, is_clean_informative_sentence


def test_cleaner_filters_boilerplate() -> None:
    boilerplate_1 = "You can still log in below"
    boilerplate_2 = "Click here to accept cookies and privacy policy"
    boilerplate_3 = "You can search selected text with Bing, Delete"

    assert not is_clean_informative_sentence(boilerplate_1)
    assert not is_clean_informative_sentence(boilerplate_2)
    assert not is_clean_informative_sentence(boilerplate_3)

    valid_sentence = "Communication is an essential skill for human collaboration."
    assert is_clean_informative_sentence(valid_sentence)


def test_filter_clean_sentences() -> None:
    text = (
        "Communication is an essential skill for collaboration. "
        "You can still log in below. "
        "Active listening improves mutual comprehension. "
        "Click here to subscribe."
    )
    clean = filter_clean_sentences(text)
    assert len(clean) == 2
    assert "Communication is an essential skill for collaboration." in clean
    assert "Active listening improves mutual comprehension." in clean


def test_explorer_agent_task_generation() -> None:
    explorer = ExplorerAgent()
    kb = {
        "english_knowledge": {
            "definitions": {"communication": "exchange of information"},
            "relations": [
                {
                    "subject": "communication",
                    "predicate": "has_property",
                    "object_val": "feedback",
                }
            ],
            "vocabulary": ["listening", "clarity"],
        }
    }

    task = explorer.generate_next_task(kb, current_goal="English")
    assert isinstance(task, ResearchTask)
    assert len(task.subject) > 0
    assert len(task.hypothesis) > 0

    # Ensure subsequent tasks continue to be generated without stopping
    task2 = explorer.generate_next_task(kb)
    assert isinstance(task2, ResearchTask)
    assert task2.subject != ""


def test_researcher_agent_fallback() -> None:
    researcher = ResearcherAgent()
    task = ResearchTask(
        hypothesis="What are the mechanisms of communication?",
        subject="communication",
    )
    findings = researcher.investigate(task)
    assert isinstance(findings, list)
    assert len(findings) > 0
    assert any(f.relation.subject == "communication" for f in findings)


def test_reviewer_judge_and_reward_engine() -> None:
    judge = ReviewerJudge()
    reward_engine = RewardEngine()

    kb = {
        "english_knowledge": {
            "definitions": {"science": "systematic knowledge"},
            "relations": [],
        }
    }
    task = ResearchTask(
        hypothesis="What is science?",
        subject="science",
    )

    # 1. Valid consensus finding
    valid_rel = SemanticRelation(
        subject="science",
        predicate="is_a",
        object_val="systematic",
        source_sentence="Science is a systematic method of inquiry.",
    )
    finding1 = CandidateFinding(
        relation=valid_rel,
        source_count=2,
        sources=["Source A", "Source B"],
        consensus=True,
    )

    # 2. Invalid pronoun finding
    invalid_rel = SemanticRelation(
        subject="you",
        predicate="can_perform",
        object_val="login",
        source_sentence="You can login below.",
    )
    finding2 = CandidateFinding(
        relation=invalid_rel,
        source_count=1,
        sources=["Web UI"],
        consensus=False,
    )

    # 3. Contradiction finding
    contradiction_rel = SemanticRelation(
        subject="science",
        predicate="is_a",
        object_val="superstition",
        source_sentence="Science is superstition.",
    )
    finding3 = CandidateFinding(
        relation=contradiction_rel,
        source_count=1,
        sources=["False Source"],
        consensus=False,
    )

    verdicts = judge.evaluate(task, [finding1, finding2, finding3], kb)
    assert len(verdicts) == 3

    v1, v2, v3 = verdicts[0], verdicts[1], verdicts[2]
    assert v1.verdict == "ACCEPTED"
    assert v1.reward_score == 1.0

    assert v2.verdict == "REJECTED"
    assert v2.reward_score == -0.5

    assert v3.verdict == "CONTRADICTION"
    assert v3.reward_score == -1.0

    delta = reward_engine.score(verdicts)
    assert delta == -0.5  # 1.0 - 0.5 - 1.0
    summary = reward_engine.get_summary()
    assert summary["total_accepted"] == 1
    assert summary["total_rejected"] == 1
    assert summary["total_contradictions"] == 1
