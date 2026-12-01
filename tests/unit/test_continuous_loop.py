"""Integration test for the Continuous Autonomous Learning Pipeline."""

from __future__ import annotations

from typing import Any

from genesis.reasoning.qa import answer_question
from genesis.research.agents import (
    ExplorerAgent,
    ResearcherAgent,
    ResearchTask,
    ReviewerJudge,
    RewardEngine,
)


def test_continuous_agent_chaining() -> None:
    kb: dict[str, Any] = {
        "total_tasks_solved": 3,
        "concepts": {},
        "english_knowledge": {
            "vocabulary": ["communication", "listening", "clarity"],
            "relations": [
                {
                    "subject": "communication",
                    "predicate": "has_property",
                    "object_val": "listening",
                    "confidence": 0.95,
                    "source_sentence": "Communication requires listening.",
                }
            ],
            "definitions": {"communication": "exchange of information"},
        },
    }

    explorer = ExplorerAgent()
    researcher = ResearcherAgent()
    judge = ReviewerJudge()
    reward_engine = RewardEngine()

    # Cycle 1: Explorer generates hypothesis
    task1 = explorer.generate_next_task(kb, current_goal="Communication")
    assert isinstance(task1, ResearchTask)
    assert task1.subject != ""

    findings1 = researcher.investigate(task1)
    assert len(findings1) > 0

    verdicts1 = judge.evaluate(task1, findings1, kb)
    reward_engine.score(verdicts1)
    assert len(verdicts1) > 0
    assert reward_engine.total_evaluated > 0

    # Ingest accepted into kb
    eng: dict[str, Any] = kb["english_knowledge"]
    relations_list: list[dict[str, Any]] = eng["relations"]
    definitions_map: dict[str, Any] = eng["definitions"]
    for v in verdicts1:
        if v.verdict == "ACCEPTED":
            relations_list.append(v.relation.model_dump())
            if v.relation.predicate == "is_a":
                definitions_map[v.relation.subject] = v.relation.object_val

    # Cycle 2: Explorer chains to next concept from relations or queue
    task2 = explorer.generate_next_task(kb)
    assert isinstance(task2, ResearchTask)
    assert task2.task_id != task1.task_id

    # Verify Q&A engine can ground queries in the expanded knowledge base
    resp_name = answer_question("What is your name?", kb)
    assert resp_name.found is True
    assert "Genesis" in resp_name.answer or "AURA" in resp_name.answer

    resp_summary = answer_question("What have you learned?", kb)
    assert resp_summary.found is True
    assert "communication" in resp_summary.answer.lower()
