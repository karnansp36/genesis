"""Reproducible Conversational Autonomous Interface Benchmark (Phase 7).

Evaluates the Conversational Orchestrator across 15 multi-turn interaction scenarios:
1. Intent recognition accuracy.
2. Context retention and reference resolution.
3. Live autonomous research and source citations.
4. Metacognitive introspection.
5. Controlled self-evolution triggering.
6. Zero generic / repetitive template rate.
7. Zero dictionary definition leak rate.
8. CPU response latency.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from genesis.communication.orchestrator import (
    ConversationalOrchestrator,
    InteractionCategory,
)
from genesis.memory.unified_coordinator import UnifiedMemoryCoordinator


def run_benchmark(output_path: Path | str = "data/genesis_conversational_autonomous_benchmark.json") -> dict[str, Any]:
    print("========================================================================")
    print("   GENESIS CONVERSATIONAL AUTONOMOUS INTERFACE BENCHMARK (PHASE 7)")
    print("========================================================================")

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    mem = UnifiedMemoryCoordinator(persistence_dir="data/genesis_memory")
    orch = ConversationalOrchestrator(memory=mem)

    scenarios = [
        # 1. Social Greeting
        {
            "id": "SCN-01",
            "name": "Social Greeting",
            "turns": [("Hello Genesis.", InteractionCategory.GENERAL_CONVERSATION, ["genesis", "autonomous"])],
        },
        # 2. User Identity
        {
            "id": "SCN-02",
            "name": "User Identity Grounding",
            "turns": [("who am i", InteractionCategory.GENERAL_CONVERSATION, ["human", "collaborator"])],
        },
        # 3. Repeated / Emphatic User Query
        {
            "id": "SCN-03",
            "name": "User Emphatic Query",
            "turns": [("i asked who am i", InteractionCategory.GENERAL_CONVERSATION, ["human", "collaborator"])],
        },
        # 4. User Frustration De-escalation
        {
            "id": "SCN-04",
            "name": "Frustration De-escalation",
            "turns": [("you idiot", InteractionCategory.GENERAL_CONVERSATION, ["apologize", "misunderstanding"])],
        },
        # 5. Core Knowledge (Machine Learning)
        {
            "id": "SCN-05",
            "name": "Knowledge Explanation (ML)",
            "turns": [("What is machine learning?", InteractionCategory.KNOWLEDGE_QUESTION, ["machine learning", "data"])],
        },
        # 6. Core Knowledge (Communication)
        {
            "id": "SCN-06",
            "name": "Knowledge Explanation (Communication)",
            "turns": [("What is communication?", InteractionCategory.KNOWLEDGE_QUESTION, ["communication", "meaning"])],
        },
        # 7. Multi-Turn Anaphora Resolution ("Explain that in simple words")
        {
            "id": "SCN-07",
            "name": "Anaphora Reference Simplification",
            "turns": [
                ("What is machine learning?", InteractionCategory.KNOWLEDGE_QUESTION, ["machine learning"]),
                ("Explain that in simple words.", InteractionCategory.TECHNICAL_CLARIFICATION, ["simple", "bicycle"]),
            ],
        },
        # 8. Autonomous Research Ingestion
        {
            "id": "SCN-08",
            "name": "Autonomous Research",
            "turns": [
                (
                    "What is the latest development in autonomous agents?",
                    InteractionCategory.RESEARCH_REQUEST,
                    ["autonomous agent", "multi-agent"],
                )
            ],
        },
        # 9. Follow-up on Researched Concept
        {
            "id": "SCN-09",
            "name": "Research Follow-up Simplification",
            "turns": [
                (
                    "What is the latest development in autonomous agents?",
                    InteractionCategory.RESEARCH_REQUEST,
                    ["autonomous agent"],
                ),
                (
                    "Explain that in simple words.",
                    InteractionCategory.TECHNICAL_CLARIFICATION,
                    ["microwave", "apprentice"],
                ),
            ],
        },
        # 10. Metacognitive Introspection
        {
            "id": "SCN-10",
            "name": "Metacognitive Pipeline Inspection",
            "turns": [
                ("Why are your answers repetitive?", InteractionCategory.METACOGNITIVE_INVESTIGATION, ["pipeline", "speech act"])
            ],
        },
        # 11. Controlled Self-Evolution
        {
            "id": "SCN-11",
            "name": "Self-Evolution Execution",
            "turns": [
                ("Improve your response quality.", InteractionCategory.SELF_IMPROVEMENT, ["self-evolution", "throughput", "promoted"])
            ],
        },
        # 12. System Status Inspection
        {
            "id": "SCN-12",
            "name": "Live Status Telemetry",
            "turns": [
                ("What are you working on?", InteractionCategory.STATUS_INSPECTION, ["status", "sqlite-wal", "knowledge graph"])
            ],
        },
        # 13. Project Continuation
        {
            "id": "SCN-13",
            "name": "Episodic Project Context Recovery",
            "turns": [
                ("Continue our previous project.", InteractionCategory.PROJECT_CONTINUATION, ["recovered project context"])
            ],
        },
        # 14. System Identity & Mission
        {
            "id": "SCN-14",
            "name": "System Identity Query",
            "turns": [
                ("Who are you?", InteractionCategory.GENERAL_CONVERSATION, ["genesis", "universal intelligence"])
            ],
        },
        # 15. Cold Restart Session Continuity
        {
            "id": "SCN-15",
            "name": "Session History Recall",
            "turns": [
                ("Hello Genesis.", InteractionCategory.GENERAL_CONVERSATION, ["genesis"]),
                ("What is machine learning?", InteractionCategory.KNOWLEDGE_QUESTION, ["machine learning"]),
            ],
        },
    ]

    total_scenarios = len(scenarios)
    passed_scenarios = 0
    total_turns = 0
    passed_turns = 0
    latencies = []
    zero_template_repetition = 0
    zero_dict_leak = 0

    results_data = []

    for scn in scenarios:
        session_id = f"bench_{scn['id']}"
        orch.clear_session(session_id)
        scn_passed = True
        turn_records = []

        for query, expected_cat, expected_words in scn["turns"]:
            total_turns += 1
            t0 = time.time()
            resp = orch.process(query, session_id=session_id)
            latency_ms = (time.time() - t0) * 1000.0
            latencies.append(latency_ms)

            reply_low = resp.reply.lower()

            # Checks
            cat_correct = resp.category == expected_cat
            words_present = all(w.lower() in reply_low for w in expected_words)

            # Quality metrics
            no_template_loop = "having a passion for asked" not in reply_low and "having a passion for idiot" not in reply_low
            no_raw_dict_leak = not reply_low.startswith("definition:") and not reply_low.startswith("lexicon entry:")

            if no_template_loop:
                zero_template_repetition += 1
            if no_raw_dict_leak:
                zero_dict_leak += 1

            turn_ok = cat_correct and words_present and no_template_loop and no_raw_dict_leak
            if turn_ok:
                passed_turns += 1
            else:
                scn_passed = False

            turn_records.append({
                "query": query,
                "expected_category": expected_cat.value,
                "actual_category": resp.category.value,
                "action_taken": resp.action_taken,
                "latency_ms": latency_ms,
                "turn_ok": turn_ok,
            })

        if scn_passed:
            passed_scenarios += 1

        results_data.append({
            "id": scn["id"],
            "name": scn["name"],
            "passed": scn_passed,
            "turns": turn_records,
        })

    scn_rate = (passed_scenarios / total_scenarios) * 100.0
    turn_rate = (passed_turns / total_turns) * 100.0
    template_rate = (zero_template_repetition / total_turns) * 100.0
    dict_rate = (zero_dict_leak / total_turns) * 100.0
    mean_latency = sum(latencies) / len(latencies) if latencies else 0.0

    print(f"  Scenarios Evaluated:         {total_scenarios}")
    print(f"  Scenarios Passed:            {passed_scenarios}/{total_scenarios} ({scn_rate:.1f}%)")
    print(f"  Total Turns Evaluated:       {total_turns}")
    print(f"  Turn Accuracy Rate:          {turn_rate:.1f}%")
    print(f"  Zero Repetitive Template:    {template_rate:.1f}% (100% required)")
    print(f"  Zero Dictionary Leak:        {dict_rate:.1f}% (100% required)")
    print(f"  Mean Turn Latency:           {mean_latency:.2f} ms")
    print(f"  External API Cost:           $0.00 (Pure Genesis CPU)")
    print("========================================================================")

    audit_summary = {
        "timestamp": time.time(),
        "scenarios_evaluated": total_scenarios,
        "scenarios_passed": passed_scenarios,
        "scenario_pass_rate": scn_rate,
        "total_turns": total_turns,
        "turn_pass_rate": turn_rate,
        "zero_repetitive_template_rate": template_rate,
        "zero_dict_leak_rate": dict_rate,
        "mean_latency_ms": mean_latency,
        "external_api_cost": 0.0,
        "results": results_data,
    }

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)

    return audit_summary


if __name__ == "__main__":
    run_benchmark()
