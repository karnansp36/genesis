"""Repeatable Deep Multi-Turn Benchmark for Genesis Conversational Intelligence.

Inspired by Meta's BlendedSkillTalk, EmpatheticDialogues, and Confident AI's DeepEval.
Evaluates 10 realistic multi-turn human conversation scenarios spanning:
1. Casual Rapport & Check-In
2. Emotional Disclosure & Empathy (EmpatheticDialogues)
3. Socratic Pedagogical Tutoring (Analogies & Guiding Scaffolding)
4. Professional & Technical Argumentation (Toulmin Model)
5. Pragmatics, Indirect Speech Acts, & Playful Banter
6. Anaphoric Reference Resolution & Discourse Stack
7. Physical Embodiment Boundary & Virtual Assistance
8. Conversational Error Correction & Epistemic Alignment
9. Philosophical Inquiry & Technological Ethics
10. Conversational Repair & Disambiguation
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from genesis.communication.gateway import CommunicationGateway


SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "scenario_01_casual_rapport",
        "name": "Casual Rapport & Check-in",
        "description": "Natural human check-in, presence verification, and conversational closure.",
        "turns": [
            ("Hello! How are you doing today?", ["doing well", "great", "ready to talk", "explore"]),
            ("I was just relaxing and listening to music.", ["music", "song", "listen", "melody", "variety"]),
            ("Thanks for the nice chat, talk to you later!", ["goodbye", "pleasure", "wonderful", "later", "take care", "welcome", "glad to help"]),
        ],
    },
    {
        "id": "scenario_02_empathetic_appraisal",
        "name": "Emotional Disclosure & Empathetic Appraisal",
        "description": "User shares deep exhaustion and burnout; tests situation appraisal and active listening.",
        "turns": [
            ("I am feeling completely exhausted and burned out from work.", ["rest", "recharge", "demanding", "exhausting", "empty", "hard"]),
            ("Yeah, I had three back-to-back project deadlines this week.", ["deadline", "project", "pressure", "break", "step at a time"]),
        ],
    },
    {
        "id": "scenario_03_socratic_tutoring",
        "name": "Socratic Pedagogical Scaffolding",
        "description": "User requests explanation of an intricate concept; verifies intuitive analogy and guiding questions.",
        "turns": [
            ("Can you explain recursion to me? I don't really understand it.", ["nesting dolls", "mirrors", "base case", "calls itself"]),
            ("What would happen if there is no base case?", ["infinite", "stop", "loop", "error", "stack overflow", "forever"]),
        ],
    },
    {
        "id": "scenario_04_toulmin_argumentation",
        "name": "Professional & Technical Argumentation",
        "description": "Intellectual debate evaluating static vs dynamic typing using the Toulmin argument model.",
        "turns": [
            ("What do you think about static typing versus dynamic typing?", ["compile-time", "error", "proponents", "on the other hand", "dynamic", "balance", "perspective"]),
        ],
    },
    {
        "id": "scenario_05_pragmatics_and_banter",
        "name": "Pragmatics, Indirect Speech Acts & Banter",
        "description": "Tests handling of humorous teases (Skynet) and indirect speech acts.",
        "turns": [
            ("Be honest with me, are you Skynet preparing to take over?", ["skynet", "overlords", "world domination", "autonomous", "learning"]),
            ("Can you make a fresh espresso for me?", ["physical", "body", "hands", "espresso", "brew", "recipe"]),
        ],
    },
    {
        "id": "scenario_06_anaphora_and_topics",
        "name": "Anaphoric Reference & Topic Continuity",
        "description": "Resolving pronouns ('it', 'that') across turns and clean topic shifts.",
        "turns": [
            ("Tell me about quantum computing.", ["quantum", "qubit", "superposition"]),
            ("What are the advantages of it?", ["quantum", "speedup", "complexity", "qubit"]),
            ("Anyway, on another note, tell me about tea.", ["tea", "steep", "leaves", "water"]),
            ("How do you brew it?", ["tea", "steeping", "temperature", "water", "brew"]),
        ],
    },
    {
        "id": "scenario_07_physical_boundary",
        "name": "Honest Embodiment & Helpful Software Guidance",
        "description": "Testing boundary honesty regarding non-biological existence with constructive help.",
        "turns": [
            ("Can you open the door for me?", ["physically", "software", "body", "assistance", "help"]),
        ],
    },
    {
        "id": "scenario_08_error_correction",
        "name": "Epistemic Correction & Learning",
        "description": "User points out a correction; system gracefully revises understanding.",
        "turns": [
            ("Actually, that explanation missed an important nuance.", ["thank you", "appreciate", "clarify", "correct", "precision"]),
        ],
    },
    {
        "id": "scenario_09_philosophical_inquiry",
        "name": "Philosophical Inquiry & AI Ethics",
        "description": "Discussion on ethical boundaries and societal impact of autonomous intelligence.",
        "turns": [
            ("Do you think artificial intelligence will replace human creativity?", ["perspective", "augmentation", "human", "creativity", "tools", "challenge", "balance"]),
        ],
    },
    {
        "id": "scenario_10_clarification_and_repair",
        "name": "Conversational Repair & Disambiguation",
        "description": "User asks for clarification; system rephrases with intuitive simplicity.",
        "turns": [
            ("Could you clarify what you mean by that?", ["simpler", "everyday", "intuitive", "core idea", "clarify"]),
        ],
    },
]


def run_conversational_intelligence_benchmark() -> dict[str, Any]:
    """Execute complete 10-scenario multi-turn conversational benchmark."""
    gateway = CommunicationGateway()
    scenario_results: list[dict[str, Any]] = []

    total_turns = 0
    passed_turns = 0
    total_latency_ms = 0.0
    leak_count = 0
    quality_scores: list[float] = []

    start_bench = time.time()

    for sc in SCENARIOS:
        gateway.reset_session()
        sc_name = sc["name"]
        sc_turns = sc["turns"]
        turn_logs = []
        sc_passed = True

        for turn_idx, (user_msg, expected_keywords) in enumerate(sc_turns, 1):
            total_turns += 1
            t_start = time.time()
            reply = gateway.process(user_msg)
            elapsed_ms = (time.time() - t_start) * 1000.0
            total_latency_ms += elapsed_ms

            trace = gateway.get_pipeline_trace()
            quality = trace["evaluation"]["quality_score"]
            has_leak = trace["evaluation"]["dict_leak"]
            if has_leak:
                leak_count += 1

            quality_scores.append(quality)

            # Check expected semantic keywords
            reply_lower = reply.lower()
            matched = any(kw.lower() in reply_lower for kw in expected_keywords)
            if not matched or has_leak:
                sc_passed = False

            if matched and not has_leak and quality >= 0.70:
                passed_turns += 1

            turn_logs.append({
                "turn": turn_idx,
                "user_msg": user_msg,
                "genesis_reply": reply,
                "quality_score": quality,
                "latency_ms": round(elapsed_ms, 2),
                "keyword_matched": matched,
            })

        scenario_results.append({
            "id": sc["id"],
            "name": sc_name,
            "passed": sc_passed,
            "turns_count": len(sc_turns),
            "turn_logs": turn_logs,
        })

    total_bench_time = time.time() - start_bench
    mean_latency = total_latency_ms / total_turns if total_turns else 0.0
    turn_pass_rate = (passed_turns / total_turns) * 100.0 if total_turns else 100.0
    mean_quality = (sum(quality_scores) / len(quality_scores)) * 100.0 if quality_scores else 100.0
    leak_rate = (leak_count / total_turns) * 100.0 if total_turns else 0.0

    benchmark_summary = {
        "timestamp": time.time(),
        "total_scenarios": len(SCENARIOS),
        "passed_scenarios": sum(1 for s in scenario_results if s["passed"]),
        "total_turns": total_turns,
        "passed_turns": passed_turns,
        "turn_pass_rate": round(turn_pass_rate, 1),
        "mean_quality_score": round(mean_quality, 1),
        "zero_dictionary_leak_rate": round(100.0 - leak_rate, 1),
        "mean_turn_latency_ms": round(mean_latency, 2),
        "total_benchmark_time_sec": round(total_bench_time, 2),
        "api_cost_usd": 0.0,
        "scenario_details": scenario_results,
    }

    # Save benchmark results to disk
    out_path = Path("data/genesis_conversational_intelligence_benchmark.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_summary, f, indent=2)

    return benchmark_summary


if __name__ == "__main__":
    report = run_conversational_intelligence_benchmark()
    print("=" * 72)
    print("   GENESIS COMPLETE CONVERSATIONAL INTELLIGENCE BENCHMARK")
    print("=" * 72)
    print(f"  Scenarios Evaluated:         {report['total_scenarios']}")
    print(f"  Scenarios Passed:            {report['passed_scenarios']}/{report['total_scenarios']} ({report['passed_scenarios']/report['total_scenarios']*100:.1f}%)")
    print(f"  Turns Evaluated:             {report['total_turns']}")
    print(f"  Turn Pass Rate:              {report['turn_pass_rate']}%")
    print(f"  Mean Conversational Quality: {report['mean_quality_score']}%")
    print(f"  Zero-Dictionary-Leak Rate:   {report['zero_dictionary_leak_rate']}% (100% required)")
    print(f"  Mean Turn Latency:           {report['mean_turn_latency_ms']} ms (CPU)")
    print(f"  External API Cost:           ${report['api_cost_usd']:.2f}")
    print("=" * 72)
