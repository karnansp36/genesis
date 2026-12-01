"""Main CLI entrypoint for running Genesis experiments, tests, demos, and continuous learning."""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Any

from genesis.domains.symbol_world import PRIMITIVE_REGISTRY
from genesis.learning.dsl import Program
from experiments.exp001.runner import run_experiment_suite, run_single_task

KNOWLEDGE_BASE_PATH = Path("data/knowledge_base.json")


def load_knowledge_base() -> dict[str, Any]:
    """Load the persistent knowledge base of learned concepts."""
    if KNOWLEDGE_BASE_PATH.exists():
        try:
            with open(KNOWLEDGE_BASE_PATH, encoding="utf-8") as f:
                data: dict[str, Any] = json.load(f)
                return data
        except Exception:
            pass
    return {"total_tasks_solved": 0, "concepts": {}}


def save_learned_concept(discovered_primitives: list[str], held_out_acc: float) -> None:
    """Save a newly verified concept/rule into the persistent knowledge base."""
    KNOWLEDGE_BASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    kb = load_knowledge_base()

    kb["total_tasks_solved"] += 1
    prog = Program(primitives=discovered_primitives)
    concept_key = " -> ".join(discovered_primitives) if discovered_primitives else "identity"

    if concept_key not in kb["concepts"]:
        kb["concepts"][concept_key] = {
            "name": f"learned_skill_{len(kb['concepts']) + 1}",
            "primitives": discovered_primitives,
            "times_discovered": 1,
            "average_accuracy": held_out_acc,
            "executable_python_code": prog.to_python_code(f"skill_{len(kb['concepts']) + 1}"),
        }
    else:
        entry = kb["concepts"][concept_key]
        entry["times_discovered"] += 1
        # Running average of accuracy
        prev_acc = entry["average_accuracy"]
        n = entry["times_discovered"]
        entry["average_accuracy"] = ((prev_acc * (n - 1)) + held_out_acc) / n

    with open(KNOWLEDGE_BASE_PATH, "w", encoding="utf-8") as f:
        json.dump(kb, f, indent=2)


def print_banner() -> None:
    print("=" * 65)
    print("   GENESIS: Autonomous Universal Learning Intelligence")
    print("=" * 65)


def inspect_knowledge_base() -> None:
    """Display all concepts, rules, and compiled code learned by the system."""
    print_banner()
    print("Mode: Inspecting Persistent Knowledge Base (Procedural Memory)")
    print(f"Storage File: {KNOWLEDGE_BASE_PATH.resolve()}")
    print("-" * 65)

    kb = load_knowledge_base()
    concepts = kb.get("concepts", {})
    total_solved = kb.get("total_tasks_solved", 0)

    if not concepts:
        print("\nNo concepts learned yet! Run `python -m genesis` first to start learning.")
        return

    print(f"\nTotal Tasks Solved & Mastered: {total_solved}")
    print(f"Total Unique Reusable Skills Acquired: {len(concepts)}\n")
    print("=" * 65)

    for idx, (rule_key, info) in enumerate(concepts.items(), 1):
        print(f"Skill #{idx}: {info['name'].upper()}")
        print(f"  • Composition Rule  : {rule_key}")
        print(f"  • Times Discovered  : {info['times_discovered']} times")
        print(f"  • Generalization Acc: {info['average_accuracy'] * 100:.1f}%")
        print("  • Compiled Executable Python Code:")
        code_lines = info["executable_python_code"].split("\n")
        for line in code_lines:
            print(f"      {line}")
        print("-" * 65)


def run_continuous_learning_loop(delay_seconds: float = 0.5) -> None:
    """Run an ongoing, non-stop learning loop until stopped by the user (Ctrl + C)."""
    print_banner()
    print("Mode: Continuous Autonomous Learning Loop")
    print("The system will continuously generate new tasks and learn them.")
    print("Every solved concept is saved permanently to data/knowledge_base.json")
    print("To STOP at any time, press [ Ctrl + C ]")
    print("-" * 65)

    primitives = list(PRIMITIVE_REGISTRY.keys())
    task_count = 0
    total_queries = 0
    total_accuracy = 0.0
    start_time = time.time()

    try:
        while True:
            task_count += 1
            depth = random.choice([1, 2])
            chosen_prims = random.sample(primitives, k=depth)
            seed = random.randint(1000, 99999)

            print(f"\n[Task #{task_count}] Hidden target: {' -> '.join(chosen_prims)}")

            res = run_single_task(chosen_prims, seed=seed, use_active_selection=True)

            discovered_str = " -> ".join(res["discovered_program"])
            status = "SOLVED" if res["solved"] else "FAILED"
            total_queries += res["experiments_used"]
            total_accuracy += res["held_out_accuracy"]

            if res["solved"] and res["discovered_program"]:
                save_learned_concept(res["discovered_program"], res["held_out_accuracy"])

            acc_pct = res["held_out_accuracy"] * 100
            print(
                f"   Status: [{status}] | Discovered: {discovered_str} | "
                f"Queries: {res['experiments_used']} | Held-out: {acc_pct:.1f}%"
            )

            avg_acc = (total_accuracy / task_count) * 100
            elapsed = time.time() - start_time
            print(
                f"   Stats: {task_count} tasks solved | "
                f"Avg Acc: {avg_acc:.1f}% | "
                f"Total Queries: {total_queries} | "
                f"Running: {elapsed:.1f}s"
            )

            time.sleep(delay_seconds)

    except KeyboardInterrupt:
        print("\n" + "=" * 65)
        print(" [STOPPED] Stop signal received (Ctrl+C). Clean shutdown.")
        elapsed = time.time() - start_time
        avg_acc = (total_accuracy / max(1, task_count)) * 100
        kb = load_knowledge_base()
        print(" Summary of run:")
        print(f"   • Total tasks completed : {task_count}")
        print(f"   • Unique skills learned : {len(kb.get('concepts', {}))}")
        print(f"   • Overall held-out acc  : {avg_acc:.1f}%")
        print(f"   • Total queries used    : {total_queries}")
        print(f"   • Total execution time  : {elapsed:.2f} seconds")
        print("=" * 65)
        print("Run `python -m genesis inspect` to view all learned code and skills!")


def run_interactive_demo() -> None:
    """Run an interactive demonstration of autonomous concept discovery."""
    print_banner()
    print("Mode: Interactive Learning Demo (Symbol World)")
    print("-" * 65)

    chosen_prims = ["swap_pairs", "shift_1"]
    print(f"\n[1] Environment initialized with hidden rule: {' -> '.join(chosen_prims)}")
    print("[2] The learner is given only 2 initial examples (no rule labels).")
    print("[3] Starting active learning loop...")

    res = run_single_task(chosen_prims, seed=42, use_active_selection=True)

    print("\n[Results]")
    print(f"  • Task Solved: {res['solved']}")
    print(f"  • Discovered Program: {' -> '.join(res['discovered_program'])}")
    print(f"  • Additional Active Queries Needed: {res['experiments_used']}")
    print(f"  • Accuracy on Held-Out Unseen Test Data: {res['held_out_accuracy'] * 100:.1f}%")
    print(f"  • Integrity SHA-256: {res['integrity_hash'][:16]}...")

    if res["discovered_program"] == chosen_prims:
        save_learned_concept(res["discovered_program"], res["held_out_accuracy"])
        print("\nSUCCESS: The learner independently discovered the exact hidden rule!")
        print("Saved to persistent knowledge base!")


def main() -> None:
    args = sys.argv[1:]
    command = args[0] if args else "continuous"

    if command in ("continuous", "loop", "forever"):
        run_continuous_learning_loop()
    elif command in ("inspect", "memory", "kb", "knowledge"):
        inspect_knowledge_base()
    elif command in ("ui", "web", "dashboard", "server"):
        from genesis.api.server import start_server

        port = 8000
        if len(args) > 1:
            try:
                port = int(args[1])
            except ValueError:
                pass
        start_server(port=port)
    elif command in ("demo", "interactive"):
        run_interactive_demo()
    elif command in ("exp001", "run"):
        print_banner()
        run_experiment_suite()
    elif command in ("benchmark", "eval", "bench"):
        from experiments.benchmark_100 import main as run_benchmark

        run_benchmark()
    elif command in ("cple-bench", "bench-cple"):
        from experiments.cple_benchmark import main as run_cple_bench

        run_cple_bench()
    elif command in ("cple", "stream"):
        from genesis.cple.intelligence.controller import CentralIntelligenceController

        print_banner()
        goal = args[1] if len(args) > 1 else "English Communication"
        print(f"Starting Continuous Parallel Learning Engine (CPLE) for goal: '{goal}'...")
        controller = CentralIntelligenceController(concurrency=15)
        controller.set_goal(goal)
        controller.start()
        print("CPLE running continuously. Press Ctrl+C to stop.")
        try:
            import time
            while True:
                time.sleep(2)
                st = controller.get_status()
                print(f"[{st.elapsed_seconds}s] Goal: '{st.active_goal}' | Queue: {st.queue_depth} | Accepted: {st.total_accepted} | Stored: {st.stored_concepts_count} | Throughput: {st.throughput_per_minute}/min")
        except KeyboardInterrupt:
            print("\nStopping CPLE...")
    elif command in ("cognitive-cycle", "core-cycle", "cycle"):
        from genesis.core.cognitive_controller import global_cognitive_controller

        print_banner()
        target = args[1] if len(args) > 1 else "Backpropagation"
        domain = args[2] if len(args) > 2 else "Machine Learning"
        print(f"Executing 9-Stage Cognitive Learning Cycle for: '{target}' in domain '{domain}'...")
        res = global_cognitive_controller.execute_learning_cycle(target_concept=target, domain=domain)
        print("\nCycle Execution Summary:")
        for log_line in res["cycle_logs"]:
            print(f"  {log_line}")
        print(f"\nStatus: {res['status']} | Confidence: {res['confidence']:.2f} | Applied: {res['applied_success']}")
    elif command in ("experiment", "exp"):
        exp_id = args[1] if len(args) > 1 else "all"
        print_banner()
        if exp_id in ("001", "1", "concept"):
            from experiments.exp_001_concept_learning import run_experiment
            run_experiment()
        elif exp_id in ("002", "2", "retention"):
            from experiments.exp_002_knowledge_retention import run_experiment
            run_experiment()
        elif exp_id in ("003", "3", "research"):
            from experiments.exp_003_autonomous_research import run_experiment
            run_experiment()
        elif exp_id in ("004", "4", "transfer"):
            from experiments.exp_004_cross_domain_transfer import run_experiment
            run_experiment()
        elif exp_id in ("005", "5", "curiosity"):
            from experiments.exp_005_autonomous_curiosity import run_experiment
            run_experiment()
        elif exp_id in ("006", "6", "evolution"):
            from experiments.exp_006_self_evolution import run_experiment
            run_experiment()
        elif exp_id in ("all", "*"):
            print("Running all 6 Section 8 End-to-End Intelligence Experiments...")
            from experiments.exp_001_concept_learning import run_experiment as run_exp1
            from experiments.exp_002_knowledge_retention import run_experiment as run_exp2
            from experiments.exp_003_autonomous_research import run_experiment as run_exp3
            from experiments.exp_004_cross_domain_transfer import run_experiment as run_exp4
            from experiments.exp_005_autonomous_curiosity import run_experiment as run_exp5
            from experiments.exp_006_self_evolution import run_experiment as run_exp6
            r1 = run_exp1()
            r2 = run_exp2()
            r3 = run_exp3()
            r4 = run_exp4()
            r5 = run_exp5()
            r6 = run_exp6()
            print("\n================ EXPERIMENTS SCORECARD ================")
            print(f"EXP 001 Concept Learning:     {'PASS' if r1['passed'] else 'FAIL'}")
            print(f"EXP 002 Knowledge Retention:  {'PASS' if r2['passed'] else 'FAIL'}")
            print(f"EXP 003 Autonomous Research:  {'PASS' if r3['passed'] else 'FAIL'}")
            print(f"EXP 004 Cross-Domain Transfer: {'PASS' if r4['passed'] else 'FAIL'}")
            print(f"EXP 005 Autonomous Curiosity: {'PASS' if r5['passed'] else 'FAIL'}")
            print(f"EXP 006 Self-Evolution:       {'PASS' if r6['passed'] else 'FAIL'}")
            print("=======================================================")
        else:
            print(f"Unknown experiment: {exp_id}. Choose 001-006 or all.")
    elif command in ("genesis-cycle", "genesis"):
        from genesis.core.continuous_intelligence import ContinuousIntelligenceOrchestrator

        print_banner()
        target_domain = args[1] if len(args) > 1 else "Quantum Computing"
        print(f"Executing Open-Ended Continuous Intelligence Cycle for: '{target_domain}'...")
        orchestrator = ContinuousIntelligenceOrchestrator()
        result = orchestrator.run_single_cycle(target_domain)
        print("\nCycle Execution Summary:")
        for log_line in result["cycle_log"]:
            print(f"  {log_line}")
        print(f"\nOverall Scorecard for {target_domain}: {result['scorecard']['overall_score'] * 100:.1f}%")
    elif command in ("doc-sync", "docs", "sync-docs"):
        from genesis.core.doc_sync import sync_system_documentation

        print_banner()
        print("Synchronizing live system documentation with running codebase...")
        p = sync_system_documentation()
        print(f"Documentation successfully updated at: {p.resolve()}")
    elif command == "test":
        import subprocess

        print_banner()
        print("Running full test suite via pytest...")
        subprocess.run([sys.executable, "-m", "pytest", "-v"], check=False)
    else:
        print(f"Unknown command: '{command}'")
        print("Usage:")
        print("  python -m genesis ui            # Launch the interactive web control center")
        print("  python -m genesis genesis-cycle # Execute open-ended continuous intelligence cycle")
        print("  python -m genesis cple          # Run the Continuous Parallel Learning Engine")
        print("  python -m genesis benchmark     # Run the 100-Question English Communication Benchmark")
        print("  python -m genesis doc-sync      # Synchronize documentation with live system state")
        print("  python -m genesis inspect       # View all learned skills and code in memory")
        print("  python -m genesis test          # Run all automated unit and security tests")


if __name__ == "__main__":
    main()
