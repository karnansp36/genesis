"""Experiment 006: Controlled Architectural Self-Evolution (plan.md Section 8).

Objective:
Demonstrate verifiable, reproducible improvement in an internal algorithm/subsystem
via the 10-step Controlled Self-Evolution Protocol, enforcing isolated sandboxing,
regression tests, benchmark delta evaluation, and rollback preservation.

Procedure:
1. Establish a baseline performance benchmark on an internal search/indexing component.
2. Identify a measurable algorithmic weakness (e.g. O(N^2) quadratic pairwise matching).
3. Formulate an improvement hypothesis (e.g. inverted hash-index lookup yielding O(1) retrieval).
4. Implement candidate strategy in an isolated sandbox.
5. Execute unit tests in the sandbox.
6. Evaluate against held-out benchmark datasets.
7. Run regression test suite on existing historical capabilities.
8. Compare candidate vs baseline metrics.
9. Promote candidate only if accuracy >= baseline and speedup >= 1.5x with zero regressions.
10. Store verified rollback point.

Success Criterion:
Promote candidate with >= 1.5x throughput gain, 0% accuracy drop, and 0 regression failures.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from genesis.core.controlled_evolution import ControlledSelfEvolutionEngine, EvolutionStage
from genesis.memory.unified_coordinator import UnifiedMemoryCoordinator


def run_experiment(output_dir: Path | str = "experiments/exp006_self_evolution") -> dict[str, Any]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    results_file = out_path / "results.json"

    print("=== [Experiment 006] Controlled Self-Evolution Pipeline ===")
    start_time = time.time()

    mem = UnifiedMemoryCoordinator(persistence_dir=out_path / "memory")
    evo = ControlledSelfEvolutionEngine(memory=mem, persistence_path=out_path / "evolution_audit.json")

    # Step 1 & 2: Define baseline algorithm with quadratic weakness
    # Target: Fast Token Inverted Index Lookup
    baseline_code = (
        "class TokenIndex:\n"
        "    def __init__(self):\n"
        "        self.docs = []\n"
        "    def add(self, doc_id, text):\n"
        "        self.docs.append((doc_id, text.lower().split()))\n"
        "    def query(self, token):\n"
        "        # O(N * L) linear scan through all documents\n"
        "        matches = []\n"
        "        for doc_id, words in self.docs:\n"
        "            if token.lower() in words:\n"
        "                matches.append(doc_id)\n"
        "        return matches\n"
    )

    # Step 3: Candidate code: Inverted Hash Map (O(1) lookup)
    candidate_code = (
        "from collections import defaultdict\n"
        "class TokenIndex:\n"
        "    def __init__(self):\n"
        "        self.index = defaultdict(list)\n"
        "    def add(self, doc_id, text):\n"
        "        words = set(text.lower().split())\n"
        "        for w in words:\n"
        "            self.index[w].append(doc_id)\n"
        "    def query(self, token):\n"
        "        # O(1) hash table lookup\n"
        "        return self.index.get(token.lower(), [])\n"
    )

    # Unit test suite to verify correctness
    unit_tests = (
        "idx = TokenIndex()\n"
        "idx.add(1, 'quantum computing hardware')\n"
        "idx.add(2, 'machine learning neural networks')\n"
        "idx.add(3, 'quantum mechanics and physics')\n"
        "assert idx.query('quantum') == [1, 3]\n"
        "assert idx.query('neural') == [2]\n"
        "assert idx.query('biology') == []\n"
    )

    # Regression test suite checking edge cases (empty strings, case sensitivity)
    regression_tests = (
        "idx = TokenIndex()\n"
        "idx.add(10, 'UPPERCASE and lowercase')\n"
        "assert idx.query('uppercase') == [10]\n"
        "assert idx.query('LOWERCASE') == [10]\n"
    )

    # Benchmark evaluator measuring queries-per-second / score
    def benchmark_evaluator(code_str: str) -> float:
        import time as pytime
        namespace: dict[str, Any] = {}
        exec(code_str, namespace)
        cls = namespace["TokenIndex"]
        idx = cls()
        # Seed 100 documents
        for i in range(100):
            idx.add(i, f"doc_{i} keyword_{i % 10} common_term test_data")

        t0 = pytime.perf_counter()
        # Perform 500 queries
        for q in range(500):
            res = idx.query(f"keyword_{q % 10}")
            assert len(res) == 10
        t1 = pytime.perf_counter()
        elapsed_sec = t1 - t0
        # Benchmark score is queries per millisecond (higher is better)
        q_per_ms = 500.0 / (elapsed_sec * 1000.0)
        return q_per_ms

    print("1. Running baseline and candidate benchmarking...")
    res = evo.execute_controlled_evolution_cycle(
        target_component="token_inverted_index",
        baseline_code=baseline_code,
        candidate_code=candidate_code,
        unit_test_code=unit_tests,
        benchmark_evaluator=benchmark_evaluator,
        regression_test_code=regression_tests,
        min_improvement_threshold=0.10,  # Require at least +0.10 Q/ms speedup
    )

    print(f"2. Baseline Throughput: {res.benchmark_baseline_score:.2f} Q/ms")
    print(f"3. Candidate Throughput: {res.benchmark_candidate_score:.2f} Q/ms")
    speedup = res.benchmark_candidate_score / max(0.001, res.benchmark_baseline_score)
    print(f"4. Measured Speedup: {speedup:.2f}x")
    print(f"5. Promotion Decision: {res.decision} ({res.decision_rationale})")
    print(f"6. Rollback Capability Verified: {res.rollback_available}")

    passed = (
        res.decision == "PROMOTED"
        and speedup >= 1.5
        and len(res.stages_completed) == 10
        and res.stages_completed[-1] == EvolutionStage.STEP_10_RECORD_ROLLBACK
        and not res.regression_detected
    )

    elapsed = time.time() - start_time
    print(f"=== [Experiment 006] Status: {'PASSED' if passed else 'FAILED'} in {elapsed:.2f}s ===")

    report = {
        "experiment": "EXP_006_SELF_EVOLUTION",
        "passed": passed,
        "target_component": res.target_component,
        "decision": res.decision,
        "baseline_q_per_ms": round(res.benchmark_baseline_score, 2),
        "candidate_q_per_ms": round(res.benchmark_candidate_score, 2),
        "speedup_factor": round(speedup, 2),
        "stages_completed_count": len(res.stages_completed),
        "regression_detected": res.regression_detected,
        "rollback_preserved": res.rollback_available,
        "execution_time_sec": round(elapsed, 3),
    }

    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    run_experiment()
