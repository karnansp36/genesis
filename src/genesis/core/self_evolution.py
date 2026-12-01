"""Autonomous Self-Modification and Self-Evolution Pipeline for Genesis.

Executes the isolated self-improvement lifecycle:
OBSERVE
  ➔ IDENTIFY WEAKNESS
  ➔ FORM HYPOTHESIS
  ➔ DESIGN IMPROVEMENT
  ➔ GENERATE MODIFICATION
  ➔ RUN IN SANDBOX
  ➔ TEST
  ➔ BENCHMARK
  ➔ COMPARE
  ➔ VALIDATE
  ➔ PROMOTE OR REJECT
  ➔ MONITOR
  ➔ ROLLBACK IF REQUIRED
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Any, Callable

from pydantic import BaseModel, Field

from genesis.core.sandbox import SandboxedExecutionEngine


class ProposalStatus(str, Enum):
    """Lifecycle states of a self-modification proposal."""

    PROPOSED = "proposed"
    SANDBOX_TESTING = "sandbox_testing"
    BENCHMARKED = "benchmarked"
    PROMOTED = "promoted"
    REJECTED = "rejected"
    ROLLED_BACK = "rolled_back"


class SelfModificationProposal(BaseModel):
    """A formal proposal for architectural self-modification."""

    proposal_id: str
    target_component: str
    observed_weakness: str
    hypothesis: str
    proposed_code: str
    baseline_code: str = ""
    status: ProposalStatus = ProposalStatus.PROPOSED
    validation_tests: list[str] = Field(default_factory=list)
    baseline_latency_ms: float = 0.0
    candidate_latency_ms: float = 0.0
    solve_rate_delta: float = 0.0
    created_at: float = Field(default_factory=time.time)
    rejection_reason: str = ""


class AutonomousSelfEvolutionEngine:
    """Manages autonomous architectural discovery, sandboxed testing, and safe promotion/rollback."""

    def __init__(self, sandbox: SandboxedExecutionEngine | None = None) -> None:
        self.sandbox = sandbox or SandboxedExecutionEngine()
        self.proposals: dict[str, SelfModificationProposal] = {}
        self.rollback_stack: list[tuple[str, str]] = []  # (component_name, original_code)
        self.evolution_history: list[dict[str, Any]] = []

    def observe_and_diagnose(self, component_name: str, performance_metrics: dict[str, Any]) -> str | None:
        """Analyze component telemetry to detect performance or accuracy bottlenecks."""
        error_rate = performance_metrics.get("error_rate", 0.0)
        avg_latency = performance_metrics.get("avg_latency_ms", 10.0)
        cache_hit_rate = performance_metrics.get("cache_hit_rate", 1.0)

        if error_rate > 0.05:
            return f"High error rate detected ({error_rate * 100:.1f}%) in {component_name}."
        if avg_latency > 150.0:
            return f"High latency detected ({avg_latency:.1f}ms) in {component_name}."
        if cache_hit_rate < 0.20:
            return f"Severe cache thrashing detected (hit rate {cache_hit_rate * 100:.1f}%) in {component_name}."

        return None

    def create_proposal(
        self,
        target_component: str,
        observed_weakness: str,
        hypothesis: str,
        proposed_code: str,
        baseline_code: str = "",
        validation_tests: list[str] | None = None,
    ) -> SelfModificationProposal:
        """Construct a new self-modification proposal."""
        prop_id = f"mod_{target_component}_{int(time.time() * 1000)}"
        proposal = SelfModificationProposal(
            proposal_id=prop_id,
            target_component=target_component,
            observed_weakness=observed_weakness,
            hypothesis=hypothesis,
            proposed_code=proposed_code,
            baseline_code=baseline_code,
            validation_tests=validation_tests or [],
        )
        self.proposals[prop_id] = proposal
        return proposal

    def test_in_sandbox(self, proposal_id: str) -> bool:
        """Execute candidate code inside the hardened sandbox against validation tests."""
        prop = self.proposals.get(proposal_id)
        if not prop:
            raise KeyError(f"Proposal '{proposal_id}' not found.")

        prop.status = ProposalStatus.SANDBOX_TESTING

        # Compile test script
        test_script = prop.proposed_code + "\n\n"
        for t in prop.validation_tests:
            test_script += f"{t}\n"

        start_time = time.time()
        res = self.sandbox.execute_sync(test_script, timeout_sec=2.0, memory_limit_mb=64)
        elapsed_ms = (time.time() - start_time) * 1000.0

        if not res.success:
            prop.status = ProposalStatus.REJECTED
            prop.rejection_reason = f"Sandbox test failed: {res.error}"
            return False

        prop.candidate_latency_ms = elapsed_ms
        return True

    def benchmark_and_compare(
        self,
        proposal_id: str,
        benchmark_fn: Callable[[str], tuple[float, float]] | None = None,
    ) -> bool:
        """Compare candidate code vs baseline code on speed and accuracy benchmarks."""
        prop = self.proposals.get(proposal_id)
        if not prop:
            raise KeyError(f"Proposal '{proposal_id}' not found.")

        if benchmark_fn:
            base_acc, base_lat = benchmark_fn(prop.baseline_code)
            cand_acc, cand_lat = benchmark_fn(prop.proposed_code)
            prop.baseline_latency_ms = base_lat
            prop.candidate_latency_ms = cand_lat
            prop.solve_rate_delta = cand_acc - base_acc

            # Gate: must not regress accuracy and must not increase latency by >10%
            if cand_acc < base_acc or (cand_lat > base_lat * 1.10 and cand_acc == base_acc):
                prop.status = ProposalStatus.REJECTED
                prop.rejection_reason = (
                    f"Benchmark gate failed: cand_acc={cand_acc:.2f} (base={base_acc:.2f}), "
                    f"cand_lat={cand_lat:.1f}ms (base={base_lat:.1f}ms)."
                )
                return False

        prop.status = ProposalStatus.BENCHMARKED
        return True

    def promote(self, proposal_id: str) -> bool:
        """Promote a benchmark-validated modification, capturing rollback state."""
        prop = self.proposals.get(proposal_id)
        if not prop:
            raise KeyError(f"Proposal '{proposal_id}' not found.")

        if prop.status not in (ProposalStatus.BENCHMARKED, ProposalStatus.SANDBOX_TESTING):
            return False

        # Push original code to rollback stack
        if prop.baseline_code:
            self.rollback_stack.append((prop.target_component, prop.baseline_code))

        prop.status = ProposalStatus.PROMOTED
        self.evolution_history.append({
            "action": "promoted",
            "proposal_id": proposal_id,
            "target": prop.target_component,
            "timestamp": time.time(),
        })
        return True

    def rollback(self, proposal_id: str) -> bool:
        """Roll back a promoted modification to baseline code if post-promotion issues arise."""
        prop = self.proposals.get(proposal_id)
        if not prop or prop.status != ProposalStatus.PROMOTED:
            return False

        if self.rollback_stack:
            target, orig_code = self.rollback_stack.pop()
            prop.status = ProposalStatus.ROLLED_BACK
            self.evolution_history.append({
                "action": "rolled_back",
                "proposal_id": proposal_id,
                "target": target,
                "timestamp": time.time(),
            })
            return True
        return False
