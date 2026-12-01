"""Universal Execution Engine for Genesis / Ziya.

Coordinates dynamic agent execution, tool invocations, and independent outcome verification.
"""

from __future__ import annotations

import logging
from typing import Any

from genesis.capability_factory.agent_factory import DynamicAgentFactory, EphemeralAgent
from genesis.core.dynamic_orchestrator import ActionNode, ActionStatus, UniversalTaskState
from genesis.execution.environment_discovery import EnvironmentInspector
from genesis.execution.verifier import OutcomeVerifier

logger = logging.getLogger("genesis.execution.engine")


class UniversalExecutionEngine:
    """Executes ActionNodes via task-tailored ephemeral agents and validates outcomes."""

    def __init__(
        self,
        inspector: EnvironmentInspector | None = None,
        verifier: OutcomeVerifier | None = None,
    ) -> None:
        self.inspector = inspector or EnvironmentInspector()
        self.verifier = verifier or OutcomeVerifier()
        self._active_agents: dict[str, EphemeralAgent] = {}

    def execute_action(
        self, node: ActionNode, state: UniversalTaskState
    ) -> dict[str, Any]:
        """Execute a single ActionNode and immediately verify its results."""
        logger.info("UniversalExecutionEngine executing action: %s (%s)", node.action_id, node.capability)

        # 1. Spawn a dedicated Ephemeral Agent for this action
        agent = DynamicAgentFactory.spawn_agent_for_capability(node.capability)
        self._active_agents[agent.spec.agent_id] = agent
        node.assigned_agent = agent.spec.agent_id

        # 2. Inspect environment strategy if applicable
        target_app = state.environment.get("target_application")
        strategy = self.inspector.inspect(target_app)
        node.inputs["interaction_strategy"] = {
            "tier": strategy.selected_tier.value,
            "endpoint": strategy.endpoint,
        }

        # 3. Execute via ephemeral agent
        try:
            output = agent.execute(action_node=node, context=state.understanding)
        finally:
            # Lifecycle cleanup: terminate agent after execution
            agent.terminate()
            if agent.spec.agent_id in self._active_agents:
                del self._active_agents[agent.spec.agent_id]

        # 4. Independent Verification
        temp_node = ActionNode.from_dict(node.to_dict())
        temp_node.status = ActionStatus.COMPLETED
        temp_node.output = output
        report = self.verifier.verify_action_node(temp_node)

        if not report.overall_passed:
            err_msg = "; ".join(report.errors)
            logger.warning("Action %s failed verification checks: %s", node.action_id, err_msg)
            raise ValueError(f"VerificationFailed: {err_msg}")

        return output
