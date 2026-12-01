"""Execution Dependency Graph & DAG Scheduler for Genesis / Ziya.

Manages topological resolution, parallel execution batching, dependency checks,
and cycle detection across ActionNodes.
"""

from __future__ import annotations

import logging
from collections import defaultdict, deque

from genesis.core.dynamic_orchestrator import ActionNode, ActionStatus

logger = logging.getLogger("genesis.execution.task_graph")


class DependencyCycleError(Exception):
    """Raised when an action graph contains circular dependencies."""


class TaskGraphExecutor:
    """Computes topological execution order and identifies parallelizable action batches."""

    def __init__(self, nodes: list[ActionNode]) -> None:
        self.nodes_by_id: dict[str, ActionNode] = {n.action_id: n for n in nodes}
        self._validate_no_cycles()

    def _validate_no_cycles(self) -> None:
        """Check for cycles using Kahn's algorithm."""
        in_degree: dict[str, int] = {node_id: 0 for node_id in self.nodes_by_id}
        adj: dict[str, list[str]] = defaultdict(list)

        for node_id, node in self.nodes_by_id.items():
            for dep in node.dependencies:
                if dep in self.nodes_by_id:
                    adj[dep].append(node_id)
                    in_degree[node_id] += 1

        queue = deque([node_id for node_id, deg in in_degree.items() if deg == 0])
        visited_count = 0

        while queue:
            curr = queue.popleft()
            visited_count += 1
            for neighbor in adj[curr]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if visited_count != len(self.nodes_by_id):
            raise DependencyCycleError("Cycle detected in action node dependencies!")

    def get_executable_batch(self) -> list[ActionNode]:
        """Return all nodes that are currently PENDING and whose dependencies have COMPLETED."""
        completed_ids = {
            n.action_id
            for n in self.nodes_by_id.values()
            if n.status == ActionStatus.COMPLETED
        }
        batch: list[ActionNode] = []
        for node in self.nodes_by_id.values():
            if node.status == ActionStatus.PENDING:
                if all(dep in completed_ids for dep in node.dependencies):
                    batch.append(node)
        return batch

    def is_complete(self) -> bool:
        """Return True if all nodes are COMPLETED or SKIPPED."""
        return all(
            n.status in {ActionStatus.COMPLETED, ActionStatus.SKIPPED}
            for n in self.nodes_by_id.values()
        )

    def has_permanent_failures(self) -> bool:
        """Return True if any node is permanently FAILED."""
        return any(n.status == ActionStatus.FAILED for n in self.nodes_by_id.values())
