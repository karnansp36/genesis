"""Unit and Integration Tests for Ziya Phase 2 Autonomous Architecture.

Verifies:
1. Universal Task State Engine & 8-Stage Dynamic Cognitive Orchestrator
2. Dynamic Capability Factory, Sandbox Testing & Skill Registry
3. Ephemeral Agent Factory & Lifecycle Management
4. Universal Execution Graph, Environment Inspector & Independent Verifier
5. Full End-to-End Autonomous Execution Pipeline
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pytest

from genesis.capability_factory.agent_factory import DynamicAgentFactory, EphemeralAgent
from genesis.capability_factory.models import SafetyTier, SkillManifest, SkillStatus
from genesis.capability_factory.skill_builder import DynamicSkillBuilder
from genesis.capability_factory.skill_registry import SkillRegistry
from genesis.core.dynamic_orchestrator import (
    ActionNode,
    ActionStatus,
    DynamicCognitiveOrchestrator,
    TaskStage,
    UniversalTaskState,
)
from genesis.execution.engine import UniversalExecutionEngine
from genesis.execution.environment_discovery import EnvironmentInspector, InteractionTier
from genesis.execution.task_graph import DependencyCycleError, TaskGraphExecutor
from genesis.execution.verifier import OutcomeVerifier


@pytest.fixture
def temp_dir():
    d = tempfile.mkdtemp(prefix="ziya_phase2_test_")
    yield Path(d)
    shutil.rmtree(d, ignore_errors=True)


# =============================================================================
# 1. Orchestrator & Universal Task State Tests
# =============================================================================

def test_orchestrator_perception_and_checkpoint(temp_dir):
    orch = DynamicCognitiveOrchestrator(persistence_dir=temp_dir)
    state = orch.perceive("Research AI trends and summarize")

    assert state.task_id.startswith("task_")
    assert state.stage == TaskStage.PERCEPTION
    assert state.objective == "Research AI trends and summarize"
    assert (temp_dir / f"{state.task_id}.json").exists()


def test_orchestrator_intent_modeling(temp_dir):
    orch = DynamicCognitiveOrchestrator(persistence_dir=temp_dir)
    state = orch.perceive(
        "Research the latest trends in AI, identify a good topic, write an SEO-optimized blog post, publish it to my blog, and schedule the next three posts."
    )
    state = orch.model_intent(state)

    assert state.stage == TaskStage.INTENT_MODELING
    intents = state.understanding["detected_intents"]
    assert "information_retrieval" in intents
    assert "seo_optimization" in intents
    assert "content_creation" in intents
    assert "content_publishing" in intents
    assert "content_scheduling" in intents
    assert len(state.understanding["success_criteria"]) >= 4


def test_orchestrator_environment_discovery(temp_dir):
    orch = DynamicCognitiveOrchestrator(persistence_dir=temp_dir)
    state = orch.perceive("Publish an article to wordpress")
    state = orch.model_intent(state)
    state = orch.discover_environment(state)

    assert state.stage == TaskStage.ENVIRONMENT_DISCOVERY
    assert state.environment["target_application"] == "wordpress"
    assert state.environment["has_network"] is True


def test_orchestrator_planning_dag(temp_dir):
    orch = DynamicCognitiveOrchestrator(persistence_dir=temp_dir)
    state = orch.perceive("Research quantum computing, write blog post, and publish")
    state = orch.model_intent(state)
    state = orch.discover_environment(state)
    state = orch.plan(state)

    assert state.stage == TaskStage.PLANNING
    assert len(state.plan_nodes) >= 3
    # First node should have no dependencies
    assert len(state.plan_nodes[0].dependencies) == 0
    # Later nodes should depend on earlier nodes
    assert state.plan_nodes[1].dependencies[0] == state.plan_nodes[0].action_id


def test_orchestrator_checkpoint_and_restore(temp_dir):
    orch = DynamicCognitiveOrchestrator(persistence_dir=temp_dir)
    state = orch.perceive("Build autonomous agent")
    state = orch.model_intent(state)

    restored = orch.restore(state.task_id)
    assert restored is not None
    assert restored.task_id == state.task_id
    assert restored.stage == TaskStage.INTENT_MODELING
    assert restored.objective == state.objective


# =============================================================================
# 2. Dynamic Capability Factory & Sandbox Tests
# =============================================================================

def test_skill_registry_registration_and_lookup(temp_dir):
    registry = SkillRegistry(base_skills_dir=temp_dir)
    manifest = SkillManifest(
        name="dyn_sentiment_analysis",
        version="1.0.0",
        description="Analyzes sentiment of text",
        capabilities=["sentiment_analysis"],
        safety_tier=SafetyTier.AUTONOMOUS,
        status=SkillStatus.VALIDATED_REUSABLE,
    )

    skill_path = registry.register_skill(
        manifest=manifest,
        tool_files={"sentiment.py": "def analyze(text): return {'score': 0.8}"},
    )

    assert skill_path.exists()
    assert (skill_path / "manifest.json").exists()
    assert (skill_path / "SKILL.md").exists()
    assert (skill_path / "tools" / "sentiment.py").exists()

    found = registry.find_skills_for_capability("sentiment_analysis")
    assert len(found) == 1
    assert found[0].name == "dyn_sentiment_analysis"


def test_dynamic_skill_builder_sandbox_synthesis(temp_dir):
    registry = SkillRegistry(base_skills_dir=temp_dir)
    builder = DynamicSkillBuilder(registry=registry)

    # Synthesize SEO analysis skill
    manifest = builder.synthesize_skill("seo_analysis")
    assert manifest is not None
    assert manifest.status == SkillStatus.VALIDATED_REUSABLE
    assert "seo_analysis" in manifest.capabilities

    # Synthesize scheduling skill
    sched_manifest = builder.synthesize_skill("content_scheduling")
    assert sched_manifest is not None
    assert sched_manifest.status == SkillStatus.VALIDATED_REUSABLE


def test_dynamic_agent_factory_lifecycle():
    agent = DynamicAgentFactory.spawn_agent_for_capability("web_research")
    assert agent.is_active is True
    assert agent.spec.role_name == "Research Specialist"

    node = ActionNode(
        action_id="test_act_001",
        description="Research agentic AI systems",
        capability="web_research",
        inputs={"query": "agentic AI"},
    )

    res = agent.execute(node)
    assert res["status"] == "success"
    assert "research_summary" in res
    assert "agentic AI" in res["research_summary"]

    term = agent.terminate()
    assert agent.is_active is False
    assert term["actions_executed"] == 1


# =============================================================================
# 3. Execution Engine, Graph & Verification Tests
# =============================================================================

def test_task_graph_cycle_detection():
    node1 = ActionNode("act_1", "step 1", "cap_1", dependencies=["act_2"])
    node2 = ActionNode("act_2", "step 2", "cap_2", dependencies=["act_1"])

    with pytest.raises(DependencyCycleError):
        TaskGraphExecutor([node1, node2])


def test_task_graph_batching():
    node1 = ActionNode("act_1", "step 1", "cap_1", dependencies=[])
    node2 = ActionNode("act_2", "step 2", "cap_2", dependencies=[])
    node3 = ActionNode("act_3", "step 3", "cap_3", dependencies=["act_1", "act_2"])

    executor = TaskGraphExecutor([node1, node2, node3])
    batch1 = executor.get_executable_batch()
    assert len(batch1) == 2
    assert {b.action_id for b in batch1} == {"act_1", "act_2"}

    # Complete act_1 and act_2
    node1.status = ActionStatus.COMPLETED
    node2.status = ActionStatus.COMPLETED

    batch2 = executor.get_executable_batch()
    assert len(batch2) == 1
    assert batch2[0].action_id == "act_3"


def test_environment_inspector_hierarchy():
    inspector = EnvironmentInspector()

    # Known application with native API
    strat_wp = inspector.inspect("wordpress")
    assert strat_wp.selected_tier == InteractionTier.NATIVE_API
    assert strat_wp.endpoint == "/wp-json/wp/v2"

    # Generic web application fallback to browser DOM
    strat_generic = inspector.inspect("custom_dashboard")
    assert strat_generic.selected_tier == InteractionTier.BROWSER_DOM


def test_outcome_verifier():
    verifier = OutcomeVerifier()

    node = ActionNode(
        action_id="act_val_1",
        description="Generate draft",
        capability="content_authoring",
        status=ActionStatus.COMPLETED,
        success_criteria=[
            {"field": "draft_content", "min_length": 50},
            {"field": "published_status", "value": "staged"},
        ],
        output={
            "draft_content": "This is a comprehensive exploration of autonomous intelligence.",
            "published_status": "staged",
        },
    )

    report = verifier.verify_action_node(node)
    assert report.overall_passed is True
    assert len(report.checks) == 2

    # Test failure case
    node_failing = ActionNode(
        action_id="act_val_2",
        description="Generate draft too short",
        capability="content_authoring",
        status=ActionStatus.COMPLETED,
        success_criteria=[{"field": "draft_content", "min_length": 100}],
        output={"draft_content": "Short text."},
    )
    report_fail = verifier.verify_action_node(node_failing)
    assert report_fail.overall_passed is False
    assert len(report_fail.errors) >= 1


# =============================================================================
# 4. End-to-End Autonomous Pipeline Integration Test
# =============================================================================

def test_full_autonomous_pipeline_execution(temp_dir):
    orch_dir = temp_dir / "tasks"
    skills_dir = temp_dir / "skills"

    orch = DynamicCognitiveOrchestrator(persistence_dir=orch_dir)
    registry = SkillRegistry(base_skills_dir=skills_dir)
    capability_factory = DynamicSkillBuilder(registry=registry)
    execution_engine = UniversalExecutionEngine(verifier=OutcomeVerifier())

    user_goal = (
        "Research the latest trends in AI, identify a good topic, write an SEO-optimized blog post, "
        "publish it to my blog, and schedule the next three posts."
    )

    final_state = orch.execute_autonomous_goal(
        objective=user_goal,
        capability_factory=capability_factory,
        execution_engine=execution_engine,
    )

    assert final_state.stage == TaskStage.COMPLETED
    assert final_state.is_plan_complete() is True
    assert len(final_state.plan_nodes) >= 4
    for node in final_state.plan_nodes:
        assert node.status == ActionStatus.COMPLETED
        assert node.output is not None

    # Verify that adaptation preserved learnings
    assert final_state.adaptation_summary["success"] is True
    assert len(final_state.adaptation_summary["reusable_skills_identified"]) >= 4

    # Verify durable checkpoints exist on disk
    assert (orch_dir / f"{final_state.task_id}.json").exists()
