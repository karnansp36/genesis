"""Unit tests for ModelOrchestrator, AutonomousTaskDelegator, and grammar normalization."""

from __future__ import annotations

from unittest.mock import patch

from genesis.cognitive.contracts.models import (
    IntentHypothesis,
    NormalizedInput,
    ResponsePlan,
)
from genesis.cognitive.modules.autonomous_task_delegator import AutonomousTaskDelegator
from genesis.cognitive.modules.model_orchestrator import ModelOrchestrator, TaskComplexity
from genesis.cognitive.modules.quality_safety_gate import QualitySafetyGate
from genesis.cognitive.modules.response_planner import ResponsePlanner


def test_model_orchestrator_routes_fast_and_reasoning_tasks() -> None:
    orch = ModelOrchestrator(auto_pull=False)
    with patch.object(orch, "get_installed_models", return_value={"qwen2.5:0.5b", "qwen3.5:4b"}):
        fast = orch.select_model(intent_id="social_greeting", raw_query="hi there")
        assert fast.name == "qwen2.5:0.5b"
        assert orch.classify_task("social_greeting", "hi there") == TaskComplexity.FAST_CHAT

        reasoning = orch.select_model(
            intent_id="knowledge_question",
            raw_query="What is a popular framework for building web applications?",
            has_verified_facts=True,
        )
        assert reasoning.name == "qwen2.5:0.5b"

        creative = orch.select_model(
            intent_id="general_conversation",
            raw_query="generate a story about 3000 words",
            is_delegated_task=True,
        )
        assert creative.name == "qwen3.5:4b"


def test_model_orchestrator_triggers_background_pull_when_mini_missing() -> None:
    orch = ModelOrchestrator(auto_pull=True)
    with (
        patch.object(orch, "get_installed_models", return_value={"qwen3.5:4b"}),
        patch.object(orch, "_trigger_background_pull") as mock_pull,
    ):
        selected = orch.select_model(intent_id="social_greeting", raw_query="hello")
        mock_pull.assert_called_once_with("qwen2.5:0.5b")
        assert selected.name == "qwen3.5:4b"


def test_oversized_request_delegates_dynamically_across_any_domain() -> None:
    delegator = AutonomousTaskDelegator(enable_web_research=False)

    # 1. Technical report request
    is_oversized, scale = delegator.detect_oversized_request("write a 2000 word technical report on kubernetes")
    assert is_oversized is True
    assert "2000 word" in scale
    tech_res = delegator.delegate("write a 2000 word technical report on kubernetes")
    assert tech_res.declined_single_turn is True
    assert tech_res.org_chart is not None
    assert len(tech_res.spawned_groups) == 4
    assert "Research & Intelligence Group" in tech_res.spawned_groups
    assert "Quality & Governance Group" in tech_res.spawned_groups
    assert len(tech_res.spawned_agents) == 9  # 1 ExecutiveDirector + 4 groups x 2 agents
    assert any("TechnicalReport" in a for a in tech_res.spawned_agents)
    assert any("technical_report" in s for s in tech_res.created_skills)

    # 2. Biography request
    bio_res = delegator.delegate("create a 1500 words biography of Ada Lovelace")
    assert bio_res.declined_single_turn is True
    assert any("BiographyAda" in a for a in bio_res.spawned_agents)
    assert len(bio_res.created_skills) == 3

    # 3. Project details request
    proj_res = delegator.delegate("generate comprehensive project details for an ecommerce platform")
    assert proj_res.declined_single_turn is True
    assert len(proj_res.spawned_groups) == 4
    assert len(proj_res.spawned_agents) == 9


def test_response_planner_delegates_3000_line_request_dynamically() -> None:
    planner = ResponsePlanner(enable_web_research=False)
    norm = NormalizedInput(
        message_id="m1",
        raw_text="generate a technical report about 3000 lines",
        normalized_text="generate a technical report about 3000 lines",
        tokens=["generate", "a", "technical", "report", "about", "3000", "lines"],
    )
    hyp = IntentHypothesis(
        intent_id="task_request",
        domain="technical",
        confidence=0.9,
        is_clarification_required=False,
    )
    with patch.object(planner, "realize_with_llm", return_value=None):
        plan = planner.plan("direct_answer", norm, hyp)
    assert plan.action_type == "direct_answer"
    assert "Research & Intelligence Group" in plan.suggested_text
    assert "TechnicalReportExecutiveDirector" in plan.suggested_text


def test_quality_safety_gate_normalizes_grammar() -> None:
    gate = QualitySafetyGate()
    plan = ResponsePlan(
        plan_id="p1",
        action_type="direct_answer",
        suggested_text="hello   world from cognitive pipeline",
        target_concept="general",
        proposed_follow_up="How can I assist further?",
    )
    res = gate.validate(plan)
    assert res.is_valid is True
    assert res.sanitized_output == "Hello world from cognitive pipeline."


def test_live_activity_tracker_captures_agents_groups_and_api_snapshot() -> None:
    from fastapi.testclient import TestClient
    from genesis.api.server import app
    from genesis.cognitive.modules.live_tracker import global_live_tracker

    global_live_tracker.clear()
    delegator = AutonomousTaskDelegator(enable_web_research=False)
    delegator.delegate("write a 2000 word technical report on distributed tracing")

    snap = global_live_tracker.snapshot(limit=100)
    assert snap["summary"]["total_tracked_agents"] == 8  # 4 groups x 2 spawned ephemeral agents
    assert len(snap["missions"]) == 1
    assert snap["missions"][0]["status"] == "completed"
    assert len(snap["groups"]) == 4
    event_types = {e["event_type"] for e in snap["recent_events"]}
    assert {"mission_started", "group_started", "agent_spawned", "agent_working", "agent_terminated", "group_completed", "mission_completed"}.issubset(event_types)

    client = TestClient(app)
    resp = client.get("/api/live/status")
    assert resp.status_code == 200
    body = resp.json()
    assert body["summary"]["total_tracked_agents"] == 8


def test_self_learning_adaptive_calibration_and_persistence(tmp_path) -> None:
    from genesis.cognitive.modules.learning_evaluation_engine import LearningEvaluationEngine

    state_file = tmp_path / "learning_state.json"
    engine = LearningEvaluationEngine(persistence_path=state_file)
    engine.record_evaluation("t1", "knowledge_question", 0.9, is_correct=False)
    engine.record_evaluation("t2", "knowledge_question", 0.85, is_correct=False)

    # Recurring failures should auto-draft a proposal and damp overconfident predictions
    assert len(engine.proposals) == 1
    calibrated = engine.calibrate_confidence("knowledge_question", 0.9)
    assert calibrated < 0.9

    # Reload from disk and verify persistence
    reloaded = LearningEvaluationEngine(persistence_path=state_file)
    assert reloaded.generate_report()["total_turns"] == 2
    assert len(reloaded.proposals) == 1


def test_reasoning_engine_memory_grounding_contradiction_and_decomposition() -> None:
    from genesis.cognitive.contracts.models import MemoryRecord, SemanticRepresentation
    from genesis.cognitive.modules.reasoning_engine import ReasoningEngine

    engine = ReasoningEngine()
    norm = NormalizedInput(
        message_id="m_contra",
        raw_text="Why does caching not improve latency here?",
        normalized_text="Why does caching not improve latency here?",
        tokens=["Why", "does", "caching", "not", "improve", "latency", "here"],
    )
    sem = SemanticRepresentation(message_id="m_contra", entities=[], relations=[], lexical_senses=[])
    hyp = IntentHypothesis(
        intent_id="knowledge_question",
        domain="engineering",
        confidence=0.85,
        is_clarification_required=False,
    )
    mem = MemoryRecord(
        record_id="mem_1",
        record_type="episodic_block",
        payload={"user_normalized": "Caching improves latency significantly in this service."},
        hash_sha256="a" * 64,
        prev_hash="0" * 64,
        timestamp=1.0,
    )
    out = engine.reason(norm, sem, [hyp], memories=[mem])
    premises_joined = "\n".join(out["evidence"].premises)
    assert "RECALLED MEMORY:" in premises_joined
    assert "CONTRADICTION CHECK:" in premises_joined
    assert "ANALYTICAL DECOMPOSITION (causal_explanation):" in premises_joined
    assert out["needs_clarification"] is True


def test_zero_llm_compute_fast_path_for_greetings_and_status() -> None:
    planner = ResponsePlanner(enable_web_research=False)
    for text, intent in [("hi", "social_greeting"), ("what are you doing", "general_conversation")]:
        norm = NormalizedInput(
            message_id="m_fast",
            raw_text=text,
            normalized_text=text,
            tokens=text.split(),
        )
        hyp = IntentHypothesis(
            intent_id=intent,
            domain="general",
            confidence=0.95,
            is_clarification_required=False,
        )
        with patch.object(planner, "realize_with_llm") as mock_llm:
            plan = planner.plan("empathic_chat" if intent == "social_greeting" else "direct_answer", norm, hyp)
            mock_llm.assert_not_called()
            assert len(plan.suggested_text) > 10
            if text == "what are you doing":
                assert "neural concept network" in plan.suggested_text.lower()


def test_full_cognitive_independence_when_llm_off(monkeypatch) -> None:
    from genesis.cognitive.contracts.models import ReasoningEvidence

    monkeypatch.setenv("COGNITIVE_LLM_MODE", "off")
    planner = ResponsePlanner(enable_web_research=False)

    # 1. Knowledge answer from neural concept network without any LLM call
    norm = NormalizedInput(
        message_id="m_neural",
        raw_text="what is caching?",
        normalized_text="what is caching?",
        tokens=["what", "is", "caching"],
    )
    hyp = IntentHypothesis(
        intent_id="query_information",
        domain="engineering",
        confidence=0.9,
        is_clarification_required=False,
    )
    evidence = ReasoningEvidence(
        premises=["NEURAL CONCEPT ASSOCIATIONS: caching -> [latency, memory, redis]"],
        derivation_steps=["Step 1: Neural concept lookup"],
        formal_model="Bayesian Epistemic Inference O(1)",
        epistemic_confidence=0.9,
        iteration_count=1,
    )
    with patch.object(planner, "realize_with_llm") as mock_llm:
        plan = planner.plan("direct_answer", norm, hyp, reasoning_evidence=evidence)
        mock_llm.assert_not_called()
        assert "neural concept network" in plan.suggested_text.lower()
        assert "latency" in plan.suggested_text.lower()

    # 2. Oversized multi-group delegation without any LLM call
    norm_big = NormalizedInput(
        message_id="m_big",
        raw_text="write a 2000 word technical report on api gateways",
        normalized_text="write a 2000 word technical report on api gateways",
        tokens=["write", "a", "2000", "word", "technical", "report", "on", "api", "gateways"],
    )
    with patch.object(planner, "realize_with_llm") as mock_llm:
        plan_big = planner.plan("direct_answer", norm_big, hyp)
        mock_llm.assert_not_called()
        assert "Research & Intelligence Group" in plan_big.suggested_text


def test_self_code_awareness_restricted_to_master_admin(monkeypatch, tmp_path) -> None:
    from genesis.api.auth import initialize_auth_database, is_master_admin, provision_master_admin

    monkeypatch.setenv("GENESIS_MASTER_ADMIN", "karnan")
    monkeypatch.setenv("GENESIS_MASTER_ADMIN_PASSWORD", "SecureAdminPassword123!")
    monkeypatch.setenv("GENESIS_AUTH_DATABASE_PATH", str(tmp_path / "auth.db"))
    initialize_auth_database()
    provision_master_admin()
    assert is_master_admin("karnan") is True
    assert is_master_admin("guest_user") is False
    assert is_master_admin(None) is False

    planner = ResponsePlanner(enable_web_research=False)
    norm = NormalizedInput(
        message_id="m_code",
        raw_text="what part of code is used for the perception?",
        normalized_text="what part of code is used for the perception?",
        tokens=["what", "part", "of", "code", "is", "used", "for", "the", "perception"],
    )
    hyp = IntentHypothesis(
        intent_id="query_information",
        domain="engineering",
        confidence=0.9,
        is_clarification_required=False,
    )

    # Non-admin must be denied
    denied = planner.plan("direct_answer", norm, hyp, is_master_admin=False)
    assert "restricted exclusively to the master admin" in denied.suggested_text.lower()
    assert "src/genesis" not in denied.suggested_text

    # Master Admin gets real AST-analyzed codebase answer
    allowed = planner.plan("direct_answer", norm, hyp, is_master_admin=True)
    assert "master admin code analysis" in allowed.suggested_text.lower()
    assert "perception" in allowed.suggested_text.lower()
    assert "src/genesis/" in allowed.suggested_text


def test_interactive_deep_exploration_and_followup_chapters(tmp_path) -> None:
    from pathlib import Path

    state_file = tmp_path / "curriculum_state.json"
    delegator = AutonomousTaskDelegator(
        enable_web_research=False,
        curriculum_state_path=state_file,
    )

    # 1. Intent-driven trigger without word count
    should_delegate, desc = delegator.detect_oversized_request("explain django in detail")
    assert should_delegate is True
    assert desc == "interactive deep dive"

    # 2. First turn delivers complete Chapter 1 + titled next questions
    ch1_res = delegator.delegate("explain django in detail")
    assert "1. Introduction & Objectives" in ch1_res.final_document
    assert "### Overview & Objectives" in ch1_res.final_document
    assert "### Key Takeaways" in ch1_res.final_document
    assert "## Next Chapters & Questions to Explore" in ch1_res.final_document
    assert "2. Prerequisites & Environment Setup" in ch1_res.final_document
    assert state_file.exists()

    # 3. Follow-up "next" advances to Chapter 2 and updates the evolving artifact
    should_continue, cont_desc = delegator.detect_oversized_request("next")
    assert should_continue is True
    assert cont_desc == "interactive chapter continuation"

    ch2_res = delegator.delegate("next")
    assert "2. Prerequisites & Environment Setup" in ch2_res.final_document
    assert "Interactive Chapter 2 of" in ch2_res.final_document
    assert ch2_res.artifact_filename == ch1_res.artifact_filename

    artifact_text = (Path("data/artifacts") / ch2_res.artifact_filename).read_text(encoding="utf-8")
    assert "- [x] 1. Introduction & Objectives" in artifact_text
    assert "- [x] 2. Prerequisites & Environment Setup" in artifact_text


def test_explain_detail_phrasings_and_inline_chat_without_monitor(tmp_path) -> None:
    from genesis.cognitive.contracts.models import CognitiveState

    state_file = tmp_path / "curriculum_state.json"
    planner = ResponsePlanner(enable_web_research=False)
    planner.task_delegator.curriculum_state_path = state_file

    # 1. "explain detail about django" must trigger interactive chapter in the same chat
    norm = NormalizedInput(
        message_id="m_django",
        raw_text="explain detail about django",
        normalized_text="explain detail about django",
        tokens=["explain", "detail", "about", "django"],
    )
    hyp = IntentHypothesis(
        intent_id="knowledge_question",
        domain="technical",
        confidence=0.9,
        is_clarification_required=False,
    )
    plan = planner.plan("direct_answer", norm, hyp)
    assert "### Overview & Objectives" in plan.suggested_text
    assert "## Next Chapters & Questions to Explore" in plan.suggested_text
    assert "/monitor" not in plan.suggested_text

    # 2. Vague follow-up "in detail" with active_topic="django" expands and answers inline
    state_file.unlink(missing_ok=True)
    cog_state = CognitiveState(session_id="s1", turn_index=1, active_topic="django", active_concept="django")
    followup_norm = NormalizedInput(
        message_id="m_followup",
        raw_text="in detail",
        normalized_text="in detail",
        tokens=["in", "detail"],
    )
    followup_plan = planner.plan("direct_answer", followup_norm, hyp, cognitive_state=cog_state)
    assert "Django" in followup_plan.suggested_text
    assert "### Overview & Objectives" in followup_plan.suggested_text
    assert "/monitor" not in followup_plan.suggested_text


def test_self_awareness_architecture_and_provenance() -> None:
    planner = ResponsePlanner(enable_web_research=False)
    hyp = IntentHypothesis(
        intent_id="query_information",
        domain="engineering",
        confidence=0.9,
        is_clarification_required=False,
    )

    # 1. Provenance query: live AST introspection vs static document
    prov_norm = NormalizedInput(
        message_id="m_prov",
        raw_text="is that did you read from any static document or live code",
        normalized_text="is that did you read from any static document or live code",
        tokens=["is", "that", "did", "you", "read", "from", "any", "static", "document", "or", "live", "code"],
    )
    prov_plan = planner.plan("direct_answer", prov_norm, hyp, is_master_admin=True)
    assert "live AST introspection" in prov_plan.suggested_text
    assert "ast.parse()" in prov_plan.suggested_text

    # 2. Architecture query (even with typo "architecutre"): returns Python subsystems, not Java
    arch_norm = NormalizedInput(
        message_id="m_arch",
        raw_text="what is the architecutre implement in ziya",
        normalized_text="what is the architecutre implement in ziya",
        tokens=["what", "is", "the", "architecutre", "implement", "in", "ziya"],
    )
    arch_plan = planner.plan("direct_answer", arch_norm, hyp, is_master_admin=True)
    assert "Python" in arch_plan.suggested_text
    assert "cognitive" in arch_plan.suggested_text
    assert "Java" not in arch_plan.suggested_text
