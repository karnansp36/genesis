"""Unit Tests for Python Cognitive AI Modules 1 through 13"""

import pytest
from genesis.cognitive.contracts import UserMessage
from genesis.cognitive.modules import (
    InputIntelligence,
    SemanticUnderstanding,
    IntentInference,
    PragmaticReasoning,
    ConversationStateManager,
    ReferenceResolver,
    MemoryEngine,
    UserWorldModel,
    GoalManager,
    ReasoningEngine,
    ResponsePlanner,
    QualitySafetyGate,
    LearningEvaluationEngine,
)


def make_user_msg(text: str, channel: str = "web") -> UserMessage:
    return UserMessage(
        message_id="msg_test_01",
        session_id="sess_test",
        raw_text=text,
        timestamp=1700000000.0,
        channel=channel,  # type: ignore
    )


def test_module_1_input_intelligence_normalization():
    input_intel = InputIntelligence()
    msg = make_user_msg("pls halp me check teh databse probelm definately")
    norm = input_intel.process(msg)

    assert norm.raw_text == "pls halp me check teh databse probelm definately"
    assert "please" in norm.normalized_text
    assert "help" in norm.normalized_text
    assert "the" in norm.normalized_text
    assert "problem" in norm.normalized_text
    assert "definitely" in norm.normalized_text
    assert len(norm.corrections) >= 4


def test_module_2_semantic_understanding():
    semantic = SemanticUnderstanding()
    input_intel = InputIntelligence()
    msg = make_user_msg("The nginx server is running great today")
    norm = input_intel.process(msg)

    rep = semantic.process(norm)
    assert any(e.category == "system_component" and e.name == "nginx" for e in rep.entities)
    assert any(e.category == "date_time" and e.name == "today" for e in rep.entities)
    assert len(rep.triples) > 0
    assert len(rep.lexical_senses) > 0


def test_module_3_intent_inference():
    intent_infer = IntentInference()
    input_intel = InputIntelligence()
    semantic = SemanticUnderstanding()

    msg = make_user_msg("Can you please restart the nginx server?")
    norm = input_intel.process(msg)
    sem = semantic.process(norm)

    hypotheses = intent_infer.process(norm, sem)
    assert len(hypotheses) >= 1
    assert hypotheses[0].intent_id == "execute_command"
    assert hypotheses[0].confidence >= 0.8
    assert hypotheses[0].confidence <= 1.0


def test_module_4_pragmatic_reasoning():
    pragmatics = PragmaticReasoning()
    input_intel = InputIntelligence()
    semantic = SemanticUnderstanding()

    msg = make_user_msg("Can you check the server? It is very slow")
    norm = input_intel.process(msg)
    sem = semantic.process(norm)

    from genesis.cognitive.contracts import IntentHypothesis
    hypos = [IntentHypothesis(
        intent_id="execute_command",
        domain="operations",
        confidence=0.9,
        evidence_tokens=["check", "server"],
    )]

    result = pragmatics.process(norm, sem, hypos)
    assert result["speech_act"] == "directive"
    assert result["is_implicit_request"] is True
    assert len(result["implicatures"]) >= 1


def test_module_5_conversation_state_manager():
    state_mgr = ConversationStateManager("test-sess")
    assert state_mgr.get_state().turn_index == 0

    state_mgr.advance_turn(
        new_topic="database",
        discourse_entities=["postgres", "cluster"],
    )

    state1 = state_mgr.get_state()
    assert state1.turn_index == 1
    assert state1.active_topic == "database"
    assert state1.discourse_stack == ["postgres", "cluster"]


def test_module_6_reference_resolver():
    resolver = ReferenceResolver()
    input_intel = InputIntelligence()
    semantic = SemanticUnderstanding()
    state_mgr = ConversationStateManager()

    state_mgr.advance_turn(new_topic="traefik", discourse_entities=["traefik"])

    # Pronoun resolution
    norm_pronoun = input_intel.process(make_user_msg("Is it running?"))
    sem_pronoun = semantic.process(norm_pronoun)
    res = resolver.resolve(norm_pronoun, sem_pronoun, state_mgr.get_state())
    assert res["has_resolutions"] is True
    assert res["anaphora_resolutions"][0]["resolved_to"] == "traefik"

    # Ellipsis resolution ("Why?")
    norm_why = input_intel.process(make_user_msg("Why?"))
    sem_why = semantic.process(norm_why)
    res_why = resolver.resolve(norm_why, sem_why, state_mgr.get_state())
    assert res_why["is_elliptical"] is True
    assert "traefik" in res_why["ellipsis_expansion"]


def test_module_7_memory_engine_sha256_ledger():
    memory = MemoryEngine()

    rec1 = memory.store(
        record_type="semantic_triple",
        payload={"subject": "postgres", "predicate": "listens_on", "target": "5432"},
    )
    rec2 = memory.store(
        record_type="episodic_block",
        payload={"action": "backup", "time": "10:00"},
    )

    assert memory.size == 2
    assert rec2.payload["prev_hash"] == rec1.hash_sha256

    integrity = memory.verify_integrity()
    assert integrity["valid"] is True
    assert integrity["records_verified"] == 2

    recalled = memory.recall("backup")
    assert len(recalled) == 1


def test_module_8_user_world_model_confirmed_vs_assumed():
    world = UserWorldModel("user_123")
    world.set_fact("favorite_language", "python", "assumed", 0.7)

    fact = world.get_fact("favorite_language")
    assert fact["status"] == "assumed"
    assert fact["confidence"] == 0.7

    world.confirm_fact("favorite_language")
    confirmed = world.get_fact("favorite_language")
    assert confirmed["status"] == "confirmed"
    assert confirmed["confidence"] == 1.0


def test_module_9_goal_manager_rule_10():
    goal_mgr = GoalManager()

    # Rule 10: Inferred goal starts in hypothesized
    goal = goal_mgr.propose_goal("Upgrade database container", confidence=0.8)
    assert goal.status == "hypothesized"

    # Direct activation from hypothesized must be blocked
    with pytest.raises(ValueError):
        goal_mgr.transition(goal.goal_id, "active")

    # Valid lifecycle: hypothesized -> confirming -> confirmed -> active -> achieved
    goal_mgr.request_confirmation(goal.goal_id)
    assert goal_mgr.get_goal(goal.goal_id).status == "confirming"

    goal_mgr.confirm_goal(goal.goal_id)
    assert goal_mgr.get_goal(goal.goal_id).status == "confirmed"

    goal_mgr.activate_goal(goal.goal_id)
    assert goal_mgr.get_goal(goal.goal_id).status == "active"

    goal_mgr.update_progress(goal.goal_id, 1.0)
    assert goal_mgr.get_goal(goal.goal_id).status == "achieved"


def test_module_10_reasoning_engine_bounded_iterations():
    reasoning = ReasoningEngine(max_iterations=5, timeout_ms=1500)
    input_intel = InputIntelligence()
    semantic = SemanticUnderstanding()
    intent_infer = IntentInference()

    norm = input_intel.process(make_user_msg("Show me the logs"))
    sem = semantic.process(norm)
    hypos = intent_infer.process(norm, sem)

    outcome = reasoning.reason(norm, sem, hypos)
    assert outcome["evidence"].iteration_count <= 5
    assert 0.0 <= outcome["evidence"].epistemic_confidence <= 1.0
    assert isinstance(outcome["needs_clarification"], bool)


def test_module_11_response_planner_ziya_persona():
    planner = ResponsePlanner(persona_name="Ziya")
    input_intel = InputIntelligence()
    norm = input_intel.process(make_user_msg("Hi there!"))

    from genesis.cognitive.contracts import IntentHypothesis
    plan = planner.plan(
        action_type="empathic_chat",
        normalized_input=norm,
        top_hypothesis=IntentHypothesis(
            intent_id="social_greeting",
            domain="social",
            confidence=0.95,
        ),
    )

    assert any(w in plan.suggested_text.lower() for w in ["hello", "hey", "hi", "connect", "good"])
    assert "confidence" not in plan.suggested_text
    assert "ReasoningEvidence" not in plan.suggested_text


def test_module_12_quality_safety_gate_anti_leak_rule_9():
    gate = QualitySafetyGate()

    from genesis.cognitive.contracts import ResponsePlan
    bad_plan = ResponsePlan(
        plan_id="plan_bad",
        action_type="direct_answer",
        suggested_text="Found it. <thinking>confidence: 0.95</thinking>",
    )
    val = gate.validate(bad_plan)
    assert val.has_metadata_leak is True
    assert "<thinking>" not in val.sanitized_output
    assert "confidence: 0.95" not in val.sanitized_output

    clean_plan = ResponsePlan(
        plan_id="plan_clean",
        action_type="direct_answer",
        suggested_text="The system is running smoothly.",
    )
    val_clean = gate.validate(clean_plan)
    assert val_clean.is_valid is True
    assert val_clean.has_metadata_leak is False


def test_module_13_learning_evaluation_engine_brier_calibration():
    learning = LearningEvaluationEngine()

    learning.record_evaluation(
        turn_id="turn_1",
        predicted_intent="query_status",
        confidence=0.90,
        is_correct=True,
    )
    learning.record_evaluation(
        turn_id="turn_2",
        predicted_intent="execute_command",
        confidence=0.90,
        is_correct=False,
    )

    report = learning.generate_report()
    assert report["total_turns"] == 2
    assert report["accuracy"] == 0.5
    assert report["mean_brier_score"] == 0.41
    assert report["failures_count"] == 1


def test_conversational_pragmatics_and_banter():
    from genesis.cognitive.modules.input_intelligence import InputIntelligence
    from genesis.cognitive.modules.semantic_understanding import SemanticUnderstanding
    from genesis.cognitive.modules.intent_inference import IntentInference
    from genesis.cognitive.modules.pragmatic_reasoning import PragmaticReasoning
    from genesis.cognitive.modules.response_planner import ResponsePlanner

    input_intel = InputIntelligence()
    semantic_mod = SemanticUnderstanding()
    intent_mod = IntentInference()
    pragmatic_mod = PragmaticReasoning()
    planner = ResponsePlanner(ollama_url="http://127.0.0.1:9999")

    # Test 1: Banter ("i just kidding")
    msg1 = UserMessage(message_id="m1", session_id="s1", timestamp=123.4, raw_text="i just kidding")
    norm1 = input_intel.process(msg1)
    sem1 = semantic_mod.process(norm1)
    hyp1 = intent_mod.process(norm1, sem1)
    assert hyp1[0].intent_id == "social_playful_banter"
    prag1 = pragmatic_mod.process(norm1, sem1, hyp1)
    assert prag1["speech_act"] == "expressive"
    plan1 = planner.plan("empathic_chat", norm1, hyp1[0], pragmatics=prag1)
    assert any(w in plan1.suggested_text.lower() for w in ["haha", "got me", "fair enough"])

    # Test 2: Architectural critique ("why it is hard code")
    msg2 = UserMessage(message_id="m2", session_id="s1", timestamp=124.0, raw_query="why it is hard code", raw_text="why it is hard code what if am asking for some toher qns")
    norm2 = input_intel.process(msg2)
    sem2 = semantic_mod.process(norm2)
    hyp2 = intent_mod.process(norm2, sem2)
    assert hyp2[0].intent_id == "architectural_critique"
    prag2 = pragmatic_mod.process(norm2, sem2, hyp2)
    plan2 = planner.plan("direct_answer", norm2, hyp2[0], pragmatics=prag2)
    assert "cognitive" in plan2.suggested_text.lower() or "architecture" in plan2.suggested_text.lower()


def test_response_planner_stops_only_auto_launched_ollama(monkeypatch):
    import os
    import shutil
    import subprocess
    import httpx
    from genesis.cognitive.modules.response_planner import ResponsePlanner

    # Case 1: Ollama was already running externally -> stop_ollama_server should do nothing.
    class _OkResp:
        status_code = 200

    monkeypatch.setattr(httpx, "get", lambda *args, **kwargs: _OkResp())
    planner_existing = ResponsePlanner(ollama_url="http://127.0.0.1:11434")
    assert planner_existing.ensure_ollama_server() is True
    assert planner_existing._ollama_process is None
    assert planner_existing.stop_ollama_server() is False

    # Case 2: Ollama was offline and auto-launched -> stop_ollama_server terminates it.
    calls = {"get": 0, "killpg": []}

    def _fake_get(*args, **kwargs):
        calls["get"] += 1
        if calls["get"] == 1:
            raise ConnectionError("offline")
        return _OkResp()

    class _FakeProc:
        pid = 43210

        def __init__(self):
            self.waited = False

        def poll(self):
            return None

        def wait(self, timeout=None):
            self.waited = True
            return 0

        def terminate(self):
            pass

    fake_proc = _FakeProc()
    monkeypatch.setattr(httpx, "get", _fake_get)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/ollama")
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: fake_proc)
    if hasattr(os, "killpg"):
        monkeypatch.setattr(os, "killpg", lambda pid, sig: calls["killpg"].append((pid, sig)))

    planner_auto = ResponsePlanner(ollama_url="http://127.0.0.1:11434")
    assert planner_auto.ensure_ollama_server() is True
    assert planner_auto._ollama_process is fake_proc
    assert planner_auto.stop_ollama_server() is True
    assert fake_proc.waited is True
    if hasattr(os, "killpg"):
        assert len(calls["killpg"]) == 1
        assert calls["killpg"][0][0] == 43210
    # Idempotent second call
    assert planner_auto.stop_ollama_server() is False
