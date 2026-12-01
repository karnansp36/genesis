"""Integration Tests for Python Cognitive AI Pipeline Orchestrator"""

import asyncio
import pytest
from genesis.cognitive.pipeline import CognitiveOrchestrator


def test_pipeline_multiturn_interaction_and_pronoun_resolution():
    async def _run():
        orchestrator = CognitiveOrchestrator(session_id="test-multiturn-py")

        # Turn 1: Introduce topic
        turn1 = await orchestrator.process_turn("How is the nginx proxy performing?")
        assert turn1["turn_count"] == 1
        assert turn1["validation"].has_metadata_leak is False
        assert orchestrator.conversation_state.get_state().active_topic == "nginx"

        # Turn 2: Pronoun reference "it"
        turn2 = await orchestrator.process_turn("Can you restart it?")
        assert turn2["turn_count"] == 2
        assert turn2["top_intent"] == "execute_command"
        assert turn2["validation"].has_metadata_leak is False

        # Turn 3: Elliptical follow-up "Why?"
        turn3 = await orchestrator.process_turn("Why?")
        assert turn3["turn_count"] == 3
        assert turn3["top_intent"] == "seek_clarification"
        assert turn3["validation"].has_metadata_leak is False

        # Memory ledger audit verification
        assert orchestrator.memory_engine.size == 3
        integrity = orchestrator.memory_engine.verify_integrity()
        assert integrity["valid"] is True
        assert integrity["records_verified"] == 3

    asyncio.run(_run())


def test_pipeline_rule_9_zero_metadata_leaks():
    async def _run():
        orchestrator = CognitiveOrchestrator()
        res = await orchestrator.process_turn("Status of database")

        assert res["validation"].is_valid is True
        assert res["validation"].has_metadata_leak is False
        assert "<thinking>" not in res["user_response"]
        assert "confidence:" not in res["user_response"]
        assert "ReasoningEvidence" not in res["user_response"]
        assert "sha256" not in res["user_response"]

    asyncio.run(_run())


def test_pipeline_rule_10_hypothesized_goals_only():
    async def _run():
        orchestrator = CognitiveOrchestrator()
        await orchestrator.process_turn("Deploy the latest build to production")

        active_goals = orchestrator.goal_manager.get_active_goals()
        assert len(active_goals) == 0, "No inferred goal may become active autonomously"

        pending_goals = orchestrator.goal_manager.get_pending_confirmation_goals()
        assert len(pending_goals) >= 1
        assert pending_goals[0].status == "hypothesized"

    asyncio.run(_run())
