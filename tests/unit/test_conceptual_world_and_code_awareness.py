"""Unit tests for Conceptual World Modeling and Self-Code Awareness."""

from genesis.communication.orchestrator import ConversationalOrchestrator, InteractionCategory
from genesis.core.code_awareness import SelfCodeAwarenessEngine
from genesis.learning.conceptual_world import ConceptualWorldEngine


def test_conceptual_world_deconstruct_story():
    """Verify conceptual deconstruction of storytelling domain into structured pillars."""
    engine = ConceptualWorldEngine()
    schema = engine.deconstruct_domain("learn to write a story")

    assert schema.domain_name == "storytelling"
    assert "Character Agency & Motivation" in schema.core_pillars
    assert "Three-Act Dramatic Tension" in schema.core_pillars
    assert len(schema.causal_mechanisms) >= 3
    assert "Protagonist" in schema.entities


def test_simulate_story_world():
    """Verify narrative world simulation with characters, state transitions, and synthesized story."""
    engine = ConceptualWorldEngine()
    sim = engine.simulate_story_world(prompt="Write a story about an astronomer in a clockwork tower")

    assert sim["protagonist"]["name"] == "Elena"
    assert sim["antagonist"]["name"] == "Vane"
    assert len(sim["narrative_arc"]) == 5

    # Verify tension curve has an initial build and climax peak
    tensions = sim["tension_curve"]
    assert max(tensions) > 0.85
    assert tensions[-1] < max(tensions)  # Resolution lower than climax

    # Verify story text is rich, coherent, and grounded
    prose = sim["story_prose"]
    assert "Elena" in prose
    assert "Vane" in prose
    assert len(prose.split()) > 200


def test_self_code_awareness_scanning():
    """Verify that Genesis can scan and introspect its own source code files."""
    awareness = SelfCodeAwarenessEngine()
    code_map = awareness.scan_codebase()

    assert len(code_map) >= 20
    # Must identify core subsystems
    subsystems = {summary.subsystem for summary in code_map.values()}
    assert "communication" in subsystems
    assert "core" in subsystems
    assert "learning" in subsystems
    assert "reasoning" in subsystems

    overview = awareness.get_architecture_overview()
    assert overview["total_files"] >= 20
    assert overview["total_loc"] > 5000


def test_synthesize_and_promote_tool():
    """Verify autonomous tool synthesis, sandboxed unit testing, and dynamic promotion."""
    awareness = SelfCodeAwarenessEngine()
    code = (
        "def compute_manhattan_distance(p1: tuple, p2: tuple) -> int:\n"
        "    '''Calculate Manhattan L1 distance between two points.'''\n"
        "    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])\n"
    )
    result = awareness.synthesize_and_verify_tool(
        tool_name="compute_manhattan_distance",
        purpose="L1 Distance",
        code_body=code,
        test_inputs_and_expected=[
            (((0, 0), (3, 4)), 7),
            (((1, 2), (4, 6)), 7),
        ],
    )

    assert result.syntax_valid is True
    assert result.tests_passed is True
    assert result.promoted is True
    assert "compute_manhattan_distance" in awareness.active_runtime_tools

    # Test direct execution of newly synthesized and promoted capability
    fn = awareness.active_runtime_tools["compute_manhattan_distance"]
    assert fn((0, 0), (5, 5)) == 10


def test_orchestrator_handles_story_concept():
    """Verify orchestrator dynamically simulates and produces story when requested."""
    orchestrator = ConversationalOrchestrator()
    resp = orchestrator.process("How do I learn to write a story? Walk me through the concepts and world.")

    assert resp.category == InteractionCategory.CONCEPTUAL_WORLD
    assert resp.intent == "simulate_narrative_world"
    assert "Deep Conceptual World" in resp.reply
    assert "Conceptual Pillars" in resp.reply
    assert "Protagonist" in resp.reply
    assert "The Resonance of the Spire" in resp.reply


def test_orchestrator_handles_code_awareness():
    """Verify orchestrator can introspect its own code and report blueprint."""
    orchestrator = ConversationalOrchestrator()
    resp = orchestrator.process("Are you own code aware? What is your codebase architecture?")

    assert resp.category == InteractionCategory.CODE_AWARENESS
    assert "Self-Code Awareness Blueprint" in resp.reply
    assert "Total Architecture Files" in resp.reply
    assert "`communication`" in resp.reply or "`core`" in resp.reply
