"""Unit tests for human conversation replay and user-taught knowledge induction."""

from genesis.memory.dual_memory import DualMemorySystem
from genesis.memory.events import EventType
from genesis.reasoning.dialogue import HumanDialogueEngine


def test_dialogue_learns_from_user_statement(tmp_path):
    dual = DualMemorySystem(persistence_dir=tmp_path)
    engine = HumanDialogueEngine()
    kb = {"english_knowledge": {"vocabulary": [], "relations": [], "definitions": {}}}

    # User teaches a new definition / fact
    user_msg = "Photosynthesis is a biochemical process that converts sunlight into chemical energy."
    reply = engine.respond(user_msg, kb, current_goal="Biology", genesis_memory=dual)

    assert "Thank you for teaching me" in reply
    assert "photosynthesis" in kb["english_knowledge"]["definitions"]
    assert "biochemical" in kb["english_knowledge"]["definitions"]["photosynthesis"]


def test_dialogue_replays_previous_chats(tmp_path):
    dual = DualMemorySystem(persistence_dir=tmp_path)
    engine = HumanDialogueEngine()
    kb = {"english_knowledge": {"vocabulary": [], "relations": [], "definitions": {}}}

    # Record some chat exchanges in episodic ledger
    dual.record_experience(
        EventType.OBSERVATION,
        {
            "type": "chat_exchange",
            "user_message": "What is gravity?",
            "aura_reply": "Gravity is a fundamental physical interaction.",
            "goal": "Physics",
        },
        actor="human_conversation",
    )
    dual.record_experience(
        EventType.OBSERVATION,
        {
            "type": "chat_exchange",
            "user_message": "What is an electron?",
            "aura_reply": "An electron is a subatomic particle with negative charge.",
            "goal": "Physics",
        },
        actor="human_conversation",
    )

    # Ask AURA to replay
    reply = engine.respond("Can you replay what we talked about earlier?", kb, current_goal="Physics", genesis_memory=dual)
    assert "episodic memory" in reply.lower()
    assert "What is gravity?" in reply
    assert "What is an electron?" in reply


def test_sleep_cycle_replays_conversations(tmp_path):
    from genesis.dreaming.consolidation import DreamConsolidator

    dual = DualMemorySystem(persistence_dir=tmp_path)
    consolidator = DreamConsolidator(dual)

    # Append a chat exchange
    dual.record_experience(
        EventType.OBSERVATION,
        {
            "type": "chat_exchange",
            "user_message": "Explain dialogue",
            "aura_reply": "Dialogue is a structured exchange of ideas.",
            "goal": "Communication",
        },
        actor="human_conversation",
    )

    report = consolidator.run_sleep_cycle()
    assert "replayed_conversations" in report
    assert report["replayed_conversations"] >= 1
