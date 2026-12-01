"""Herbert Clark's Common Ground, Discourse Tracking, and Conversational Repair Engine.

Implements:
1. Mutual Belief and Common Ground Tracking (Clark & Brennan, 1991).
2. Grounding Status: PROPOSED -> ACKNOWLEDGED -> CONFIRMED -> MUTUAL_COMMON_GROUND.
3. Conversational Obligations & Agenda Commitments (Plato/ConvLab-3 inspired).
4. Conversational Repair Mechanisms (Self-repair, other-initiated repair, clarification).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any


class GroundingStatus(str, Enum):
    """Lifecycle states of shared propositions in Common Ground."""

    PROPOSED = "proposed"                  # Introduced by one speaker, awaiting uptake
    ACKNOWLEDGED = "acknowledged"          # Backchanneled or received
    CONFIRMED = "confirmed"                # Explicitly ratified by interlocutor
    MUTUAL_COMMON_GROUND = "mutual_ground" # Fully shared background belief
    CHALLENGED = "challenged"              # Questioned or contested
    REPAIRED = "repaired"                  # Resolved after misunderstanding


@dataclass
class SharedProposition:
    """A single factual claim or concept active in Common Ground."""

    prop_id: str
    subject: str
    predicate: str
    object_val: str
    introduced_by: str   # "user" or "genesis"
    status: GroundingStatus = GroundingStatus.PROPOSED
    turn_introduced: int = 1
    evidence_text: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class ConversationalObligation:
    """An open discourse obligation (e.g. question to answer, clarification to resolve)."""

    obligation_id: str
    source_turn: int
    obligation_type: str  # "answer_question", "clarify_term", "pedagogical_step", "follow_up"
    topic: str
    status: str = "open"  # "open", "in_progress", "fulfilled", "cancelled"


class CommonGroundTracker:
    """Tracks evolving mutual knowledge and conversational obligations across turns."""

    def __init__(self) -> None:
        self.mutual_knowledge: dict[str, SharedProposition] = {}
        self.open_obligations: list[ConversationalObligation] = []
        self.active_repair: dict[str, Any] | None = None
        self.discourse_agenda: list[str] = []

    def register_proposition(
        self,
        subject: str,
        predicate: str,
        object_val: str,
        introduced_by: str,
        turn_num: int,
        evidence: str = "",
    ) -> SharedProposition:
        """Register a newly proposed fact into conversational state."""
        prop_id = f"cg_{subject}_{predicate}_{int(time.time() * 1000)}"
        prop = SharedProposition(
            prop_id=prop_id,
            subject=subject,
            predicate=predicate,
            object_val=object_val,
            introduced_by=introduced_by,
            status=GroundingStatus.PROPOSED,
            turn_introduced=turn_num,
            evidence_text=evidence,
        )
        self.mutual_knowledge[prop_id] = prop
        return prop

    def ratify_propositions(self, turn_text: str) -> list[str]:
        """Upgrade PROPOSED to CONFIRMED / MUTUAL_GROUND if user signals agreement."""
        agreements = ["yes", "exactly", "makes sense", "i agree", "right", "understood", "got it"]
        text_lower = turn_text.lower()
        ratified = []
        if any(a in text_lower for a in agreements):
            for pid, prop in self.mutual_knowledge.items():
                if prop.status in (GroundingStatus.PROPOSED, GroundingStatus.ACKNOWLEDGED):
                    prop.status = GroundingStatus.MUTUAL_COMMON_GROUND
                    ratified.append(pid)
        return ratified

    def challenge_proposition(self, subject: str, correction_text: str) -> None:
        """Mark proposition as challenged and record repair state."""
        for prop in self.mutual_knowledge.values():
            if prop.subject.lower() == subject.lower():
                prop.status = GroundingStatus.CHALLENGED
        self.active_repair = {
            "subject": subject,
            "correction": correction_text,
            "initiated_at": time.time(),
        }

    def push_obligation(self, ob_type: str, topic: str, turn_num: int) -> ConversationalObligation:
        """Add an open conversational commitment."""
        ob = ConversationalObligation(
            obligation_id=f"ob_{turn_num}_{len(self.open_obligations)}",
            source_turn=turn_num,
            obligation_type=ob_type,
            topic=topic,
            status="open",
        )
        self.open_obligations.append(ob)
        return ob

    def fulfill_obligation(self, topic: str) -> None:
        """Mark obligations for topic as fulfilled."""
        for ob in self.open_obligations:
            if ob.topic.lower() == topic.lower() and ob.status == "open":
                ob.status = "fulfilled"

    def get_unfulfilled_obligations(self) -> list[ConversationalObligation]:
        """Return remaining open conversational commitments."""
        return [ob for ob in self.open_obligations if ob.status == "open"]

    def reset(self) -> None:
        """Clear common ground for fresh session."""
        self.mutual_knowledge.clear()
        self.open_obligations.clear()
        self.active_repair = None
        self.discourse_agenda.clear()


global_common_ground = CommonGroundTracker()
