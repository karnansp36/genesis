"""Compositional Sentence Realizer for Genesis Natural Language Generation.

Dynamically constructs grammatically validated English sentences from semantic
event frames, discourse intentions, and lexical knowledge without canned string templates.
"""

from __future__ import annotations

from typing import Any

from genesis.communication.generation.grammar import GrammarEngine, IRREGULAR_VERBS
from genesis.communication.representation.event_frame import EventFrame, GrammaticalTense, SemanticPolarity


class SentenceRealizer:
    """Realizes semantic event frames into grammatical natural language sentences."""

    def __init__(self) -> None:
        self.grammar = GrammarEngine()

    def conjugate_action(
        self,
        verb: str,
        subject: str,
        tense: GrammaticalTense = GrammaticalTense.PRESENT,
        negated: bool = False,
    ) -> str:
        """Conjugate a verb based on subject, tense, and polarity."""
        v = verb.lower().strip()
        s = subject.lower().strip()

        # Handle 'be' verb
        if v in {"be", "is", "are", "am", "was", "were"}:
            t_str = "past" if tense == GrammaticalTense.PAST else "present"
            be_form = self.grammar.conjugate_be(s, t_str)
            if negated:
                return f"{be_form} not"
            return be_form

        # Negative constructions
        if negated:
            if tense == GrammaticalTense.PAST:
                return f"did not {v}"
            if s in {"he", "she", "it"} or (s not in {"i", "you", "we", "they"} and not s.endswith("s")):
                return f"does not {v}"
            return f"do not {v}"

        # Affirmative past tense
        if tense == GrammaticalTense.PAST:
            if v in IRREGULAR_VERBS and "past" in IRREGULAR_VERBS[v]:
                return IRREGULAR_VERBS[v]["past"]
            if v.endswith("e"):
                return f"{v}d"
            if v.endswith("y") and len(v) > 2 and v[-2] not in "aeiou":
                return f"{v[:-1]}ied"
            return f"{v}ed"

        # Affirmative present tense (third person singular agreement)
        if s in {"he", "she", "it"} or (s not in {"i", "you", "we", "they"} and not s.endswith("s")):
            if v in IRREGULAR_VERBS and "third_person" in IRREGULAR_VERBS[v]:
                return IRREGULAR_VERBS[v]["third_person"]
            if v.endswith(("s", "sh", "ch", "x", "z", "o")):
                return f"{v}es"
            if v.endswith("y") and len(v) > 2 and v[-2] not in "aeiou":
                return f"{v[:-1]}ies"
            return f"{v}s"

        return v

    def realize_event(self, event: EventFrame) -> str:
        """Convert an EventFrame into a fluent, grammatical English sentence."""
        subj = "I" if event.agent in {"speaker", "genesis"} else ("you" if event.agent in {"user", "addressee"} else event.agent)
        is_negated = event.polarity == SemanticPolarity.NEGATIVE

        # Conjugate verb
        verb_phrase = self.conjugate_action(
            verb=event.action,
            subject=subj,
            tense=event.temporal.tense,
            negated=is_negated,
        )

        # Format object / target
        obj = event.object_target.strip()
        if obj and not any(obj.lower().startswith(art) for art in ["a ", "an ", "the ", "my ", "your ", "this "]):
            # Apply article if singular countable noun
            if not obj.endswith("s") and obj.lower() not in {"rice", "food", "water", "information", "ai", "software"}:
                obj = f"{self.grammar.choose_article(obj)} {obj}"

        parts = [subj, verb_phrase]
        if obj:
            parts.append(obj)
        if event.temporal.expression:
            parts.append(event.temporal.expression)

        raw_sentence = " ".join(parts).strip() + "."
        # Capitalize and apply surface grammar fixes
        sentence = raw_sentence[0].upper() + raw_sentence[1:]
        return self.grammar.correct_grammar(sentence)

    def realize(self, plan: dict[str, Any] | EventFrame) -> str:
        """Universal entrypoint accepting either an EventFrame or a dictionary plan."""
        if isinstance(plan, EventFrame):
            return self.realize_event(plan)

        if "event_frame" in plan and isinstance(plan["event_frame"], EventFrame):
            return self.realize_event(plan["event_frame"])

        # Fallback to direct plan content if already pre-structured
        content = plan.get("content", "")
        if content:
            return content

        return "I understand."
