"""CCS Syntax Analyzer — detects sentence structure from token sequences.

Full rule-based implementation.
"""
from __future__ import annotations
from ..models import Token

QUESTION_WORDS = frozenset({"what", "who", "where", "when", "why", "how", "which", "whom"})

AUX_QUESTION_STARTERS = frozenset({
    "is", "are", "was", "were", "do", "does", "did",
    "can", "could", "will", "would", "should", "may", "might", "shall", "must", "have", "has", "had",
})


class SyntaxAnalyzer:
    """Analyze token sequences for sentence structure and syntactic roles.

    Detects: sentence type, question words, subjects, predicates, and objects.
    """

    def analyze(self, tokens: list[Token]) -> dict:
        """Analyze a token sequence and return syntactic information.

        Args:
            tokens: List of Token objects from the Tokenizer.

        Returns:
            Dictionary with syntactic analysis results:
                - sentence_type: "declarative" | "interrogative" | "imperative" | "exclamatory"
                - is_question: bool
                - question_word: str | None
                - subject: str | None
                - predicate: str | None
                - objects: list[str]
                - aux_verb: str | None
        """
        if not tokens:
            return self._empty_analysis()

        # Filter out punctuation for analysis
        content_tokens = [t for t in tokens if t.pos != "PUNCT"]
        if not content_tokens:
            return self._empty_analysis()

        first_token = content_tokens[0]
        surface_lower = first_token.surface.lower().rstrip("?!.,;:")

        # --- Determine sentence type ---
        is_question = False
        question_word = None
        sentence_type = "declarative"
        aux_verb = None

        # Exclamatory check (ends with !)
        raw_text = " ".join(t.surface for t in tokens)
        if raw_text.rstrip().endswith("!"):
            sentence_type = "exclamatory"

        # Interrogative: starts with WH-word
        if surface_lower in QUESTION_WORDS or first_token.pos == "WH":
            sentence_type = "interrogative"
            is_question = True
            question_word = surface_lower

        # Interrogative: starts with auxiliary (yes/no question)
        elif surface_lower in AUX_QUESTION_STARTERS or first_token.pos == "AUX":
            sentence_type = "interrogative"
            is_question = True
            aux_verb = surface_lower

        # Also check for '?' at end
        elif any(t.surface.strip() == "?" for t in tokens):
            is_question = True
            if sentence_type == "declarative":
                sentence_type = "interrogative"

        # Imperative: starts with VERB and no preceding subject
        elif first_token.pos == "VERB":
            sentence_type = "imperative"

        # --- Extract syntactic roles ---
        subject = None
        predicate = None
        objects: list[str] = []

        # Find main verb (predicate)
        # Search for lexical VERB first
        verb_idx = None
        for i, tok in enumerate(content_tokens):
            if tok.pos == "VERB":
                predicate = tok.lemma
                verb_idx = i
                break

        # If no lexical VERB found, search for AUX as main predicate (e.g. "He is happy")
        if verb_idx is None:
            for i, tok in enumerate(content_tokens):
                if tok.pos == "AUX":
                    predicate = tok.lemma
                    verb_idx = i
                    aux_verb = aux_verb or tok.lemma
                    break
        else:
            # Check if there is an AUX in addition to lexical verb (e.g. "did not eat")
            for tok in content_tokens:
                if tok.pos == "AUX" and tok.position != content_tokens[verb_idx].position:
                    aux_verb = aux_verb or tok.lemma

        # Find subject: first NOUN/PRON before the verb
        if verb_idx is not None and verb_idx > 0:
            for tok in content_tokens[:verb_idx]:
                if tok.pos in ("NOUN", "PRON"):
                    subject = tok.lemma
                    break

        # If subject not found (e.g. inverted word order in questions: "Did the boy eat rice?" or "Is he here?")
        if subject is None:
            start_j = 1 if (is_question and len(content_tokens) > 1) else 0
            for j in range(start_j, len(content_tokens)):
                if content_tokens[j].pos in ("NOUN", "PRON"):
                    if verb_idx is not None and j > verb_idx and not is_question:
                        continue
                    subject = content_tokens[j].lemma
                    break

        # Find objects: NOUNs/PRONs after the main verb (excluding subject)
        if verb_idx is not None:
            for tok in content_tokens[verb_idx + 1:]:
                if tok.pos in ("NOUN", "PRON") and tok.lemma != subject:
                    objects.append(tok.lemma)

        return {
            "sentence_type": sentence_type,
            "is_question": is_question,
            "question_word": question_word,
            "subject": subject,
            "predicate": predicate,
            "objects": objects,
            "aux_verb": aux_verb,
        }

    def _empty_analysis(self) -> dict:
        """Return a default empty analysis."""
        return {
            "sentence_type": "declarative",
            "is_question": False,
            "question_word": None,
            "subject": None,
            "predicate": None,
            "objects": [],
            "aux_verb": None,
        }
