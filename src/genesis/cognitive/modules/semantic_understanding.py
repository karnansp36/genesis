"""Project Genesis // Cognitive AI
Module 2: Semantic Understanding

Responsibility:
Ingests NormalizedInput, extracts named entities, relational triples,
lexical sense lookups, and clause structure. Produces SemanticRepresentation.
"""

import re
from typing import List, Set
from ..contracts.models import (
    EntityItem,
    LexicalSenseItem,
    NormalizedInput,
    SemanticRepresentation,
    TripleItem,
)

ENTITY_PATTERNS = [
    ("date_time", re.compile(r"\b(yesterday|today|tomorrow|now|tonight|next\s+week|last\s+night)\b", re.IGNORECASE)),
    ("pronoun", re.compile(r"\b(i|you|he|she|they|we|it|this|that)\b", re.IGNORECASE)),
    ("system_component", re.compile(r"\b(database|api|server|docker|nginx|traefik|pipeline|cache|postgres)\b", re.IGNORECASE)),
    ("concept", re.compile(r"\b(architecture|intent|reasoning|memory|contract|state|goal|safety|eval)\b", re.IGNORECASE)),
]

LEXICAL_DEFINITIONS = {
    "nginx": "High-performance HTTP server and reverse proxy",
    "traefik": "Cloud-native modern HTTP reverse proxy and load balancer",
    "docker": "Platform for developing, shipping, and running applications in containers",
    "database": "Organized collection of structured information or data",
    "postgres": "Powerful open-source object-relational database system",
    "server": "Computer program or device providing service to other programs",
}


class SemanticUnderstanding:
    def process(self, normalized_input: NormalizedInput) -> SemanticRepresentation:
        if not normalized_input or not isinstance(normalized_input.normalized_text, str):
            raise ValueError("SemanticUnderstanding requires a valid NormalizedInput.")

        text = normalized_input.normalized_text
        tokens = normalized_input.tokens

        # 1. Entity Extraction
        entities: List[EntityItem] = []
        seen_entities: Set[str] = set()

        for category, pattern in ENTITY_PATTERNS:
            for match in pattern.finditer(text):
                val = match.group(0)
                key = f"{category}:{val.lower()}"
                if key not in seen_entities:
                    seen_entities.add(key)
                    entities.append(EntityItem(
                        name=val,
                        category=category,
                        confidence=0.90,
                    ))

        # 2. Triples Extraction
        triples = self._extract_triples(text)

        # 3. Lexical senses
        lexical_senses: List[LexicalSenseItem] = []
        for token in tokens:
            if token in LEXICAL_DEFINITIONS:
                lexical_senses.append(LexicalSenseItem(
                    word=token,
                    sense_id=f"sense_{token}_default",
                    definition=LEXICAL_DEFINITIONS[token],
                ))

        # 4. Clauses
        raw_clauses = re.split(r"[,;]|\band\b|\bbut\b", text, flags=re.IGNORECASE)
        clauses = [c.strip() for c in raw_clauses if c.strip()]
        if not clauses:
            clauses = [text]

        return SemanticRepresentation(
            message_id=normalized_input.message_id,
            entities=entities,
            triples=triples,
            lexical_senses=lexical_senses,
            clauses=clauses,
        )

    def _extract_triples(self, text: str) -> List[TripleItem]:
        triples: List[TripleItem] = []
        lower = text.lower()

        # Pattern: "<subject> is/are <predicate/target>"
        is_match = re.search(r"(\b[\w\s]{2,15})\s+(is|are|was|were)\s+(\b[\w\s]{2,20})", lower)
        if is_match:
            triples.append(TripleItem(
                subject=is_match.group(1).strip(),
                predicate=is_match.group(2).strip(),
                target=is_match.group(3).strip(),
                confidence=0.85,
            ))

        # Pattern: "<subject> <verb> <target>"
        action_match = re.search(
            r"\b(i|we|you|system)\s+(want|need|have|see|run|build|create|restart)\s+([\w\s]{2,20})",
            lower,
        )
        if action_match:
            triples.append(TripleItem(
                subject=action_match.group(1).strip(),
                predicate=action_match.group(2).strip(),
                target=action_match.group(3).strip(),
                confidence=0.80,
            ))

        if not triples:
            triples.append(TripleItem(
                subject="user_utterance",
                predicate="expresses",
                target="dialogue_act",
                confidence=0.70,
            ))

        return triples
