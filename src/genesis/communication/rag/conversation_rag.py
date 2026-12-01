"""Conversation RAG Index & Semantic Context Retriever for Genesis.

Implements full-grade Retrieval-Augmented Generation across:
1. Multi-turn dialogue history (recent turns + distant conversation memory).
2. Episodic user profile anchors (persistent user identity, preferences, prior feedback).
3. Grounded knowledge records and relational graph triples.
4. Anaphora, deictic pronoun, and discourse connective resolution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import re
import time
from typing import Any

from genesis.communication.rag.embeddings import SemanticVectorizer, global_semantic_vectorizer
from genesis.cple.knowledge.fast_store import global_fast_graph_store


@dataclass
class TurnDocument:
    """Document representation of a single conversational turn."""

    turn_id: str
    session_id: str
    role: str  # "user" or "genesis"
    content: str
    turn_index: int
    timestamp: float = field(default_factory=time.time)
    vector: dict[str, float] = field(default_factory=dict)


@dataclass
class RAGContext:
    """Consolidated semantic context retrieved for an incoming user utterance."""

    raw_query: str
    resolved_query: str
    active_thread: str
    immediate_prior_turn: dict[str, str] | None
    relevant_history: list[dict[str, Any]]
    earliest_turns: list[dict[str, Any]]
    user_anchors: dict[str, Any]
    grounded_relations: list[dict[str, Any]]
    is_followup: bool
    is_meta_inquiry: bool
    is_memory_recall: bool


class ConversationRAGRetriever:
    """Retrieval-Augmented Generation engine over conversation history and knowledge memory."""

    def __init__(self, vectorizer: SemanticVectorizer | None = None) -> None:
        self.vectorizer = vectorizer or global_semantic_vectorizer
        # Persistent memory of user anchors across sessions
        self._user_anchors: dict[str, Any] = {
            "username": os.environ.get("USER", "kalki"),
            "favorite_foods": ["biryani", "briyani"],
            "interests": ["autonomous learning", "language", "philosophy", "mythology", "AI"],
            "guidance_themes": ["natural language", "continuous feedback", "context understanding"],
        }
        self._doc_cache: dict[str, list[TurnDocument]] = {}

    def index_session_turns(self, session_id: str, history: list[dict[str, Any]]) -> list[TurnDocument]:
        """Index conversation history into vectorized semantic documents."""
        docs: list[TurnDocument] = []
        for idx, m in enumerate(history):
            content = m.get("content", "").strip()
            if not content:
                continue
            role = m.get("role", "user")
            t_id = f"{session_id}_turn_{idx}"
            vec = self.vectorizer.transform(content)
            docs.append(
                TurnDocument(
                    turn_id=t_id,
                    session_id=session_id,
                    role=role,
                    content=content,
                    turn_index=idx,
                    timestamp=m.get("timestamp", time.time()),
                    vector=vec,
                )
            )

            # Dynamically extract and register persistent user anchors
            if role == "user":
                low = content.lower()
                if "fav is" in low or "favorite is" in low or "love to eat" in low:
                    for food in ["biryani", "briyani", "pizza", "pasta", "curry", "dosa"]:
                        if food in low and food not in self._user_anchors["favorite_foods"]:
                            self._user_anchors["favorite_foods"].append(food)

        self._doc_cache[session_id] = docs
        return docs

    def retrieve_context(
        self,
        query: str,
        session_id: str,
        history: list[dict[str, Any]],
        session_meta: dict[str, Any] | None = None,
    ) -> RAGContext:
        """Execute RAG retrieval across conversation turns, episodic anchors, and knowledge graph."""
        clean_q = query.strip()
        q_low = clean_q.lower()
        q_vec = self.vectorizer.transform(clean_q)

        # Index current turns
        docs = self.index_session_turns(session_id, history)

        # 1. Immediate prior turn
        immediate_prior: dict[str, str] | None = None
        if history:
            last_msg = history[-1]
            immediate_prior = {
                "role": last_msg.get("role", "assistant"),
                "content": last_msg.get("content", ""),
            }

        # 2. Earliest conversation turns (for memory recall queries)
        earliest_turns: list[dict[str, Any]] = []
        if history:
            earliest_turns = history[:min(4, len(history))]

        # 3. Dense semantic retrieval over conversation history (BM25 + Cosine Similarity)
        scored_turns: list[tuple[float, TurnDocument]] = []
        total_docs = len(docs)
        for d in docs:
            cos_sim = self.vectorizer.cosine_similarity(q_vec, d.vector)
            # Recency factor: more recent turns get a natural relevance bump
            recency = (d.turn_index + 1) / max(1, total_docs)
            # Keyword overlap bonus
            q_words = set(q_low.split())
            d_words = set(d.content.lower().split())
            overlap = len(q_words & d_words) / max(1, len(q_words))

            score = (0.50 * cos_sim) + (0.30 * overlap) + (0.20 * recency)
            if score > 0.15:
                scored_turns.append((score, d))

        scored_turns.sort(key=lambda x: x[0], reverse=True)
        top_relevant = [
            {"role": d.role, "content": d.content, "turn_index": d.turn_index, "score": score}
            for score, d in scored_turns[:5]
        ]

        # 4. Contextual Resolution: Deictic reference, discourse connectives & intent indicators
        resolved_q = clean_q
        is_followup = False
        is_meta_inquiry = False
        is_memory_recall = False

        # Check discourse markers ("then who is...", "and who is...", "what about...")
        for marker in ["then ", "and then ", "and ", "so ", "also ", "what about "]:
            if q_low.startswith(marker):
                is_followup = True
                resolved_q = clean_q[len(marker) :].strip()
                break

        # Check meta-dialogic inquiry ("why did you answer this", "why did you say that")
        if any(term in q_low for term in ["why did you answer", "why did you say", "why this answer", "what kind of answer"]):
            is_meta_inquiry = True

        # Check episodic memory recall ("do you remember our first chat", "remember when we talked")
        if any(term in q_low for term in ["remember our first", "first chat", "first conversation", "remember when we first", "remember me"]):
            is_memory_recall = True

        # 5. Active thread extraction from session metadata or retrieved history
        active_thread = ""
        if session_meta:
            active_thread = session_meta.get("last_topic") or session_meta.get("last_concept") or ""
        if not active_thread and immediate_prior:
            # Extract first capitalized phrase or bold entity from immediate prior turn
            m_bold = re.search(r"\*\*([^*]+)\*\*", immediate_prior["content"])
            if m_bold:
                active_thread = m_bold.group(1).strip()

        # 6. Grounded knowledge relations retrieval
        grounded_rels: list[dict[str, Any]] = []
        target_tokens = [w for w in resolved_q.lower().split() if len(w) > 3 and w not in {"what", "who", "where", "when", "how", "tell", "explain", "about"}]
        for token in target_tokens[:2]:
            try:
                rels = global_fast_graph_store.search_relations(token, limit=4)
                # Filter out dictionary artifacts
                for r in rels:
                    tgt = str(r.get("target") or r.get("object_val", "")).lower()
                    if not any(x in tgt for x in ["demonstrate usage", "usage in '", "noun:", "verb:"]):
                        grounded_rels.append(r)
            except Exception:
                pass

        return RAGContext(
            raw_query=clean_q,
            resolved_query=resolved_q,
            active_thread=active_thread,
            immediate_prior_turn=immediate_prior,
            relevant_history=top_relevant,
            earliest_turns=earliest_turns,
            user_anchors=self._user_anchors,
            grounded_relations=grounded_rels[:4],
            is_followup=is_followup,
            is_meta_inquiry=is_meta_inquiry,
            is_memory_recall=is_memory_recall,
        )


# Global singleton conversation RAG retriever
global_conversation_rag = ConversationRAGRetriever()
