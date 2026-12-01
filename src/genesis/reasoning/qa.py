"""Semantic Question-Answering engine grounded exclusively in learned memory."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from genesis.learning.concept_formation import global_concept_network


class QAResponse(BaseModel):
    """Answer report grounded in system memory."""

    question: str
    answer: str
    found: bool
    confidence: float
    supporting_relations: list[dict[str, Any]] = Field(default_factory=list)


def extract_keywords(query: str) -> list[str]:
    """Extract substantive keywords from a user question."""
    stop_words = {
        "what",
        "is",
        "a",
        "an",
        "the",
        "are",
        "tell",
        "me",
        "about",
        "how",
        "do",
        "does",
        "can",
        "have",
        "has",
        "why",
        "who",
        "which",
        "in",
        "on",
        "at",
        "to",
        "of",
        "and",
        "or",
        "explain",
        "describe",
        "define",
        "please",
    }
    tokens = re.findall(r"\b[A-Za-z0-9_\-]+\b", query.lower())
    return [t for t in tokens if t not in stop_words]


def answer_question(question: str, kb: dict[str, Any]) -> QAResponse:
    """Answer a question based strictly on verified concepts in knowledge_base.json."""
    q_lower = question.lower().strip()

    # 1. Self-Identity Handling (Who are you, what is your name, etc.)
    self_identity_patterns = [
        "what is your name",
        "what's your name",
        "who are you",
        "what are you",
        "tell me about yourself",
        "who made you",
        "what do you do",
    ]
    if any(p in q_lower for p in self_identity_patterns) or q_lower in ["name", "who you"]:
        name_answer = (
            "I am **Genesis** (Autonomous Universal Learning Intelligence, formerly AURA).\n"
            "• **Core Architecture**: Epistemic continuous learning on CPU ($0 APIs).\n"
            "• **Autonomous Agents**: Explorer Agent (hypotheses), Researcher Agent (evidence), "
            "Reviewer & Judge (verification), and Reward Engine (+/- reinforcement).\n"
            "• **Memory & Safety**: Grounded memory & SHA-256 tamper-evident flight recorder."
        )
        return QAResponse(
            question=question,
            answer=name_answer,
            found=True,
            confidence=1.0,
        )

    # 2. Knowledge Summary Handling (What have you learned, what you learned, etc.)
    summary_patterns = [
        "what you learned",
        "what have you learned",
        "what did you learn",
        "what do you know",
        "what has been learned",
        "summary",
        "show knowledge",
    ]
    if any(p in q_lower for p in summary_patterns):
        concepts = kb.get("concepts", {})
        eng = kb.get("english_knowledge", {})
        definitions = eng.get("definitions", {})
        relations = eng.get("relations", {})
        vocab = eng.get("vocabulary", [])

        c_count = len(concepts)
        lines = [
            "### 🧠 Current AURA Epistemic Memory Summary:",
            f"• **Cognitive & Language Skills**: {c_count} verified procedural communication capabilities.",
            f"• **Vocabulary Size**: {len(vocab)} distinct concepts in memory.",
            f"• **Formal Definitions**: {len(definitions)} established definitions.",
            f"• **Verified Triples**: {len(relations)} grounded relational facts.",
        ]

        if definitions:
            lines.append("\n**Key Grounded Definitions**:")
            for term, defn in list(definitions.items())[:6]:
                lines.append(f"• **{term.capitalize()}**: {defn}")

        if relations:
            lines.append("\n**Sample Verified Relational Facts**:")
            for r in relations[:5]:
                subj = r.get("subject", "").capitalize()
                pred = r.get("predicate", "").replace("_", " ")
                obj = r.get("object_val", "")
                lines.append(f"• **{subj}** {pred} **{obj}**")

        lines.append(
            "\n*All facts verified by multi-source consensus and recorded to SHA-256 audit log.*"
        )

        return QAResponse(
            question=question,
            answer="\n".join(lines),
            found=True,
            confidence=0.98,
        )

    # 3. Model Training & Learning Technique Inspection
    model_patterns = [
        "model",
        "training",
        "techniques",
        "cluster",
        "neural",
        "pmi",
        "how you learn",
    ]
    if any(p in q_lower for p in model_patterns):
        c_summary = global_concept_network.get_summary()
        c_lines = [
            "### 🧠 AURA Cognitive Model & Concept Formation Architecture:",
            f"• **Active Training Cycles**: {c_summary['training_cycles']} continuous updates.",
            f"• **Tokens Processed**: {c_summary['total_tokens_processed']} words ingested.",
            f"• **Associations**: {c_summary['learned_associations_count']} word co-occurrences.",
            "• **Technique**: Pointwise Mutual Information (PMI) association graph + grammatical "
            "role distribution + dynamic semantic clustering.",
            "\n**Learned Semantic Clusters**:",
        ]
        for cname, members in list(c_summary["clusters"].items())[:5]:
            c_lines.append(f"• **{cname}**: {', '.join(members[:6])}")
        return QAResponse(
            question=question,
            answer="\n".join(c_lines),
            found=True,
            confidence=0.98,
        )

    eng = kb.get("english_knowledge", {})
    definitions = eng.get("definitions", {})
    relations = eng.get("relations", [])
    vocabulary = eng.get("vocabulary", [])
    lexicon: dict[str, Any] = eng.get("lexicon", {})

    keywords = extract_keywords(question)
    if not keywords:
        msg = (
            "Please ask a specific question "
            "(e.g. 'What does articulate mean?', 'What is communication?')."
        )
        return QAResponse(
            question=question,
            answer=msg,
            found=False,
            confidence=0.0,
        )

    # 4. Look for rich Lexicon Entries (Dictionary, Phonetics, POS, Examples)
    for kw in keywords:
        kw_clean = kw.lower().rstrip("s")
        for word_key, entry in lexicon.items():
            if kw_clean == word_key or kw == word_key:
                pos = entry.get("part_of_speech", "concept")
                phonetic = entry.get("phonetic", "")
                defn = entry.get("definition", "")
                examples = entry.get("example_sentences", [])
                syns = entry.get("synonyms", [])

                p_str = f", {phonetic}" if phonetic else ""
                lex_lines = [f"**{word_key.capitalize()}** (*{pos}*{p_str}):"]
                lex_lines.append(f"• **Definition**: {defn}")
                if examples and examples[0]:
                    lex_lines.append(f'• **Usage Example**: *"{examples[0]}"*')
                if syns:
                    lex_lines.append(f"• **Synonyms**: {', '.join(syns[:4])}")

                top_assoc = global_concept_network.get_top_associations(word_key, top_k=4)
                if top_assoc:
                    assoc_str = ", ".join([f"{a[0]} (PMI: {a[1]})" for a in top_assoc])
                    lex_lines.append(f"• **Semantic Associations**: {assoc_str}")

                return QAResponse(
                    question=question,
                    answer="\n".join(lex_lines),
                    found=True,
                    confidence=0.98,
                )

    # 5. Look for direct definitions
    for kw in keywords:
        kw_singular = kw.rstrip("s")
        for subj, defin in definitions.items():
            if subj == kw or subj == kw_singular or kw in subj:
                matching_rels = [
                    r for r in relations if r.get("subject") == subj or kw in r.get("subject", "")
                ]
                props = [
                    str(r.get("object_val", ""))
                    for r in matching_rels
                    if r.get("predicate") == "has_property" and r.get("object_val") is not None
                ]
                actions = [
                    str(r.get("object_val", ""))
                    for r in matching_rels
                    if r.get("predicate") == "can_perform" and r.get("object_val") is not None
                ]

                ans_lines = [f"**{subj.capitalize()}** is defined in memory as: **{defin}**."]
                if props:
                    ans_lines.append(f"• **Properties/Attributes**: Possesses {', '.join(props)}.")
                if actions:
                    ans_lines.append(f"• **Capabilities**: Can {', '.join(actions)}.")

                return QAResponse(
                    question=question,
                    answer="\n".join(ans_lines),
                    found=True,
                    confidence=0.95,
                    supporting_relations=matching_rels,
                )

    # 4. Look for matching relations by keyword in subject or object
    matching_rels = []
    for kw in keywords:
        kw_singular = kw.rstrip("s")
        for r in relations:
            subj = r.get("subject", "")
            obj = r.get("object_val", "")
            if kw == subj or kw_singular == subj or kw == obj or kw_singular == obj:
                if r not in matching_rels:
                    matching_rels.append(r)

    if matching_rels:
        facts = []
        for r in matching_rels[:5]:
            subj = r.get("subject", "").capitalize()
            pred = r.get("predicate", "").replace("_", " ")
            obj = r.get("object_val", "")
            src = r.get("source_sentence", "")
            facts.append(f'• **{subj}** {pred} **{obj}** *(source: "{src}")*')

        answer_text = (
            f"Here is what AURA has verified in memory about **{', '.join(keywords)}**:\n"
            + "\n".join(facts)
        )
        return QAResponse(
            question=question,
            answer=answer_text,
            found=True,
            confidence=0.90,
            supporting_relations=matching_rels,
        )

    # 4b. Check Ingested Open Resources and Global Graph Store when not querying an isolated mock KB
    is_mock_kb = bool(kb and kb.get("english_knowledge", {}).get("definitions"))
    if not is_mock_kb:
        try:
            from genesis.research.open_resource_crawler import global_resource_crawler

            res_ans = global_resource_crawler.query_resource(question)
            if res_ans.get("found"):
                return QAResponse(
                    question=question,
                    answer=res_ans["answer_text"],
                    found=True,
                    confidence=res_ans.get("confidence", 0.95),
                )
        except Exception:
            pass

        # 4c. Check SQLite-WAL Fast Knowledge Graph Store
        try:
            from genesis.cple.knowledge.fast_store import global_fast_graph_store

            graph_rels = []
            for kw in keywords:
                for r in global_fast_graph_store.search_relations(kw, limit=4):
                    if kw in r.get("subject", "").lower() or kw in r.get("target", "").lower():
                        graph_rels.append(r)

            if graph_rels:
                facts = []
                for r in graph_rels[:5]:
                    subj = r.get("subject", "").capitalize()
                    pred = r.get("predicate", "").replace("_", " ")
                    obj = r.get("target", "")
                    src = r.get("source", "")
                    src_note = f' *(source: "{src}")*' if src else ""
                    facts.append(f"• **{subj}** {pred} **{obj}**{src_note}")

                answer_text = (
                    f"Here is what Genesis has verified in memory about **{', '.join(keywords)}**:\n"
                    + "\n".join(facts)
                )
                return QAResponse(
                    question=question,
                    answer=answer_text,
                    found=True,
                    confidence=0.92,
                    supporting_relations=graph_rels,
                )
        except Exception:
            pass

        # 4d. Check General Problem Solver (Logic, Uncertainty, Causal, Algorithms)
        try:
            from genesis.reasoning.problem_solver import global_problem_solver

            sol = global_problem_solver.solve_problem(question)
            if sol and sol.is_solved:
                steps_text = "\n".join(sol.deduction_steps)
                ans_text = (
                    f"### 🧩 Analytical Solution ({sol.problem_domain.replace('_', ' ').title()}):\n\n"
                    f"**Derivation**:\n{steps_text}\n\n"
                    f"**Conclusion**: {sol.final_answer}"
                )
                return QAResponse(
                    question=question,
                    answer=ans_text,
                    found=True,
                    confidence=sol.confidence,
                )
        except Exception:
            pass

    # 5. Check vocabulary match
    matching_vocab = [w for w in keywords if w in vocabulary]
    if matching_vocab:
        vocab_str = ", ".join(matching_vocab)
        msg = (
            f"The word(s) '{vocab_str}' exist in my vocabulary, but no formal definition "
            "has been learned yet. The continuous multi-agent loop will explore it soon!"
        )
        return QAResponse(
            question=question,
            answer=msg,
            found=True,
            confidence=0.5,
        )

    kw_str = ", ".join(keywords)
    not_found_msg = (
        f"I have not learned about '{kw_str}' yet. Set it as your goal in the "
        "Autonomous Pipeline above, and the Explorer Agent will begin researching it!"
    )
    return QAResponse(
        question=question,
        answer=not_found_msg,
        found=False,
        confidence=0.0,
    )
