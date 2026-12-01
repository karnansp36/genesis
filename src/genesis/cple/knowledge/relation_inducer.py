"""Dense Semantic Relation Inducer for Genesis / CPLE.

Automatically derives dense, multi-edge relational graphs for every learned concept:
- Taxonomic: is_a, subclass_of
- Compositional: part_of, contains, composed_of
- Functional: used_for, operates_on, solves
- Causal & Prerequisite: requires, causes, enables, produces
- Comparative: similar_to, opposite_of, contrasts_with
- Contextual: co_occurs_with, domain_context, governed_by

Ensures that every concept learned is woven into a rich web of relationships
rather than remaining an isolated island.
"""

from __future__ import annotations

import re
from typing import Any

from .fast_store import FastKnowledgeGraphStore, global_fast_graph_store


# Universal domain schemas for high-speed deterministic relational induction
DOMAIN_SEMANTIC_SCHEMAS: dict[str, dict[str, Any]] = {
    "english": {
        "common_hypernyms": {
            "verb": ["action", "process", "state"],
            "noun": ["entity", "object", "concept", "construct"],
            "adjective": ["property", "attribute", "characteristic", "descriptor"],
            "adverb": ["modifier", "manner", "degree"],
        },
        "functional_templates": [
            ("communication", "used_for", "expressing thought or information"),
            ("grammar", "governed_by", "syntactic rules of language"),
            ("vocabulary", "part_of", "lexicon"),
        ],
    },
    "programming": {
        "common_hypernyms": {
            "function": ["callable", "subroutine", "control unit"],
            "class": ["blueprint", "data structure", "type definition"],
            "variable": ["identifier", "memory storage", "symbolic reference"],
            "algorithm": ["procedure", "computational step sequence", "problem solution"],
            "protocol": ["specification", "communication standard", "interface contract"],
        },
        "functional_templates": [
            ("code", "used_for", "software execution and logic automation"),
            ("algorithm", "requires", "computational resources and input data"),
            ("debugging", "solves", "software errors and faults"),
        ],
    },
    "mathematics": {
        "common_hypernyms": {
            "theorem": ["mathematical proposition", "deductive truth", "formal assertion"],
            "axiom": ["foundational premise", "unproven assumption", "starting postulate"],
            "function": ["mapping", "relation", "transformation"],
            "matrix": ["linear algebraic construct", "array", "transformation operator"],
        },
        "functional_templates": [
            ("proof", "used_for", "rigorous deductive verification"),
            ("equation", "governed_by", "algebraic equivalence principles"),
        ],
    },
    "physics": {
        "common_hypernyms": {
            "force": ["interaction", "vector quantity", "physical agent"],
            "energy": ["conserved scalar quantity", "capacity to do work", "state variable"],
            "particle": ["matter constituent", "quantum entity", "subatomic unit"],
        },
        "functional_templates": [
            ("observation", "used_for", "empirical validation"),
            ("energy", "governed_by", "conservation of energy law"),
        ],
    },
}

# Relation inverse mapping for symmetric or bi-directional induction
RELATION_INVERSES: dict[str, str] = {
    "is_a": "subsumes",
    "part_of": "contains",
    "used_for": "achieved_by",
    "requires": "enables",
    "causes": "caused_by",
    "similar_to": "similar_to",
    "opposite_of": "opposite_of",
    "governed_by": "governs",
}


class DenseRelationInducer:
    """Induces dense semantic relations for arbitrary concepts and connects them in graph."""

    def __init__(self, store: FastKnowledgeGraphStore | None = None) -> None:
        self.store = store or global_fast_graph_store

    def induce_relations(
        self,
        concept: str,
        domain: str,
        concept_type: str = "concept",
        definition: str = "",
        prerequisites: list[str] | None = None,
        context_words: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Synthesize 4 to 8 rich, structured relational edges for a given concept."""
        concept_clean = concept.strip().lower()
        domain_clean = domain.strip().lower()
        relations: list[dict[str, Any]] = []

        if not concept_clean:
            return relations

        # 1. Primary Taxonomic Edge (is_a)
        hypernym = self._extract_hypernym(concept_clean, domain_clean, concept_type, definition)
        if hypernym and hypernym != concept_clean:
            relations.append({
                "subject": concept_clean,
                "predicate": "is_a",
                "target": hypernym,
                "confidence": 0.96,
                "source": "dense_relation_inducer",
                "domain": domain_clean,
            })

        # 2. Domain Membership Edge (part_of / category_of)
        relations.append({
            "subject": concept_clean,
            "predicate": "part_of",
            "target": domain_clean,
            "confidence": 0.98,
            "source": "dense_relation_inducer",
            "domain": domain_clean,
        })

        # 3. Prerequisites / Dependency Edges (requires)
        if prerequisites:
            for prereq in prerequisites:
                prereq_clean = prereq.strip().lower()
                if prereq_clean and prereq_clean != concept_clean:
                    relations.append({
                        "subject": concept_clean,
                        "predicate": "requires",
                        "target": prereq_clean,
                        "confidence": 0.92,
                        "source": "dense_relation_inducer",
                        "domain": domain_clean,
                    })

        # 4. Functional Edges (used_for / enables) extracted from definition
        functional_target = self._extract_purpose_or_function(definition, concept_clean)
        if functional_target:
            relations.append({
                "subject": concept_clean,
                "predicate": "used_for",
                "target": functional_target,
                "confidence": 0.88,
                "source": "dense_relation_inducer",
                "domain": domain_clean,
            })

        # 5. Domain Governance / Rules Edge (governed_by)
        governing_body = self._extract_governance(domain_clean, concept_clean)
        if governing_body:
            relations.append({
                "subject": concept_clean,
                "predicate": "governed_by",
                "target": governing_body,
                "confidence": 0.90,
                "source": "dense_relation_inducer",
                "domain": domain_clean,
            })

        # 6. Contextual & Associational Edges (co_occurs_with / similar_to)
        associations = self._extract_associations(concept_clean, domain_clean, definition, context_words)
        for rel_pred, rel_target in associations:
            if rel_target != concept_clean:
                relations.append({
                    "subject": concept_clean,
                    "predicate": rel_pred,
                    "target": rel_target,
                    "confidence": 0.85,
                    "source": "dense_relation_inducer",
                    "domain": domain_clean,
                })

        # 7. Cross-link against existing concepts in store
        cross_links = self._discover_cross_links(concept_clean, domain_clean)
        relations.extend(cross_links)

        return relations

    def induce_and_store(
        self,
        concept: str,
        domain: str,
        concept_type: str = "concept",
        definition: str = "",
        prerequisites: list[str] | None = None,
        context_words: list[str] | None = None,
    ) -> int:
        """Induce relations and immediately commit them to the FastKnowledgeGraphStore."""
        rels = self.induce_relations(
            concept=concept,
            domain=domain,
            concept_type=concept_type,
            definition=definition,
            prerequisites=prerequisites,
            context_words=context_words,
        )
        # Store concept record
        self.store.store_concept(
            name=concept,
            domain=domain,
            concept_type=concept_type,
            definition=definition,
        )
        # Store relations batch
        count = self.store.store_relations_batch(rels, domain=domain)
        return count

    def _extract_hypernym(
        self,
        concept: str,
        domain: str,
        concept_type: str,
        definition: str,
    ) -> str:
        """Extract or infer the hypernym category for a concept."""
        # 1. Check definition for 'is a', 'refers to', 'type of', 'kind of'
        patterns = [
            r"is\s+(?:an?|the)\s+([a-zA-Z\s\-]+?)(?:\s+that|\s+which|\s+used|\s+for|\.|\,)",
            r"type\s+of\s+([a-zA-Z\s\-]+?)(?:\s+that|\s+which|\.|\,)",
            r"form\s+of\s+([a-zA-Z\s\-]+?)(?:\s+that|\s+which|\.|\,)",
            r"refers\s+to\s+(?:an?|the)?\s*([a-zA-Z\s\-]+?)(?:\s+that|\s+which|\.|\,)",
        ]
        for p in patterns:
            m = re.search(p, definition, re.IGNORECASE)
            if m:
                cand = m.group(1).strip().lower()
                cand_words = cand.split()
                if 1 <= len(cand_words) <= 3 and cand != concept:
                    return cand

        # 2. Check domain schemas
        for d_key, schema in DOMAIN_SEMANTIC_SCHEMAS.items():
            if d_key in domain:
                hypernyms = schema.get("common_hypernyms", {})
                if concept_type in hypernyms:
                    return hypernyms[concept_type][0]

        # 3. Fallback based on concept_type
        if concept_type and concept_type != "concept":
            return concept_type.lower()
        return f"{domain} construct"

    def _extract_purpose_or_function(self, definition: str, concept: str) -> str | None:
        """Extract functional utility (used for X, allows X, provides X)."""
        patterns = [
            r"used\s+(?:to|for)\s+([a-zA-Z\s\-]+?)(?:\.|\,|\;|\band\b|\baccording\b|\bbased\b|\bwith\b|\bby\b)",
            r"designed\s+(?:to|for)\s+([a-zA-Z\s\-]+?)(?:\.|\,|\;|\band\b|\baccording\b|\bbased\b)",
            r"enables?\s+([a-zA-Z\s\-]+?)(?:\.|\,|\;|\band\b)",
            r"provides?\s+([a-zA-Z\s\-]+?)(?:\.|\,|\;|\band\b)",
            r"serves?\s+as\s+([a-zA-Z\s\-]+?)(?:\.|\,|\;|\band\b)",
        ]
        for p in patterns:
            m = re.search(p, definition, re.IGNORECASE)
            if m:
                target = m.group(1).strip().lower()
                words = target.split()
                if len(words) > 5:
                    target = " ".join(words[:5])
                    words = target.split()
                if 1 <= len(words) <= 5 and target != concept:
                    return target
        return None

    def _extract_governance(self, domain: str, concept: str) -> str | None:
        """Infer rules, specifications or laws governing the concept."""
        if "english" in domain or "language" in domain or "communication" in domain:
            return "syntactic and semantic rules of english"
        if "python" in domain or "programming" in domain:
            return "language specification and runtime semantics"
        if "math" in domain:
            return "formal mathematical logic and axioms"
        if "physics" in domain:
            return "laws of physical conservation and mechanics"
        return f"principles of {domain}"

    def _extract_associations(
        self,
        concept: str,
        domain: str,
        definition: str,
        context_words: list[str] | None,
    ) -> list[tuple[str, str]]:
        """Extract co-occurring context words and analogies."""
        results: list[tuple[str, str]] = []

        if context_words:
            for w in context_words[:3]:
                w_clean = w.strip().lower()
                if len(w_clean) > 2 and w_clean != concept:
                    results.append(("co_occurs_with", w_clean))

        # Check definition for antonyms or contrasting terms
        opp_pattern = r"(?:opposite|contrasting|antonym|unlike)\s+(?:of|to)?\s*([a-zA-Z\-]+)"
        m = re.search(opp_pattern, definition, re.IGNORECASE)
        if m:
            opp = m.group(1).strip().lower()
            if opp != concept:
                results.append(("opposite_of", opp))

        # Check definition for synonyms or similar terms
        sim_pattern = r"(?:similar|synonymous|akin|equivalent)\s+(?:to|with)?\s*([a-zA-Z\-]+)"
        m_sim = re.search(sim_pattern, definition, re.IGNORECASE)
        if m_sim:
            sim = m_sim.group(1).strip().lower()
            if sim != concept:
                results.append(("similar_to", sim))

        return results

    def _discover_cross_links(self, concept: str, domain: str) -> list[dict[str, Any]]:
        """Find existing nodes in the knowledge graph that share domain or lexical roots."""
        cross_links: list[dict[str, Any]] = []
        try:
            # Query graph for existing relations in domain
            existing = self.store.get_all_relations(limit=100)
            seen_targets = set()
            for r in existing:
                if r.get("domain") == domain and r.get("subject") != concept:
                    other_subj = r.get("subject")
                    # Check for partial stem or lexical match
                    if other_subj and (other_subj in concept or concept in other_subj):
                        if other_subj not in seen_targets:
                            seen_targets.add(other_subj)
                            cross_links.append({
                                "subject": concept,
                                "predicate": "related_to",
                                "target": other_subj,
                                "confidence": 0.80,
                                "source": "graph_cross_linker",
                                "domain": domain,
                            })
                            if len(cross_links) >= 2:
                                break
        except Exception:
            pass
        return cross_links


global_relation_inducer = DenseRelationInducer()
