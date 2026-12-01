"""General-Purpose Autonomous Multi-Agent Task Delegator for Genesis / Ziya.

Works for ANY oversized or multi-stage user request (stories, bios, project
details, technical reports, research briefs, documentation, etc.) without
hardcoding a single domain:
1. Analyzes the user's input to extract the task domain, deliverable type, and scale.
2. Searches the internet (`search_topic`) for domain-specific best practices & skills.
3. Synthesizes tailored skills via `DynamicSkillBuilder`.
4. Spawns dynamic, domain-appropriate ephemeral agents (Researcher/Analyst,
   Architect/Planner, Writer/Synthesizer, Reviewer/Editor) via `DynamicAgentFactory`.
5. Executes a human-like cognitive workflow (Analyze -> Plan -> Draft -> Review)
   and formats structured premises for `ResponsePlanner`.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from genesis.capability_factory.skill_builder import DynamicSkillBuilder
from genesis.cognitive.modules.document_synthesizer import (
    DEFAULT_CURRICULUM_STATE_PATH,
    load_curriculum_state,
    resolve_followup_chapter,
    save_curriculum_state,
    synthesize_interactive_chapter,
)
from genesis.cognitive.modules.multi_group_orchestrator import (
    MultiGroupOrchestrator,
    OrgChartExecutionResult,
)

logger = logging.getLogger("genesis.cognitive.task_delegator")

_OVERSIZED_COUNT_RE = re.compile(
    r"\b(\d{3,5})\s*(?:words?|lines?|pages?|chapters?|sections?)\b",
    re.IGNORECASE,
)
_LONGFORM_TRIGGER_RE = re.compile(
    r"\b(?:full\s+(?:report|story|bio|biography|documentation|analysis|guide|proposal|plan)|"
    r"comprehensive\s+(?:report|analysis|project\s+details|documentation|guide)|"
    r"detailed\s+(?:report|biography|project\s+details|technical\s+report)|"
    r"novel|whitepaper)\b",
    re.IGNORECASE,
)
_DEEP_EXPLORATION_RE = re.compile(
    r"\b(?:explain\s+(?:details?\s+(?:about|of|on)\s+)?.+?(?:\s+in\s+detail)?|"
    r".+?\s+in\s+detail|"
    r"in\s+detail\s+(?:about|on)\s+.+|"
    r"(?:teach|walk|guide)\s+me\s+(?:through\s+)?.+|"
    r"deep\s+dive\s+(?:into|on)\s+.+|"
    r"learn\s+.+?\s+(?:from\s+scratch|completely|in\s+detail|step\s+by\s+step)|"
    r"(?:complete|interactive|step[- ]by[- ]step)\s+(?:tutorial|guide|course)\s+(?:on|for|about)\s+.+)\b",
    re.IGNORECASE,
)
_STOPWORDS = frozenset({
    "a", "an", "the", "about", "for", "of", "on", "in", "to", "with", "and", "or",
    "generate", "write", "create", "make", "build", "draft", "produce", "give", "me",
    "please", "can", "you", "words", "word", "lines", "line", "pages", "page",
    "chapters", "chapter", "sections", "section", "long", "full", "detailed",
    "explain", "detail", "details", "teach", "learn", "deep", "dive", "into",
    "walk", "guide", "through", "from", "scratch", "completely", "step", "by",
})


@dataclass
class DelegationResult:
    """Structured outcome of autonomous multi-agent task delegation."""

    declined_single_turn: bool
    reason: str
    task_label: str
    domain_slug: str
    requested_scale: str
    researched_methods: list[str] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    created_skills: list[str] = field(default_factory=list)
    spawned_agents: list[str] = field(default_factory=list)
    spawned_groups: list[str] = field(default_factory=list)
    agent_outputs: dict[str, Any] = field(default_factory=dict)
    org_chart: OrgChartExecutionResult | None = None
    final_document: str = ""
    artifact_filename: str = ""
    artifact_url: str = ""

    def format_agent_response(self) -> str:
        """Render the synthesized content directly in the same chat (no separate monitor redirect)."""
        body = self.final_document.strip() if self.final_document else ""
        if self.requested_scale in ("interactive deep dive", "interactive chapter continuation") and body:
            return body

        director = self.org_chart.executive_director if self.org_chart else "ExecutiveDirector"
        groups_str = ", ".join(self.spawned_groups) if self.spawned_groups else "multi-group pipeline"
        header = (
            f"Prepared structured **{self.task_label}** ({self.requested_scale}) "
            f"via {groups_str} (directed by **{director}**)."
        )
        parts = [header]
        if body:
            parts.extend(["", body])
        if self.artifact_filename:
            parts.extend([
                "",
                f"📄 **Saved Document:** `data/artifacts/{self.artifact_filename}` "
                f"([Download / Preview]({self.artifact_url}))",
            ])
        return "\n".join(parts).strip()

    def to_premises(self) -> list[str]:
        """Format delegation findings as cognitive premises for ResponsePlanner."""
        premises = [
            f"POLICY DECISION: Politely decline generating {self.requested_scale} in a single chat response.",
            f"TASK ANALYSIS: Analyzed '{self.task_label}' ({self.domain_slug}) as a multi-group mission.",
        ]
        if self.org_chart is not None:
            premises.extend(self.org_chart.to_premises())
        else:
            premises.append(f"SPAWNED AGENTS: {', '.join(self.spawned_agents)}.")
            premises.append(f"SYNTHESIZED SKILLS: {', '.join(self.created_skills)}.")
            if self.researched_methods:
                premises.append(f"RESEARCHED BEST METHODS: {' | '.join(self.researched_methods[:2])}")
        return premises


class AutonomousTaskDelegator:
    """Detects oversized/complex requests of any kind and orchestrates dynamic agents."""

    def __init__(
        self,
        word_threshold: int = 500,
        line_threshold: int = 100,
        enable_web_research: bool = True,
        curriculum_state_path: Path = DEFAULT_CURRICULUM_STATE_PATH,
    ) -> None:
        self.word_threshold = word_threshold
        self.line_threshold = line_threshold
        self.enable_web_research = enable_web_research
        self.curriculum_state_path = curriculum_state_path
        self.skill_builder = DynamicSkillBuilder()
        self.multi_group_orchestrator = MultiGroupOrchestrator(
            enable_web_research=enable_web_research
        )

    def detect_oversized_request(self, text: str) -> tuple[bool, str]:
        """Return (should_delegate, scale_or_intent_description) for deep or follow-up requests."""
        t = (text or "").strip()
        if not t:
            return False, ""

        match = _OVERSIZED_COUNT_RE.search(t)
        if match:
            count = int(match.group(1))
            unit = match.group(0).split()[-1].lower()
            is_large_words = "word" in unit and count >= self.word_threshold
            is_large_lines = "line" in unit and count >= self.line_threshold
            is_large_pages = any(u in unit for u in ("page", "chapter", "section")) and count >= 3
            if is_large_words or is_large_lines or is_large_pages:
                return True, match.group(0)

        longform_match = _LONGFORM_TRIGGER_RE.search(t)
        if longform_match:
            return True, longform_match.group(0)

        deep_match = _DEEP_EXPLORATION_RE.search(t)
        if deep_match:
            return True, "interactive deep dive"

        existing_state = load_curriculum_state(self.curriculum_state_path)
        if existing_state is not None and resolve_followup_chapter(t, existing_state) is not None:
            return True, "interactive chapter continuation"

        return False, ""

    @staticmethod
    def _analyze_request(raw_query: str) -> tuple[str, str, str]:
        """Dynamically extract (domain_slug, task_label, role_prefix) from any user query."""
        tokens = re.findall(r"[a-zA-Z]+", (raw_query or "").lower())
        meaningful = [tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 2]
        key_terms = meaningful[:3] if meaningful else ["general", "content"]
        domain_slug = "_".join(key_terms)
        task_label = " ".join(key_terms)
        role_prefix = "".join(t.capitalize() for t in key_terms[:2]) or "Task"
        return domain_slug, task_label, role_prefix

    def _research_best_methods(self, task_label: str) -> tuple[list[str], list[dict[str, Any]]]:
        """Search the internet for best practices and skills tailored to the user's request."""
        fallback_methods = [
            f"Break '{task_label}' into a clear objective, structured outline, evidence-backed sections, and iterative refinement.",
            "Separate research/analysis from drafting and run an independent editorial review for grammar, clarity, and accuracy.",
        ]
        if not self.enable_web_research:
            return fallback_methods, []

        query = f"best practices structure methodology for writing {task_label}"
        try:
            from genesis.research.search import search_topic

            summary, sources = search_topic(query, max_results=2)
            if summary:
                snippets = [s.strip() for s in summary.split("\n") if s.strip()]
                if snippets:
                    return [s[:240] for s in snippets[:3]], sources
        except Exception as exc:
            logger.debug("Web research fallback triggered for '%s': %s", task_label, exc)

        return fallback_methods, []

    def delegate(self, raw_query: str) -> DelegationResult:
        """Orchestrate interactive, self-evolving chapter synthesis or follow-up navigation."""
        _, scale_desc = self.detect_oversized_request(raw_query)

        # Check if the user is continuing an active interactive curriculum
        existing_state = load_curriculum_state(self.curriculum_state_path)
        followup_idx = (
            resolve_followup_chapter(raw_query, existing_state)
            if existing_state is not None and scale_desc == "interactive chapter continuation"
            else None
        )
        if existing_state is not None and followup_idx is not None:
            methods, _ = self._research_best_methods(existing_state.task_label)
            chat_response, full_doc, updated_state = synthesize_interactive_chapter(
                raw_query=raw_query,
                task_label=existing_state.task_label,
                domain_slug=existing_state.domain_slug,
                requested_scale=existing_state.requested_scale,
                researched_methods=methods,
                sources=existing_state.sources,
                chapter_index=followup_idx,
                existing_state=existing_state,
                enable_web_research=self.enable_web_research,
                state_path=self.curriculum_state_path,
            )
            result = DelegationResult(
                declined_single_turn=True,
                reason=f"Continuing interactive exploration of '{updated_state.topic}' at chapter {followup_idx + 1}.",
                task_label=updated_state.task_label,
                domain_slug=updated_state.domain_slug,
                requested_scale=updated_state.requested_scale,
                researched_methods=methods,
                sources=updated_state.sources,
                spawned_groups=["Interactive Curriculum Engine"],
                final_document=chat_response,
            )
            artifact_filename, artifact_url = self._save_response_artifact(
                result,
                document_text=full_doc,
                existing_filename=updated_state.artifact_filename or None,
            )
            updated_state.artifact_filename = artifact_filename
            save_curriculum_state(updated_state, state_path=self.curriculum_state_path)
            result.artifact_filename = artifact_filename
            result.artifact_url = artifact_url
            return result

        domain_slug, task_label, role_prefix = self._analyze_request(raw_query)

        # 1. Search internet for best methods & skills for this exact user request
        methods, sources = self._research_best_methods(task_label)

        # 2. Synthesize & register domain-tailored skills in sandbox
        desired_skills = [
            f"{domain_slug}_research_analysis",
            f"{domain_slug}_structuring_and_drafting",
            f"{domain_slug}_grammar_and_quality_review",
        ]
        created_skills: list[str] = []
        for skill_name in desired_skills:
            existing = self.skill_builder.get_skill(f"dyn_{skill_name}")
            if existing is not None:
                created_skills.append(existing.name)
                continue
            manifest = self.skill_builder.synthesize_skill(skill_name, {"query": raw_query})
            created_skills.append(manifest.name if manifest is not None else skill_name)

        # 3. Dynamically construct & execute Paperclip-style multi-group org chart
        org_result = self.multi_group_orchestrator.execute_org_chart(
            raw_query=raw_query,
            domain_slug=domain_slug,
            task_label=task_label,
            role_prefix=role_prefix,
            synthesized_skills=created_skills,
            researched_methods=methods,
            sources=sources,
        )

        # 4. Synthesize complete Chapter 1 + interactive next questions & roadmap
        chat_response, full_doc, updated_state = synthesize_interactive_chapter(
            raw_query=raw_query,
            task_label=task_label,
            domain_slug=domain_slug,
            requested_scale=scale_desc or "interactive guide",
            researched_methods=methods,
            sources=sources,
            chapter_index=0,
            existing_state=None,
            enable_web_research=self.enable_web_research,
            state_path=self.curriculum_state_path,
        )

        result = DelegationResult(
            declined_single_turn=True,
            reason=(
                f"Generating {scale_desc or 'a full-scale deliverable'} in a single chat turn "
                "causes truncation and shallow output; instead, a multi-group agent organization "
                "was dynamically created and delivered Chapter 1 interactively."
            ),
            task_label=task_label,
            domain_slug=domain_slug,
            requested_scale=scale_desc or "interactive guide",
            researched_methods=methods,
            sources=updated_state.sources,
            created_skills=created_skills,
            spawned_agents=org_result.all_agent_names,
            spawned_groups=[g.group_name for g in org_result.groups],
            agent_outputs={g.group_name: g.outputs for g in org_result.groups},
            org_chart=org_result,
            final_document=chat_response,
        )
        artifact_filename, artifact_url = self._save_response_artifact(
            result,
            document_text=full_doc,
        )
        updated_state.artifact_filename = artifact_filename
        save_curriculum_state(updated_state, state_path=self.curriculum_state_path)
        result.artifact_filename = artifact_filename
        result.artifact_url = artifact_url
        return result

    @staticmethod
    def _save_response_artifact(
        result: DelegationResult,
        *,
        document_text: str | None = None,
        existing_filename: str | None = None,
    ) -> tuple[str, str]:
        """Persist the clean, structured deliverable document into data/artifacts/."""
        artifacts_dir = Path("data/artifacts")
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        if existing_filename:
            filename = existing_filename
        else:
            mission_id = result.org_chart.mission_id if result.org_chart else "task"
            safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", result.domain_slug).strip("_") or "deliverable"
            filename = f"{safe_slug}_{mission_id}.md"
        target = artifacts_dir / filename
        content = (document_text if document_text is not None else result.final_document).strip()
        target.write_text(content + "\n", encoding="utf-8")
        return filename, f"/api/artifacts/{filename}"

    async def delegate_async(self, raw_query: str) -> DelegationResult:
        """Non-blocking async wrapper around delegate() for FastAPI/async pipelines."""
        return await asyncio.to_thread(self.delegate, raw_query)
