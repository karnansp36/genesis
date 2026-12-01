"""Generalistic Multi-Stage & Interactive Document Synthesizer for Genesis / Ziya.

Transforms multi-group research findings, scraped web documentation, local
concept-network knowledge, and optional local Ollama generation into:
1. A complete, deep active chapter (starting with Chapter 1: Introduction),
2. Interactive "Next Chapters & Questions to Explore" with titles so the user
   can drive a progressive, self-evolving learning or research session, and
3. A persistently updated Markdown deliverable saved to `data/artifacts/`.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger("genesis.cognitive.document_synthesizer")

DEFAULT_CURRICULUM_STATE_PATH = Path("data/artifacts/curriculum_state.json")


@dataclass
class CurriculumChapter:
    """Single chapter in an interactive, progressively explored document."""

    index: int
    title: str
    guidance: str
    explored: bool = False
    content: str = ""


@dataclass
class NextQuestion:
    """Titled follow-up exploration option presented to the user."""

    number: int
    chapter_index: int
    title: str
    question: str


@dataclass
class CurriculumState:
    """Persisted interactive curriculum state for multi-turn exploration."""

    topic: str
    task_label: str
    domain_slug: str
    kind: str
    requested_scale: str
    chapters: list[CurriculumChapter] = field(default_factory=list)
    current_index: int = 0
    next_questions: list[NextQuestion] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    artifact_filename: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic": self.topic,
            "task_label": self.task_label,
            "domain_slug": self.domain_slug,
            "kind": self.kind,
            "requested_scale": self.requested_scale,
            "chapters": [asdict(c) for c in self.chapters],
            "current_index": self.current_index,
            "next_questions": [asdict(q) for q in self.next_questions],
            "sources": self.sources,
            "artifact_filename": self.artifact_filename,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CurriculumState:
        return cls(
            topic=data.get("topic", ""),
            task_label=data.get("task_label", ""),
            domain_slug=data.get("domain_slug", ""),
            kind=data.get("kind", "general"),
            requested_scale=data.get("requested_scale", "interactive guide"),
            chapters=[CurriculumChapter(**c) for c in data.get("chapters", [])],
            current_index=int(data.get("current_index", 0)),
            next_questions=[NextQuestion(**q) for q in data.get("next_questions", [])],
            sources=list(data.get("sources", [])),
            artifact_filename=data.get("artifact_filename", ""),
        )


def load_curriculum_state(
    state_path: Path = DEFAULT_CURRICULUM_STATE_PATH,
) -> CurriculumState | None:
    """Load the active interactive curriculum state if present and valid."""
    try:
        if not state_path.exists():
            return None
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and raw.get("chapters"):
            return CurriculumState.from_dict(raw)
    except Exception as exc:
        logger.debug("Could not load curriculum state: %s", exc)
    return None


def save_curriculum_state(
    state: CurriculumState,
    state_path: Path = DEFAULT_CURRICULUM_STATE_PATH,
) -> None:
    """Persist the active interactive curriculum state to disk."""
    try:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(
            json.dumps(state.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception as exc:
        logger.debug("Could not save curriculum state: %s", exc)


def resolve_followup_chapter(user_text: str, state: CurriculumState) -> int | None:
    """Match a user follow-up ('next', '2', chapter title, or question) to a chapter index."""
    t = (user_text or "").strip().lower()
    if not t or not state.chapters:
        return None

    # 1. Explicit "next" / "continue" -> first unexplored chapter after current_index
    if re.fullmatch(
        r"(?:next|continue|go\s+on|proceed|explore\s+next|next\s+chapter|next\s+section|more)",
        t,
    ):
        for ch in state.chapters:
            if ch.index > state.current_index and not ch.explored:
                return ch.index
        for ch in state.chapters:
            if not ch.explored:
                return ch.index
        return min(state.current_index + 1, len(state.chapters) - 1)

    # 2. Numeric selection ("2", "chapter 2", "option 1")
    num_match = re.fullmatch(r"(?:chapter|section|option|question|q)?\s*#?(\d{1,2})", t)
    if num_match:
        num = int(num_match.group(1))
        for nq in state.next_questions:
            if nq.number == num:
                return nq.chapter_index
        if 1 <= num <= len(state.chapters):
            return num - 1

    # 3. Title or question substring match against next_questions or chapters
    clean_t = re.sub(r"[^a-z0-9\s]", " ", t).strip()
    t_words = {w for w in clean_t.split() if len(w) > 2}
    if t_words:
        for nq in state.next_questions:
            q_text = re.sub(r"[^a-z0-9\s]", " ", f"{nq.title} {nq.question}".lower())
            if clean_t in q_text or len(t_words & set(q_text.split())) >= max(2, len(t_words) // 2 + 1):
                return nq.chapter_index
        for ch in state.chapters:
            c_text = re.sub(r"[^a-z0-9\s]", " ", ch.title.lower())
            if clean_t in c_text or len(t_words & set(c_text.split())) >= 2:
                return ch.index

    return None


def _detect_deliverable_kind(raw_query: str) -> str:
    q = (raw_query or "").lower()
    if any(w in q for w in ("tutorial", "guide", "how to", "walkthrough", "course", "learn", "teach", "explain")):
        return "tutorial"
    if any(w in q for w in ("report", "analysis", "whitepaper", "research", "study", "review")):
        return "report"
    if any(w in q for w in ("architecture", "spec", "specification", "documentation", "docs", "design", "plan", "proposal")):
        return "architecture"
    if any(w in q for w in ("story", "novel", "bio", "biography", "essay", "article", "blog")):
        return "narrative"
    return "general"


def _build_outline(topic: str, kind: str, requested_scale: str) -> list[tuple[str, str]]:
    """Generate a domain-agnostic structured section outline for any topic and deliverable kind."""
    t = topic.strip().title() or "Requested Topic"
    if kind == "tutorial":
        return [
            ("1. Introduction & Objectives", f"Overview of {t}, core purpose, real-world use cases, and what you will build or master."),
            ("2. Prerequisites & Environment Setup", f"Required tools, installation steps, and initial project configuration for {t}."),
            ("3. Core Architecture & Key Concepts", f"Foundational mental model, directory structure, and core building blocks of {t}."),
            ("4. Step-by-Step Implementation", f"Hands-on walkthrough implementing the primary workflow in {t}."),
            ("5. Data Modeling, State & Persistence", f"Structuring data, validation, and persistent storage patterns in {t}."),
            ("6. Testing, Debugging & Verification", f"Writing automated checks and verifying behavior for {t}."),
            ("7. Security, Performance & Best Practices", f"Production hardening, common pitfalls to avoid, and optimization tips for {t}."),
            ("8. Summary & Next Steps", f"Recap of key takeaways and recommended next milestones for {t} ({requested_scale})."),
        ]
    if kind == "report":
        return [
            ("1. Executive Summary", f"High-level synthesis of findings and scope for {t} ({requested_scale})."),
            ("2. Background & Context", f"Problem framing, key definitions, and current landscape of {t}."),
            ("3. Methodology & Evidence Sources", f"How evidence and domain practices for {t} were gathered and evaluated."),
            ("4. Core Findings & Analysis", f"Detailed breakdown of primary patterns, mechanisms, and trade-offs in {t}."),
            ("5. Comparative Patterns & Practical Applications", f"Real-world use cases and implementation strategies for {t}."),
            ("6. Risks, Limitations & Governance", f"Known constraints, edge cases, and quality controls for {t}."),
            ("7. Strategic Recommendations", f"Actionable next steps and prioritized roadmap for {t}."),
        ]
    if kind == "architecture":
        return [
            ("1. System Overview & Goals", f"Architectural objectives, scope, and success criteria for {t}."),
            ("2. Core Components & Responsibilities", f"Modular breakdown and boundaries across {t}."),
            ("3. Data Flow & Interfaces", f"Contracts, state transitions, and integration points in {t}."),
            ("4. Scalability, Reliability & Security", f"Failure handling, concurrency, and operational safeguards for {t}."),
            ("5. Implementation Plan & Milestones", f"Phased delivery roadmap and verification strategy for {t}."),
        ]
    if kind == "narrative":
        return [
            ("1. Opening & Premise", f"Setting the stage, central theme, and context for {t}."),
            ("2. Core Development", f"Key progression, turning points, and deeper exploration of {t}."),
            ("3. Synthesis & Key Themes", f"Connecting the central ideas and insights around {t}."),
            ("4. Conclusion", f"Closing perspective and lasting takeaways on {t}."),
        ]
    return [
        ("1. Overview", f"Introduction and scope for {t} ({requested_scale})."),
        ("2. Key Concepts & Foundations", f"Essential principles and terminology for {t}."),
        ("3. Structured Breakdown", f"Detailed exploration and practical guidance on {t}."),
        ("4. Best Practices & Common Pitfalls", f"Proven approaches and things to watch out for in {t}."),
        ("5. Summary & References", f"Key takeaways and further reading for {t}."),
    ]


def build_next_questions(
    topic: str,
    chapters: list[CurriculumChapter],
    current_index: int,
    limit: int = 4,
) -> list[NextQuestion]:
    """Generate titled follow-up questions pointing to unexplored chapters."""
    t = topic.strip().title() or "this topic"
    unexplored = [c for c in chapters if c.index != current_index and not c.explored]
    if not unexplored:
        unexplored = [c for c in chapters if c.index > current_index]

    questions: list[NextQuestion] = []
    for idx, ch in enumerate(unexplored[:limit], start=1):
        clean_title = re.sub(r"^\d+\.\s*", "", ch.title).strip()
        question = (
            f"Explore {clean_title} in {t}: {ch.guidance.rstrip('.')}"
            if ch.guidance
            else f"Walk through {clean_title} for {t} with concrete examples."
        )
        questions.append(
            NextQuestion(
                number=idx,
                chapter_index=ch.index,
                title=ch.title,
                question=question,
            )
        )
    return questions


def _gather_local_concepts(topic: str) -> list[str]:
    """Pull matching concepts/relations from Genesis's local concept network if available."""
    notes: list[str] = []
    try:
        from genesis.learning.concept_formation import global_concept_network

        summary = global_concept_network.get_summary()
        concepts = summary.get("concepts", {}) if isinstance(summary, dict) else {}
        terms = [w for w in re.findall(r"[a-zA-Z]+", topic.lower()) if len(w) > 2]
        for cname, cdata in list(concepts.items())[:120]:
            if any(term in str(cname).lower() for term in terms):
                desc = cdata.get("description") or cdata.get("definition") or ""
                if desc:
                    notes.append(f"**{cname}**: {desc}")
                if len(notes) >= 6:
                    break
    except Exception:
        pass
    return notes


def _gather_chapter_material(
    topic: str,
    chapter_title: str,
    researched_methods: list[str],
    sources: list[dict[str, Any]],
    enable_web_research: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    """Gather rich domain material for a specific chapter from web scraping and local memory."""
    collected_blocks: list[str] = []
    merged_sources: list[dict[str, Any]] = list(sources)
    seen_urls = {s.get("url") for s in merged_sources if isinstance(s, dict) and s.get("url")}

    if enable_web_research:
        try:
            from genesis.research.search import research_and_scrape

            clean_ch = re.sub(r"^\d+\.\s*", "", chapter_title)
            scraped_text, scraped_sources = research_and_scrape(
                f"{topic} {clean_ch} guide examples",
                max_urls=2,
            )
            if scraped_text:
                collected_blocks.append(scraped_text)
            for s in scraped_sources:
                url = s.get("url")
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    merged_sources.append(s)
        except Exception as exc:
            logger.debug("Chapter scrape fallback for '%s': %s", chapter_title, exc)

    local_notes = _gather_local_concepts(f"{topic} {chapter_title}")
    if local_notes:
        collected_blocks.append("Local Concept Knowledge:\n" + "\n".join(f"- {n}" for n in local_notes))

    if researched_methods:
        collected_blocks.append("Domain Insights:\n" + "\n".join(f"- {m}" for m in researched_methods[:4]))

    return "\n\n".join(collected_blocks).strip(), merged_sources


def _try_ollama_chapter(
    raw_query: str,
    topic: str,
    kind: str,
    chapter: CurriculumChapter,
    material: str,
    sources: list[dict[str, Any]],
    target_words: int = 500,
) -> str | None:
    """Use local Ollama (if running and enabled) to write a complete, deep single chapter."""
    if os.environ.get("COGNITIVE_LLM_MODE", "polish").lower() == "off":
        return None

    ollama_url = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    model_name = os.environ.get("COGNITIVE_CREATIVE_LLM_MODEL") or os.environ.get("COGNITIVE_LLM_MODEL", "qwen3.5:4b")

    sources_text = "\n".join(
        f"- {s.get('title', 'Source')}: {s.get('url', '')}"
        for s in sources[:4]
        if isinstance(s, dict)
    )

    prompt = (
        f"Write a complete, in-depth chapter (~{target_words} words) for an interactive {kind} on '{topic}'.\n"
        f"User Request: {raw_query}\n"
        f"Active Chapter: {chapter.title}\n"
        f"Chapter Scope: {chapter.guidance}\n\n"
        f"Grounding Material:\n{material[:3500] or 'Use clear, accurate domain knowledge.'}\n\n"
        + (f"References:\n{sources_text}\n\n" if sources_text else "")
        + "Requirements:\n"
        "- Produce complete, teaching-quality content (mental models, concrete steps, and code/examples where applicable).\n"
        "- Use Markdown subheadings (###).\n"
        "- Do NOT write placeholders or mention internal agents/prompts.\n"
        "- Focus ONLY on this chapter (do not summarize the other chapters)."
    )

    try:
        ping = httpx.get(f"{ollama_url}/api/tags", timeout=0.8)
        if ping.status_code != 200:
            return None
        r = httpx.post(
            f"{ollama_url}/api/generate",
            json={
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.4, "num_predict": 1400},
            },
            timeout=30.0,
        )
        if r.status_code == 200:
            text = (r.json().get("response") or "").strip()
            if len(text) > 250:
                return text
    except Exception as exc:
        logger.debug("Ollama chapter synthesis unavailable (%s); using structured synthesizer.", exc)
    return None


def _synthesize_deterministic_chapter(
    topic: str,
    kind: str,
    chapter: CurriculumChapter,
    material: str,
    researched_methods: list[str],
    local_notes: list[str],
) -> str:
    """Build a complete, readable chapter from gathered material without LLM dependency."""
    t = topic.strip().title() or "the topic"
    clean_title = re.sub(r"^\d+\.\s*", "", chapter.title).strip()

    # Extract meaningful paragraphs and code blocks from scraped material
    paragraphs: list[str] = []
    code_blocks: list[str] = []
    if material:
        for block in re.findall(r"```[\s\S]*?```", material):
            if len(block.strip()) > 12:
                code_blocks.append(block.strip())
        plain = re.sub(r"```[\s\S]*?```", "", material)
        for line in plain.splitlines():
            s = line.strip()
            if (
                len(s) >= 60
                and not s.startswith("[")
                and not s.startswith("Local Concept Knowledge:")
                and not s.startswith("Domain Insights:")
            ):
                paragraphs.append(s.lstrip("- ").strip())

    lines: list[str] = [
        f"### Overview & Objectives",
        (
            f"This chapter covers **{clean_title}** for **{t}**. {chapter.guidance} "
            f"Rather than treating {t} as a list of isolated facts, this section establishes "
            f"the core mental model, practical workflow, and key principles you need before moving forward."
        ),
        "",
        f"### Core Concepts & Deep Dive",
    ]

    if paragraphs:
        for p in paragraphs[:5]:
            lines.append(p)
            lines.append("")
    else:
        lines.append(
            f"When working with **{t}** in the context of **{clean_title}**, focus on three foundational pillars:"
        )
        lines.append(f"- **Mental Model**: Understand how components in {t} separate responsibilities and pass data cleanly.")
        lines.append(f"- **Structure & Conventions**: Follow standard {t} patterns so your work remains maintainable and predictable.")
        lines.append(f"- **Verification**: Validate assumptions early using small, testable examples before scaling up.")
        lines.append("")

    if local_notes:
        lines.append("### Related Domain Concepts")
        for note in local_notes[:4]:
            lines.append(f"- {note}")
        lines.append("")

    if code_blocks:
        lines.append("### Practical Examples")
        for cb in code_blocks[:2]:
            lines.append(cb)
            lines.append("")
    elif researched_methods:
        lines.append("### Practical Guidance & Key Insights")
        for m in researched_methods[:3]:
            lines.append(f"- {m}")
        lines.append("")

    lines.extend([
        "### Key Takeaways",
        f"- You now have the foundational context for **{clean_title}** in **{t}**.",
        "- Use the exploration options below to dive into the next chapter or drill into a specific question.",
    ])

    return "\n".join(lines).strip()


def _evolve_knowledge_from_chapter(topic: str, chapter: CurriculumChapter) -> None:
    """Feed explored chapter insights back into the local concept network (self-evolving loop)."""
    try:
        from genesis.learning.concept_formation import global_concept_network

        concept_key = f"{topic.strip().lower()}_{re.sub(r'[^a-z0-9]+', '_', chapter.title.lower()).strip('_')}"
        if hasattr(global_concept_network, "add_concept"):
            global_concept_network.add_concept(
                concept_key,
                description=chapter.content[:400] or chapter.guidance,
            )
    except Exception:
        pass


def render_curriculum_document(state: CurriculumState) -> str:
    """Render the full Markdown artifact containing all explored chapters and roadmap."""
    title = f"# {state.topic.title()} — Interactive {state.kind.title()}"
    lines: list[str] = [
        title,
        "",
        f"> **Mode:** Interactive Self-Evolving {state.kind.title()}  ",
        f"> **Scope:** {state.requested_scale}  ",
        "",
        "## Table of Contents",
    ]
    for ch in state.chapters:
        mark = "x" if ch.explored else " "
        lines.append(f"- [{mark}] {ch.title}")
    lines.append("")

    for ch in state.chapters:
        lines.append(f"## {ch.title}")
        if ch.explored and ch.content:
            lines.append(ch.content)
        else:
            lines.append(f"*{ch.guidance}* *(Not yet explored — ask to explore this chapter next.)*")
        lines.append("")

    if state.sources:
        lines.append("## References & Sources")
        for s in state.sources[:6]:
            if isinstance(s, dict):
                stitle = s.get("title") or s.get("url") or "Reference"
                surl = s.get("url") or ""
                lines.append(f"- [{stitle}]({surl})" if surl else f"- {stitle}")
        lines.append("")

    return "\n".join(lines).strip()


def render_interactive_chapter_response(state: CurriculumState, chapter_index: int) -> str:
    """Render the active chapter in full plus titled next-exploration questions."""
    ch = state.chapters[chapter_index]
    explored_count = sum(1 for c in state.chapters if c.explored)

    lines: list[str] = [
        f"# {state.topic.title()} — {ch.title}",
        f"*Interactive Chapter {chapter_index + 1} of {len(state.chapters)} ({explored_count}/{len(state.chapters)} explored)*",
        "",
        ch.content.strip(),
        "",
    ]

    if state.next_questions:
        lines.extend([
            "---",
            "## Next Chapters & Questions to Explore",
            "Reply with a **number**, **title**, or **`next`** to continue:",
            "",
        ])
        for nq in state.next_questions:
            lines.append(f"{nq.number}. **[{nq.title}]** — *{nq.question}*")
        lines.append("")

    if state.sources:
        lines.append("### References & Sources")
        for s in state.sources[:4]:
            if isinstance(s, dict):
                stitle = s.get("title") or s.get("url") or "Reference"
                surl = s.get("url") or ""
                lines.append(f"- [{stitle}]({surl})" if surl else f"- {stitle}")
        lines.append("")

    return "\n".join(lines).strip()


def synthesize_interactive_chapter(
    raw_query: str,
    task_label: str,
    domain_slug: str,
    requested_scale: str,
    researched_methods: list[str],
    sources: list[dict[str, Any]],
    *,
    chapter_index: int = 0,
    existing_state: CurriculumState | None = None,
    enable_web_research: bool = True,
    state_path: Path = DEFAULT_CURRICULUM_STATE_PATH,
) -> tuple[str, str, CurriculumState]:
    """Generate a complete chapter + titled next questions and update curriculum state.

    Returns ``(interactive_chat_response, full_document_markdown, updated_state)``.
    """
    topic = task_label.strip() or raw_query.strip()
    kind = existing_state.kind if existing_state else _detect_deliverable_kind(raw_query)

    if existing_state is not None and existing_state.chapters:
        state = existing_state
    else:
        outline = _build_outline(topic, kind, requested_scale)
        state = CurriculumState(
            topic=topic,
            task_label=task_label,
            domain_slug=domain_slug,
            kind=kind,
            requested_scale=requested_scale,
            chapters=[
                CurriculumChapter(index=idx, title=h, guidance=g)
                for idx, (h, g) in enumerate(outline)
            ],
            current_index=0,
            sources=list(sources),
        )

    safe_idx = max(0, min(chapter_index, len(state.chapters) - 1))
    chapter = state.chapters[safe_idx]

    if not chapter.explored or not chapter.content:
        material, merged_sources = _gather_chapter_material(
            topic=state.topic,
            chapter_title=chapter.title,
            researched_methods=researched_methods,
            sources=state.sources,
            enable_web_research=enable_web_research,
        )
        state.sources = merged_sources

        llm_chapter = _try_ollama_chapter(
            raw_query=raw_query,
            topic=state.topic,
            kind=state.kind,
            chapter=chapter,
            material=material,
            sources=state.sources,
        )
        if llm_chapter:
            chapter.content = llm_chapter
        else:
            local_notes = _gather_local_concepts(f"{state.topic} {chapter.title}")
            chapter.content = _synthesize_deterministic_chapter(
                topic=state.topic,
                kind=state.kind,
                chapter=chapter,
                material=material,
                researched_methods=researched_methods,
                local_notes=local_notes,
            )
        chapter.explored = True
        _evolve_knowledge_from_chapter(state.topic, chapter)

    state.current_index = safe_idx
    state.next_questions = build_next_questions(state.topic, state.chapters, safe_idx)
    save_curriculum_state(state, state_path=state_path)

    chat_response = render_interactive_chapter_response(state, safe_idx)
    full_doc = render_curriculum_document(state)
    return chat_response, full_doc, state


def synthesize_structured_document(
    raw_query: str,
    task_label: str,
    requested_scale: str,
    researched_methods: list[str],
    sources: list[dict[str, Any]],
) -> str:
    """Produce a complete interactive first chapter and structured curriculum document."""
    chat_response, _, _ = synthesize_interactive_chapter(
        raw_query=raw_query,
        task_label=task_label,
        domain_slug=re.sub(r"[^a-zA-Z0-9]+", "_", task_label.lower()).strip("_") or "topic",
        requested_scale=requested_scale,
        researched_methods=researched_methods,
        sources=sources,
        chapter_index=0,
        enable_web_research=False,
    )
    return chat_response
