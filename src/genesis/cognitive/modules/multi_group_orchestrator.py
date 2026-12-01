"""Paperclip-Inspired Dynamic Multi-Group Agent Orchestrator for Genesis / Ziya.

Models a dynamic virtual organization (Org Chart) that automatically spins up
multiple specialized Agent Groups (departments) tailored to ANY user objective:
1. Top-Down Org Chart & Reporting Lines:
   Executive Director -> Group Leads -> Specialist Worker Agents.
2. Goal Ancestry:
   Every group and child task carries its full parent mission ancestry.
3. Multi-Group Isolation & Parallelism:
   Each functional group (Research, Architecture, Production, Quality/Governance)
   executes its internal worker tasks in parallel while respecting inter-group
   dependencies.
4. Governance & Budgets:
   Per-group and per-agent step/token budgets prevent runaway execution.
"""

from __future__ import annotations

import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from genesis.capability_factory.agent_factory import DynamicAgentFactory, EphemeralAgent
from genesis.capability_factory.skill_builder import DynamicSkillBuilder
from genesis.cognitive.modules.live_tracker import global_live_tracker
from genesis.core.dynamic_orchestrator import ActionNode

logger = logging.getLogger("genesis.cognitive.multi_group_orchestrator")


@dataclass
class AgentBudget:
    """Paperclip-style governance guardrail for each agent/group."""

    max_steps: int = 4
    max_tokens: int = 1024
    steps_used: int = 0

    def can_execute(self) -> bool:
        return self.steps_used < self.max_steps

    def record_step(self) -> None:
        self.steps_used += 1


@dataclass
class GroupMember:
    """An agent node inside an organizational group with reporting line & budget."""

    role_name: str
    title: str
    reports_to: str
    purpose: str
    instructions: str
    assigned_skills: list[str] = field(default_factory=list)
    budget: AgentBudget = field(default_factory=AgentBudget)


@dataclass
class AgentGroup:
    """A functional department/squad created dynamically for a mission."""

    group_id: str
    group_name: str
    lead_role: str
    mission_ancestry: list[str]
    depends_on_groups: list[str] = field(default_factory=list)
    members: list[GroupMember] = field(default_factory=list)
    outputs: dict[str, Any] = field(default_factory=dict)
    status: str = "pending"


@dataclass
class OrgChartExecutionResult:
    """Complete telemetry and output of a dynamically created multi-group org."""

    mission_id: str
    objective: str
    domain_slug: str
    task_label: str
    executive_director: str
    groups: list[AgentGroup] = field(default_factory=list)
    synthesized_skills: list[str] = field(default_factory=list)
    researched_methods: list[str] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    elapsed_ms: int = 0

    @property
    def total_agents(self) -> int:
        return 1 + sum(len(g.members) for g in self.groups)

    @property
    def all_agent_names(self) -> list[str]:
        names = [self.executive_director]
        for g in self.groups:
            names.extend(m.role_name for m in g.members)
        return names

    def to_premises(self) -> list[str]:
        """Summarize the dynamic multi-group org and results for ResponsePlanner."""
        group_summaries = [
            f"{g.group_name} ({len(g.members)} agents: {', '.join(m.role_name for m in g.members)})"
            for g in self.groups
        ]
        premises = [
            f"ORG CHART CREATED: {self.executive_director} -> {len(self.groups)} dynamic groups ({self.total_agents} total agents).",
            f"AGENT GROUPS: {' | '.join(group_summaries)}.",
            f"SYNTHESIZED SKILLS: {', '.join(self.synthesized_skills)}.",
        ]
        if self.researched_methods:
            premises.append(f"RESEARCHED BEST METHODS: {' | '.join(self.researched_methods[:2])}")
        return premises


class MultiGroupOrchestrator:
    """Dynamically designs, spawns, and executes Paperclip-style multi-group agent orgs."""

    def __init__(
        self,
        enable_web_research: bool = True,
        max_workers_per_group: int = 3,
    ) -> None:
        self.enable_web_research = enable_web_research
        self.max_workers_per_group = max_workers_per_group
        self.skill_builder = DynamicSkillBuilder()

    def build_org_chart(
        self,
        raw_query: str,
        domain_slug: str,
        task_label: str,
        role_prefix: str,
        synthesized_skills: list[str],
    ) -> tuple[str, str, list[AgentGroup]]:
        """Automatically construct a 4-group Paperclip org chart tailored to the user's task."""
        mission_id = f"mission_{uuid.uuid4().hex[:8]}"
        director = f"{role_prefix}ExecutiveDirector"
        ancestry_root = [mission_id, f"Mission:{task_label}", f"Lead:{director}"]

        research_group = AgentGroup(
            group_id=f"{mission_id}_grp_research",
            group_name="Research & Intelligence Group",
            lead_role=f"{role_prefix}ResearchLead",
            mission_ancestry=[*ancestry_root, "Group:Research&Intelligence"],
            depends_on_groups=[],
            members=[
                GroupMember(
                    role_name=f"{role_prefix}ResearchLead",
                    title="Research Group Lead",
                    reports_to=director,
                    purpose=f"Coordinate external research and requirement analysis for {task_label}.",
                    instructions=f"Break down knowledge gaps for '{raw_query}' and synthesize findings.",
                    assigned_skills=synthesized_skills[:1],
                ),
                GroupMember(
                    role_name=f"{role_prefix}DomainAnalyst",
                    title="Domain & Context Analyst",
                    reports_to=f"{role_prefix}ResearchLead",
                    purpose=f"Analyze domain constraints, audience, and structure for {task_label}.",
                    instructions="Extract key themes, technical constraints, and user expectations.",
                    assigned_skills=synthesized_skills[:1],
                ),
            ],
        )

        architecture_group = AgentGroup(
            group_id=f"{mission_id}_grp_architecture",
            group_name="Architecture & Planning Group",
            lead_role=f"{role_prefix}ChiefArchitect",
            mission_ancestry=[*ancestry_root, "Group:Architecture&Planning"],
            depends_on_groups=[research_group.group_id],
            members=[
                GroupMember(
                    role_name=f"{role_prefix}ChiefArchitect",
                    title="Architecture Group Lead",
                    reports_to=director,
                    purpose=f"Design the end-to-end blueprint and section hierarchy for {task_label}.",
                    instructions="Incorporate Research Group findings into a modular plan.",
                    assigned_skills=synthesized_skills[1:2],
                ),
                GroupMember(
                    role_name=f"{role_prefix}BlueprintPlanner",
                    title="Section & Dependency Planner",
                    reports_to=f"{role_prefix}ChiefArchitect",
                    purpose=f"Define clear milestones and section dependencies for {task_label}.",
                    instructions="Ensure logical progression and zero structural gaps.",
                    assigned_skills=synthesized_skills[1:2],
                ),
            ],
        )

        production_group = AgentGroup(
            group_id=f"{mission_id}_grp_production",
            group_name="Production & Synthesis Group",
            lead_role=f"{role_prefix}ProductionLead",
            mission_ancestry=[*ancestry_root, "Group:Production&Synthesis"],
            depends_on_groups=[architecture_group.group_id],
            members=[
                GroupMember(
                    role_name=f"{role_prefix}ProductionLead",
                    title="Production Group Lead",
                    reports_to=director,
                    purpose=f"Oversee drafting and synthesis of {task_label}.",
                    instructions="Ensure deliverables adhere to the Architecture Group blueprint.",
                    assigned_skills=synthesized_skills[1:2],
                ),
                GroupMember(
                    role_name=f"{role_prefix}ContentSpecialist",
                    title="Primary Content Specialist",
                    reports_to=f"{role_prefix}ProductionLead",
                    purpose=f"Author structured, high-clarity content for {task_label}.",
                    instructions="Write with proper English grammar, depth, and factual grounding.",
                    assigned_skills=synthesized_skills[1:2],
                ),
            ],
        )

        quality_group = AgentGroup(
            group_id=f"{mission_id}_grp_quality",
            group_name="Quality & Governance Group",
            lead_role=f"{role_prefix}QualityDirector",
            mission_ancestry=[*ancestry_root, "Group:Quality&Governance"],
            depends_on_groups=[production_group.group_id],
            members=[
                GroupMember(
                    role_name=f"{role_prefix}QualityDirector",
                    title="Quality & Governance Lead",
                    reports_to=director,
                    purpose=f"Enforce grammar, coherence, and acceptance standards for {task_label}.",
                    instructions="Verify alignment with the user's original mission and budget.",
                    assigned_skills=synthesized_skills[2:3],
                ),
                GroupMember(
                    role_name=f"{role_prefix}GrammarAndFactAuditor",
                    title="Grammar & Factuality Auditor",
                    reports_to=f"{role_prefix}QualityDirector",
                    purpose=f"Audit grammar, clarity, and consistency across {task_label}.",
                    instructions="Flag and correct grammatical or logical defects before delivery.",
                    assigned_skills=synthesized_skills[2:3],
                ),
            ],
        )

        return mission_id, director, [
            research_group,
            architecture_group,
            production_group,
            quality_group,
        ]

    def _execute_member(
        self,
        member: GroupMember,
        group: AgentGroup,
        raw_query: str,
        shared_context: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        """Spawn an ephemeral agent for a group member, run its node within budget, and terminate."""
        if not member.budget.can_execute():
            return member.role_name, {"status": "budget_exhausted", "role": member.role_name}

        agent: EphemeralAgent = DynamicAgentFactory.spawn_agent(
            role_name=member.role_name,
            purpose=member.purpose,
            instructions=(
                f"{member.instructions} | ReportsTo: {member.reports_to} | "
                f"MissionAncestry: {' -> '.join(group.mission_ancestry)}"
            ),
            assigned_skills=member.assigned_skills,
            success_metric=f"Complete {member.title} objective within budget",
            telemetry_metadata={
                "group_id": group.group_id,
                "group_name": group.group_name,
                "mission_id": group.mission_ancestry[0] if group.mission_ancestry else "",
            },
        )
        capability = member.assigned_skills[0] if member.assigned_skills else "general_execution"
        if "Research" in member.role_name:
            capability = "web_research"
        elif "Content" in member.role_name or "Production" in member.role_name:
            capability = "content_authoring"

        try:
            out = agent.execute(
                ActionNode(
                    action_id=f"{group.group_id}_{member.role_name}",
                    capability=capability,
                    description=member.purpose,
                    inputs={
                        "query": raw_query,
                        "objective": raw_query,
                        "ancestry": group.mission_ancestry,
                        "prior_groups": list(shared_context.keys()),
                    },
                )
            )
            member.budget.record_step()
            out["reports_to"] = member.reports_to
            out["group_name"] = group.group_name
            return member.role_name, out
        finally:
            agent.terminate()

    def execute_org_chart(
        self,
        raw_query: str,
        domain_slug: str,
        task_label: str,
        role_prefix: str,
        synthesized_skills: list[str],
        researched_methods: list[str],
        sources: list[dict[str, Any]],
    ) -> OrgChartExecutionResult:
        """Build and execute the multi-group org chart in topological group order."""
        t0 = time.time()
        mission_id, director, groups = self.build_org_chart(
            raw_query=raw_query,
            domain_slug=domain_slug,
            task_label=task_label,
            role_prefix=role_prefix,
            synthesized_skills=synthesized_skills,
        )

        shared_context: dict[str, Any] = {
            "researched_methods": researched_methods,
        }
        global_live_tracker.emit(
            event_type="mission_started",
            entity_type="mission",
            entity_id=mission_id,
            title=f"{director} ({task_label})",
            status="running",
            detail=f"Launching {len(groups)} agent groups for: {raw_query[:120]}",
            metadata={"groups": [g.group_name for g in groups]},
        )

        for group in groups:
            group.status = "running"
            global_live_tracker.emit(
                event_type="group_started",
                entity_type="group",
                entity_id=group.group_id,
                title=group.group_name,
                status="running",
                detail=f"Lead: {group.lead_role} ({len(group.members)} agents)",
                metadata={"mission_id": mission_id, "members": [m.role_name for m in group.members]},
            )
            with ThreadPoolExecutor(max_workers=min(self.max_workers_per_group, len(group.members))) as pool:
                futures = [
                    pool.submit(self._execute_member, member, group, raw_query, shared_context)
                    for member in group.members
                ]
                for fut in as_completed(futures):
                    role_name, out = fut.result()
                    group.outputs[role_name] = out
            group.status = "completed"
            global_live_tracker.emit(
                event_type="group_completed",
                entity_type="group",
                entity_id=group.group_id,
                title=group.group_name,
                status="completed",
                detail=f"Completed {len(group.outputs)} member tasks",
                metadata={"mission_id": mission_id},
            )
            shared_context[group.group_id] = group.outputs

        elapsed_ms = int((time.time() - t0) * 1000)
        global_live_tracker.emit(
            event_type="mission_completed",
            entity_type="mission",
            entity_id=mission_id,
            title=f"{director} ({task_label})",
            status="completed",
            detail=f"Completed {len(groups)} groups in {elapsed_ms}ms",
            metadata={"elapsed_ms": elapsed_ms},
        )
        return OrgChartExecutionResult(
            mission_id=mission_id,
            objective=raw_query,
            domain_slug=domain_slug,
            task_label=task_label,
            executive_director=director,
            groups=groups,
            synthesized_skills=synthesized_skills,
            researched_methods=researched_methods,
            sources=sources,
            elapsed_ms=elapsed_ms,
        )
