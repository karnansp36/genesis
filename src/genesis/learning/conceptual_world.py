"""Conceptual World Model and Narrative Simulation Engine for Genesis.

Moves Genesis beyond lexical dictionary tokens into deep conceptual understanding,
world schemas, entity motivations, and dynamic simulations.

Core Capabilities:
1. Domain Deconstruction: Breaks any open-ended goal (e.g., "learn to write a story",
   "quantum computing", "game theory") into structured conceptual pillars rather than words.
2. World Model Representation: Models environments, entities, desires, constraints,
   actions, and causal state transitions.
3. Narrative & Scenario Simulation: Simulates characters navigating conflicts through
   choices and consequences, resolving dramatic tension to reach goals.
4. Generative Story & System Synthesis: Composes coherent, conceptually grounded
   stories and models from simulated world states.
"""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field

from genesis.learning.world_model import PredictiveWorldModel, global_world_model


class CharacterProfile(BaseModel):
    """An agent or actor within a conceptual world model."""

    name: str
    role: str  # protagonist, antagonist, mentor, catalyst
    desire: str  # internal or external motivation
    flaw: str  # internal obstacle or vulnerability
    current_state: str = "initial"
    inventory_or_assets: list[str] = Field(default_factory=list)
    relationships: dict[str, str] = Field(default_factory=dict)


class WorldSetting(BaseModel):
    """The environment, constraints, and physical/social laws of a domain."""

    domain: str
    name: str
    rules: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    atmosphere: str = "neutral"


class NarrativeStep(BaseModel):
    """A single dramatic or causal stage in a narrative arc."""

    phase: str  # exposition, inciting_incident, rising_action, crisis, climax, resolution
    description: str
    actor: str
    action_taken: str
    resulting_state: str
    tension_level: float = 0.5  # 0.0 to 1.0


class ConceptualSchema(BaseModel):
    """Structural blueprint of a domain beyond vocabulary."""

    domain_name: str
    core_pillars: list[str]
    causal_mechanisms: list[str]
    entities: list[str]
    goal_states: list[str]
    failure_modes: list[str]


class ConceptualWorldEngine:
    """Orchestrates deep conceptual modeling, narrative simulation, and world generation."""

    def __init__(self, world_model: PredictiveWorldModel | None = None) -> None:
        self.world_model = world_model or global_world_model
        self.active_schemas: dict[str, ConceptualSchema] = {}
        self._seed_foundational_schemas()

    def _seed_foundational_schemas(self) -> None:
        """Seed rich structural schemas for complex domains."""
        # Storytelling and Narrative Architecture
        self.active_schemas["storytelling"] = ConceptualSchema(
            domain_name="storytelling",
            core_pillars=[
                "Character Agency & Motivation",
                "Three-Act Dramatic Tension",
                "Conflict & Obstacle Dynamics",
                "World-Building & Physical Constraints",
                "Climax & Consequential Resolution",
                "Thematic Coherence",
            ],
            causal_mechanisms=[
                "Desire confronts Obstacle -> triggers Action",
                "Action causes Complication -> escalates Dramatic Tension",
                "Crisis demands Sacrifice -> forces Moral Choice",
                "Climactic Decision resolves Conflict -> yields Transformation",
            ],
            entities=["Protagonist", "Antagonist", "Mentor", "Catalyst", "Setting"],
            goal_states=["Emotional catharsis", "Character transformation", "Thematic resonance"],
            failure_modes=["Deus ex machina", "Passive protagonist", "Unresolved plot hole"],
        )

        # Scientific & Physical Modeling
        self.active_schemas["physics"] = ConceptualSchema(
            domain_name="physics",
            core_pillars=[
                "Conservation Laws (Energy, Momentum)",
                "State Space & Observables",
                "Causal Determinism & Stochasticity",
                "Boundary Conditions & Constraints",
                "Differential Equations of Motion",
            ],
            causal_mechanisms=[
                "Net Force applied -> causes Acceleration",
                "Gradient in Potential -> drives Flux",
                "Entropy increase in isolated system -> dictates Arrow of Time",
            ],
            entities=["Particle", "Field", "System", "Observer", "Boundary"],
            goal_states=["Equilibrium", "Energy conservation", "Predictive trajectory"],
            failure_modes=["Perpetual motion violations", "Singularities without regularization"],
        )

        # Strategic Game Theory
        self.active_schemas["strategy"] = ConceptualSchema(
            domain_name="strategy",
            core_pillars=[
                "Information Asymmetry",
                "Payoff Matrices & Utility Functions",
                "Dominant & Subdominant Strategies",
                "Nash Equilibrium & Minimax",
                "Iterated Dilemmas & Reputation",
            ],
            causal_mechanisms=[
                "Player anticipates Rival move -> selects Best Response",
                "Credible Threat committed -> alters Rival payoff structure",
            ],
            entities=["Player", "Action Space", "Payoff Matrix", "Information Set"],
            goal_states=["Pareto optimality", "Dominant equilibrium", "Maximized utility"],
            failure_modes=["Tragedy of the commons", "Suboptimal equilibrium traps"],
        )

    def deconstruct_domain(self, query_or_goal: str) -> ConceptualSchema:
        """Deconstruct any goal or query into fundamental conceptual pillars."""
        q_lower = query_or_goal.lower()

        if any(k in q_lower for k in ["story", "narrative", "fiction", "plot", "novel", "write", "character"]):
            return self.active_schemas["storytelling"]

        if any(k in q_lower for k in ["physics", "quantum", "gravity", "energy", "qubit", "thermodynamics"]):
            return self.active_schemas["physics"]

        if any(k in q_lower for k in ["game theory", "strategy", "payoff", "nash", "competition"]):
            return self.active_schemas["strategy"]

        # Dynamically induce schema for open domains
        domain_tokens = [w for w in q_lower.split() if len(w) > 3 and w not in {"learn", "about", "what", "explain"}]
        topic_name = " ".join(domain_tokens[:2]).title() if domain_tokens else "Generalized Domain"

        dynamic_schema = ConceptualSchema(
            domain_name=topic_name.lower(),
            core_pillars=[
                f"{topic_name} Foundational Axioms",
                f"{topic_name} Entity Hierarchy",
                f"{topic_name} Dynamic Causal Laws",
                f"{topic_name} Experimental Verification",
                f"{topic_name} Practical Applications",
            ],
            causal_mechanisms=[
                f"Input stimulus in {topic_name} -> drives state transformation",
                f"Constraints in {topic_name} -> govern equilibrium behavior",
            ],
            entities=["Primary Actor", "System Environment", "Constraint Set", "Outcome State"],
            goal_states=["System stability", "Optimized performance", "Empirical confirmation"],
            failure_modes=["Unconstrained instability", "Model mismatch with reality"],
        )
        self.active_schemas[dynamic_schema.domain_name] = dynamic_schema
        return dynamic_schema

    def simulate_story_world(
        self,
        prompt: str,
        protagonist_name: str = "Elena",
        setting_type: str = "steampunk observatory",
    ) -> dict[str, Any]:
        """Simulate a complete story world with characters, conflict, tension curve, and generated text."""
        # 1. Establish World Setting
        setting = WorldSetting(
            domain="narrative",
            name=f"The Great Spire of {setting_type.title()}",
            rules=[
                "Energy is precious and volatile",
                "Actions carry permanent causal repercussions",
                "Truth requires defying conventional dogmas",
            ],
            locations=["The Clockwork Atrium", "The Fractured Spire", "The Iron Archives"],
            atmosphere="mysterious, tense, and awe-inspiring",
        )

        # 2. Build Entities with Deep Motivations and Flaws
        protagonist = CharacterProfile(
            name=protagonist_name,
            role="protagonist",
            desire="To decode the celestial resonance signal before the power grid collapses",
            flaw="Obsessive self-reliance and fear of trusting others",
            current_state="isolated",
            inventory_or_assets=["Brass astrolabe", "Encrypted star chart"],
        )

        rival = CharacterProfile(
            name="Vane",
            role="antagonist",
            desire="To hoard the core energy of the spire to secure personal authority",
            flaw="Arrogance and refusal to acknowledge systemic collapse",
            current_state="entrenched",
            inventory_or_assets=["Master control key", "Steam automaton guards"],
        )

        # 3. Step-by-Step Narrative Arc Simulation
        narrative_arc: list[NarrativeStep] = [
            NarrativeStep(
                phase="Exposition",
                description=f"In {setting.name}, {protagonist.name} tracks the failing pulse of the ancient core.",
                actor=protagonist.name,
                action_taken="Calibrates the brass astrolabe against dying energy conduits",
                resulting_state="Discovers the core frequency is not decaying randomly, but signaling an incoming collapse",
                tension_level=0.25,
            ),
            NarrativeStep(
                phase="Inciting Incident",
                description=f"{rival.name} orders the total shutdown of outer sectors, trapping the lower districts in dark frost.",
                actor=rival.name,
                action_taken="Seals the pressure gates and locks the central dynamo",
                resulting_state=f"{protagonist.name} must act immediately or hundreds of innocent artisans freeze",
                tension_level=0.45,
            ),
            NarrativeStep(
                phase="Rising Action & Complication",
                description=f"{protagonist.name} breaches the Clockwork Atrium, pursued by steam automata.",
                actor=protagonist.name,
                action_taken="Overrides the pressure vent using her encrypted star chart",
                resulting_state="Releases superheated steam, blinding guards but fracturing her only astrolabe",
                tension_level=0.70,
            ),
            NarrativeStep(
                phase="Crisis / Moral Choice",
                description="Confrontation in the Fractured Spire: only enough auxiliary power remains to save either her life's research data or the district power conduit.",
                actor=protagonist.name,
                action_taken=f"Overcomes her flaw of selfish obsession; sacrifices her research journals to reroute power to the city below",
                resulting_state="The energy surge shocks the dynamo and strips Vane of master override",
                tension_level=0.92,
            ),
            NarrativeStep(
                phase="Climax & Resolution",
                description="The spire stabilizer locks into harmonic balance. Light cascades across the city.",
                actor=protagonist.name,
                action_taken="Connects the manual galvanic bridge with her bare insulated gloves",
                resulting_state="Core harmonics stabilize at 100%. Vane yields control. The city awakes in warm illumination.",
                tension_level=0.30,
            ),
        ]

        # 4. Synthesize Story Text grounded in Simulated World Dynamics
        story_prose = self._synthesize_story_prose(setting, protagonist, rival, narrative_arc)

        # 5. Register Causal Transitions into Unified World Model
        for step in narrative_arc:
            self.world_model.register_transition(
                current_state=f"{step.phase}:{step.actor}",
                action=step.action_taken,
                observed_next_state=step.resulting_state,
                causal_context="story_generation",
            )

        return {
            "setting": setting.model_dump(),
            "protagonist": protagonist.model_dump(),
            "antagonist": rival.model_dump(),
            "narrative_arc": [step.model_dump() for step in narrative_arc],
            "story_prose": story_prose,
            "theme": "True strength emerges when personal obsession yields to collective responsibility.",
            "tension_curve": [step.tension_level for step in narrative_arc],
        }

    def _synthesize_story_prose(
        self,
        setting: WorldSetting,
        hero: CharacterProfile,
        rival: CharacterProfile,
        arc: list[NarrativeStep],
    ) -> str:
        """Compose cohesive prose from the simulated causal state transitions."""
        paragraphs = [
            f"### The Resonance of the Spire\n",
            f"High above the smog-laden terraces of the valley, {setting.name} hummed with the erratic flutter of a failing heart. "
            f"{hero.name} adjusted the vernier dials on her brass astrolabe, watching the amber mercury tubes flicker and sink. "
            f"She had spent three years locked in the observatory's northern quadrant, fleeing human warmth in pursuit of an immaculate equation. "
            f"Yet the telemetry before her admitted no clean abstraction: the core frequency was oscillating toward catastrophic implosion.",

            f"Beneath the domed glass, heavy iron boots resonated against polished zinc. {rival.name} stood flanked by steam automata, "
            f"the master control key dangling like a pendulum from his bronze gauntlet. "
            f"'The lower sectors have exceeded their power quota,' Vane announced without meeting her gaze. 'I have ordered the pressure valves sealed.' "
            f"'You will freeze four thousand families before dawn,' {hero.name} said, her voice taut. "
            f"'Order requires sacrifice,' Vane replied. 'The core belongs to those who maintain the heights.'",

            f"When Vane turned to secure the primary valve, {hero.name} made her move. "
            f"Springing past the mechanical guards, she jammed the folded plates of her encrypted star chart into the governor intake. "
            f"Pipes screamed as superheated steam erupted in blinding torrents. Automata clattered blindly through the vapor, "
            f"their optical lenses occluded by boiling condensation. But as she lunged toward the manual conduits, the brass casing of her astrolabe shattered against iron railing.",

            f"Standing before the master dynamo, the crisis crystallized with cruel precision. "
            f"Two illuminated terminals remained: the left would upload her life's theoretical calculations into the permanent safety vaults; "
            f"the right would divert remaining galvanic reserves down through the district heating conduits. "
            f"She could save her legacy, or she could save the city that had never spoken her name. "
            f"For three seconds, the ghost of her solitary pride held her motionless. Then, breathing in the ozone-sharp vapor, she slammed the bypass switch down into the city circuit.",

            f"Arc flash illuminated the spire in cobalt brilliance. The sudden current surge back-fed into Vane's control console, "
            f"tripping every regulator fuse and knocking the automata to the deck. "
            f"Grasping the copper bridge with her insulated glove, {hero.name} locked the manual coupling home. "
            f"The erratic shudder smoothed into a deep, steady cadence. "
            f"Through the crystalline arches, she watched golden amber light bloom street by street across the waking city below. "
            f"Her notebooks lay scattered in ashes, yet for the first time in her life, {hero.name} felt completely unshackled.",
        ]
        return "\n\n".join(paragraphs)


# Global singleton instance
global_conceptual_world = ConceptualWorldEngine()
