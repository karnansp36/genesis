"""Unit tests for Genesis Open-Ended Autonomous Self-Evolving Intelligence."""


from genesis.core.continuous_intelligence import ContinuousIntelligenceOrchestrator
from genesis.core.self_evolution import AutonomousSelfEvolutionEngine, ProposalStatus
from genesis.cple.discovery.open_domain import AutonomousDomainDiscoverer
from genesis.cple.discovery.strategies import AutonomousStrategyDiscoverer, LearningParadigm
from genesis.evaluation.open_eval import AutonomousEvaluationEngine, EvaluationDimension
from genesis.learning.capability import CapabilityAcquisitionEngine, CapabilitySpecification
from genesis.memory.epistemic import EpistemicTier, EpistemicTracker
from genesis.tools.registry import AutonomousToolRegistry


def test_open_ended_domain_discovery():
    """Verify autonomous profiling of arbitrary, previously unseen domains."""
    discoverer = AutonomousDomainDiscoverer()

    # Test completely novel domains
    bio_profile = discoverer.discover_domain_profile("Bioinformatics")
    assert bio_profile.paradigm in (LearningParadigm.COMPUTATIONAL_ENGINEERING, LearningParadigm.EMPIRICAL_SCIENTIFIC)
    assert len(bio_profile.fundamental_concepts) >= 4
    assert len(bio_profile.prerequisites) >= 2
    assert bio_profile.learning_strategy is not None

    quantum_profile = discoverer.discover_domain_profile("Quantum Computing")
    assert len(quantum_profile.required_tools) >= 2
    assert len(quantum_profile.evaluation_methods) >= 2

    # Task generation
    tasks = discoverer.generate_learning_tasks(quantum_profile)
    assert len(tasks) >= 5
    assert any("Prerequisite" in t.concept for t in tasks)


def test_autonomous_strategy_discovery():
    """Verify distinct, tailored learning strategies generated for different paradigms."""
    discoverer = AutonomousStrategyDiscoverer()

    code_strat = discoverer.discover_strategy("Rust Systems", LearningParadigm.COMPUTATIONAL_ENGINEERING)
    assert code_strat.evaluation_method == "sandboxed_contract_verification"
    assert any(s.action_type == "execute_sandbox" for s in code_strat.steps)

    math_strat = discoverer.discover_strategy("Topology", LearningParadigm.FORMAL_MATHEMATICAL)
    assert math_strat.evaluation_method == "formal_consistency_audit"
    assert any(s.action_type == "verify_axioms" for s in math_strat.steps)

    sci_strat = discoverer.discover_strategy("Virology", LearningParadigm.EMPIRICAL_SCIENTIFIC)
    assert any(s.action_type == "hypothesize" for s in sci_strat.steps)

    # Test efficiency update
    initial_score = code_strat.efficiency_score
    discoverer.update_strategy_efficiency(code_strat.strategy_id, success=True)
    assert code_strat.efficiency_score > initial_score


def test_autonomous_tool_discovery_and_registry():
    """Verify tool discovery, safe adapter generation, and sandboxed execution."""
    registry = AutonomousToolRegistry(auto_seed_essentials=True)

    # Tool should be registered from math
    tools = registry.list_tools()
    assert len(tools) >= 2

    # Execute math.sqrt via registered adapter
    sqrt_res = registry.execute_tool("math.sqrt", 16)
    assert sqrt_res == 4.0

    # Execute statistics.mean
    mean_res = registry.execute_tool("statistics.mean", [10, 20, 30])
    assert mean_res == 20.0

    # Dynamic discovery of new tool
    registered = registry.discover_and_register_capability_tools(["math.pow"])
    assert "math.pow" in registered
    pow_res = registry.execute_tool("math.pow", 2, 4)
    assert pow_res == 16.0


def test_epistemic_intelligence_tracking():
    """Verify 4-tier epistemic state progression, uncertainty entropy, and falsification."""
    tracker = EpistemicTracker()

    # 1. Observation
    obs = tracker.record_observation(
        subject="Superconductivity",
        predicate="occurs_below",
        target="Critical Temperature",
        source="laboratory_sensor",
        raw_evidence="Zero electrical resistance measured at 4 Kelvin.",
    )
    assert obs.tier == EpistemicTier.OBSERVATION
    assert 0.0 < obs.uncertainty_entropy <= 1.0

    # 2. Hypothesis
    hyp = tracker.form_hypothesis(
        subject="Superconductivity",
        predicate="enabled_by",
        target="Cooper Pairs",
        rationale="Electron-phonon coupling binds electrons into pairs.",
        parent_observation_ids=[obs.record_id],
    )
    assert hyp.tier == EpistemicTier.HYPOTHESIS
    assert obs.record_id in hyp.dependencies

    # 3. Elevate to Belief
    belief = tracker.elevate_to_belief(
        hyp.record_id,
        corroborating_evidence={"source": "spectroscopy", "detail": "Energy gap observed"},
    )
    assert belief.tier == EpistemicTier.BELIEF
    assert belief.confidence >= 0.75

    # 4. Promote to Validated Knowledge
    validated = tracker.promote_to_validated_knowledge(
        belief.record_id,
        experimental_outcome={"reproducibility": "confirmed", "trials": 10},
    )
    assert validated.tier == EpistemicTier.VALIDATED_KNOWLEDGE
    assert validated.confidence == 0.99

    summary = tracker.get_epistemic_summary()
    assert summary["validated_knowledge_count"] == 1


def test_capability_acquisition_lifecycle(tmp_path):
    """Verify the 12-stage capability acquisition workflow from specs to procedural memory."""
    from genesis.memory.dual_memory import DualMemorySystem
    memory = DualMemorySystem(persistence_dir=tmp_path / "genesis")

    engine = CapabilityAcquisitionEngine(memory=memory)

    spec = CapabilitySpecification(
        capability_id="compute_kinetic_energy",
        name="Kinetic Energy Calculator",
        domain="Physics Mechanics",
        description="Calculates kinetic energy: 0.5 * m * v^2",
        prerequisites=["Multiplication", "Exponents"],
        required_tool_names=["math.pow"],
        code_template=(
            "def compute_kinetic_energy(x):\n"
            "    m, v = x\n"
            "    return 0.5 * m * (v ** 2)\n"
        ),
        practice_test_cases=[((2, 3), 9.0), ((4, 2), 8.0)],
        held_out_test_cases=[((10, 4), 80.0)],
    )

    acquired = engine.acquire_capability(spec)
    assert acquired.practice_score == 1.0
    assert acquired.generalization_score == 1.0
    assert acquired.is_stored_in_procedural_memory is True
    assert len(acquired.stages_log) >= 8

    # Verify registered primitive is callable in procedural memory
    fn = memory.procedural.get_callable("compute_kinetic_energy")
    assert fn((2, 3)) == 9.0


def test_self_evolution_pipeline_with_rollback():
    """Verify self-modification proposal, sandboxed testing, promotion, and rollback."""
    engine = AutonomousSelfEvolutionEngine()

    # 1. Diagnose weakness
    weakness = engine.observe_and_diagnose(
        "search_index", {"error_rate": 0.12, "avg_latency_ms": 30.0}
    )
    assert weakness is not None

    # 2. Create proposal
    proposal = engine.create_proposal(
        target_component="search_index",
        observed_weakness=weakness,
        hypothesis="Binary search over sorted keys improves lookup efficiency.",
        baseline_code="def search(keys, target): return target in keys\n",
        proposed_code=(
            "def search(keys, target):\n"
            "    import bisect\n"
            "    idx = bisect.bisect_left(keys, target)\n"
            "    return idx < len(keys) and keys[idx] == target\n"
        ),
        validation_tests=[
            "assert search([1, 3, 5, 7], 5) is True",
            "assert search([1, 3, 5, 7], 4) is False",
        ],
    )

    # 3. Test in sandbox
    tested = engine.test_in_sandbox(proposal.proposal_id)
    assert tested is True

    # 4. Benchmark & promote
    benchmarked = engine.benchmark_and_compare(proposal.proposal_id)
    assert benchmarked is True

    promoted = engine.promote(proposal.proposal_id)
    assert promoted is True
    assert proposal.status == ProposalStatus.PROMOTED
    assert len(engine.rollback_stack) == 1

    # 5. Rollback on simulated regression
    rolled_back = engine.rollback(proposal.proposal_id)
    assert rolled_back is True
    assert proposal.status == ProposalStatus.ROLLED_BACK


def test_open_ended_evaluation_battery():
    """Verify generation and execution of multi-dimensional evaluation challenges."""
    eval_engine = AutonomousEvaluationEngine()

    known = ["Thermodynamic Entropy", "Heat Transfer"]
    challenges = eval_engine.generate_unfamiliar_challenges("Thermodynamics", known)
    assert len(challenges) >= 4

    dims = {ch.dimension for ch in challenges}
    assert EvaluationDimension.UNDERSTANDING in dims
    assert EvaluationDimension.GENERALIZATION in dims
    assert EvaluationDimension.PRACTICAL_IMPLEMENTATION in dims

    # Execute evaluation battery
    scorecard = eval_engine.evaluate_domain(
        domain="Thermodynamics",
        query_callable=lambda q: f"Thermodynamics rule governing entropy and heat transfer: {q}",
        known_concepts=known,
    )
    assert scorecard.total_challenges >= 4
    assert scorecard.overall_score > 0.0


def test_continuous_intelligence_orchestrator(tmp_path):
    """Verify complete end-to-end continuous intelligence cycle with state persistence."""
    orchestrator = ContinuousIntelligenceOrchestrator(persistence_dir=tmp_path / "genesis")

    res = orchestrator.run_single_cycle("Robotics Kinematics")
    assert res["cycle_number"] == 1
    assert res["domain"] == "Robotics Kinematics"
    assert "scorecard" in res
    assert len(res["cycle_log"]) >= 6

    # Verify state persistence file written
    assert (tmp_path / "genesis" / "continuous_intelligence_state.json").exists()

    # Second cycle preserves and increments state
    orchestrator2 = ContinuousIntelligenceOrchestrator(persistence_dir=tmp_path / "genesis")
    assert orchestrator2.state.total_cycles_completed == 1
    assert "Robotics Kinematics" in orchestrator2.state.discovered_domains
