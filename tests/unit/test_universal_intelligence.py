"""Unit tests verifying Universal Cognitive Learning, Uncertainty Reasoning, and General Problem Solving."""

from genesis.communication.orchestrator import ConversationalOrchestrator
from genesis.learning.universal_learner import UniversalCognitiveLearner
from genesis.reasoning.problem_solver import GeneralProblemSolver
from genesis.reasoning.uncertainty import UncertaintyReasoningEngine


def test_universal_learner_scientific_and_causal():
    """Verify UniversalCognitiveLearner extracts causal, scientific, and algorithmic relations."""
    learner = UniversalCognitiveLearner(default_domain="physics")
    text = (
        "Quantum superposition causes exponential state scaling. "
        "Superconducting qubits are governed by the laws of quantum electrodynamics. "
        "Prefix sum accumulator computes running totals in O(N) time. "
        "Dijkstra algorithm optimizes single-source shortest path routing. "
        "High voltage is dangerous."
    )

    report = learner.learn_from_text(text, domain="physics")
    assert report.concepts_discovered >= 5
    assert len(report.extracted_relations) >= 4

    predicates = [r.predicate for r in report.extracted_relations]
    assert "causes" in predicates
    assert "governed_by" in predicates
    assert "computes" in predicates or "optimizes" in predicates

    # Check causal chain detection
    assert any(c["cause"] == "quantum superposition" for c in report.causal_chains)


def test_universal_learner_epistemic_calibration():
    """Verify UniversalCognitiveLearner calibrates confidence from modal markers."""
    learner = UniversalCognitiveLearner()
    fact_text = "Energy is strictly conserved in closed systems."
    hypo_text = "Tachyon particles possibly travel faster than light."

    r_fact = learner.learn_from_text(fact_text)
    r_hypo = learner.learn_from_text(hypo_text)

    assert r_fact.extracted_relations[0].confidence >= 0.95
    assert r_fact.extracted_relations[0].epistemic_status in {"fact", "law"}

    assert r_hypo.extracted_relations[0].confidence <= 0.65
    assert r_hypo.extracted_relations[0].epistemic_status == "hypothesis"
    assert len(r_hypo.epistemic_uncertainties) == 1


def test_uncertainty_engine_bayesian_diagnosis():
    """Verify UncertaintyReasoningEngine accurately solves the Base Rate Fallacy."""
    engine = UncertaintyReasoningEngine()
    # 1 in 1000 prevalence (0.001), 99% sensitivity (0.99), 5% false positive rate (0.05)
    res = engine.solve_diagnostic_bayes(
        prevalence=0.001,
        sensitivity=0.99,
        false_positive_rate=0.05,
        condition_name="rare virus",
    )
    # Expected: (0.99 * 0.001) / [(0.99 * 0.001) + (0.05 * 0.999)] = 0.00099 / 0.05094 = ~0.01943 (1.94%)
    assert res.posterior_probability < 0.025
    assert res.posterior_probability > 0.015
    assert "Base Rate Fallacy" in res.summary_verdict
    assert len(res.step_by_step_derivation) >= 5


def test_uncertainty_engine_monty_hall():
    """Verify UncertaintyReasoningEngine solves the Monty Hall Problem."""
    engine = UncertaintyReasoningEngine()
    res = engine.solve_monty_hall()
    assert abs(res.posterior_probability - (2 / 3)) < 0.001
    assert "always switch" in res.summary_verdict.lower()


def test_uncertainty_engine_entropy_decomposition():
    """Verify Shannon entropy and epistemic/aleatoric uncertainty decomposition."""
    engine = UncertaintyReasoningEngine()
    # Uniform 4-state distribution: log2(4) = 2.0 bits
    res = engine.compute_entropy_and_uncertainty(
        distribution={"A": 10.0, "B": 10.0, "C": 10.0, "D": 10.0},
        observations_count=50,
    )
    assert abs(res["shannon_entropy_bits"] - 2.0) < 0.01
    assert res["epistemic_uncertainty"] > 0.0
    assert res["aleatoric_uncertainty"] > 0.0


def test_problem_solver_deductive_syllogism():
    """Verify GeneralProblemSolver executes formal syllogistic deduction."""
    solver = GeneralProblemSolver()
    query = "All humans are mortal. Socrates is human. What is Socrates?"
    sol = solver.solve_problem(query)
    assert sol is not None
    assert sol.is_solved is True
    assert sol.problem_domain == "deductive_logic"
    assert "Socrates is mortal" in sol.final_answer


def test_problem_solver_modus_tollens():
    """Verify GeneralProblemSolver executes Modus Tollens."""
    solver = GeneralProblemSolver()
    query = "If it rains then the ground is wet. The ground is not wet. What can we conclude?"
    sol = solver.solve_problem(query)
    assert sol is not None
    assert sol.is_solved is True
    assert "Not it rains" in sol.final_answer or "not" in sol.final_answer.lower()


def test_problem_solver_algorithmic_shortest_path():
    """Verify GeneralProblemSolver identifies optimal algorithms."""
    solver = GeneralProblemSolver()
    query = "What is the optimal algorithm for finding the shortest path in a weighted graph?"
    sol = solver.solve_problem(query)
    assert sol is not None
    assert sol.problem_domain == "algorithms"
    assert "Dijkstra" in sol.final_answer


def test_orchestrator_solves_bayesian_word_problem_end_to_end():
    """Verify ConversationalOrchestrator dynamically solves uncertainty word problems end-to-end."""
    orchestrator = ConversationalOrchestrator()
    query = "A medical test is 99% accurate, but only 1 in 1000 have the disease. What is the probability of having the disease if tested positive?"
    resp = orchestrator.process(query, session_id="test_uncertainty")
    assert resp.category.value == "problem_solving"
    assert "1.94%" in resp.reply or "Base Rate" in resp.reply
    assert "Bayes" in resp.reply or "Identified Premises" in resp.reply
