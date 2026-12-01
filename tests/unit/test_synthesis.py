"""Unit tests for ProgramSynthesizer and anti-unification."""

from genesis.learning.dsl import Program
from genesis.learning.synthesis import ProgramSynthesizer, SynthesisTask


def test_program_synthesizer_mdl():
    task = SynthesisTask(
        name="test_rev",
        train_examples=[(["A", "B"], ["B", "A"]), (["1", "2", "3"], ["3", "2", "1"])],
    )
    synth = ProgramSynthesizer(max_depth=2)
    prog, evals = synth.synthesize(task)

    assert prog is not None
    assert prog.primitives == ["reverse"]
    assert evals > 0


def test_anti_unification_mining():
    p1 = Program(primitives=["reverse", "shift_1", "swap_pairs"])
    p2 = Program(primitives=["shift_2", "reverse", "shift_1"])

    common = ProgramSynthesizer.anti_unify([p1, p2])
    assert ["reverse", "shift_1"] in common
