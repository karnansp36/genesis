"""Neuro-Symbolic Program Synthesis Core with Minimum Description Length (MDL)."""

from __future__ import annotations

import heapq
import itertools

from pydantic import BaseModel, Field

from genesis.domains.symbol_world import PRIMITIVE_REGISTRY
from genesis.learning.dsl import Program


class SynthesisTask(BaseModel):
    """Specification of an induction task with input-output examples."""

    name: str
    train_examples: list[tuple[list[str], list[str]]]  # (input, expected)
    test_examples: list[tuple[list[str], list[str]]] = Field(default_factory=list)


class ASTNode(BaseModel):
    """Abstract Syntax Tree node for typed program induction."""

    operator: str
    args: list[ASTNode] = Field(default_factory=list)

    def to_program(self) -> Program:
        """Flatten AST into sequential Program primitives."""
        prims = [self.operator]
        for arg in self.args:
            prims.extend(arg.to_program().primitives)
        return Program(primitives=prims)


class ProgramSynthesizer:
    """Type-directed program synthesis engine guided by Minimum Description Length."""

    def __init__(
        self,
        primitives: list[str] | None = None,
        max_depth: int = 4,
        complexity_weight: float = 1.0,
        error_weight: float = 100.0,
        primitive_weights: dict[str, float] | None = None,
    ) -> None:
        self.primitives = primitives or list(PRIMITIVE_REGISTRY.keys())
        self.max_depth = max_depth
        self.complexity_weight = complexity_weight
        self.error_weight = error_weight
        self.primitive_weights = primitive_weights or {p: 1.0 for p in self.primitives}

    def synthesize(
        self,
        task: SynthesisTask,
        max_evaluations: int = 2000,
    ) -> tuple[Program | None, int]:
        """A* search for the minimal-description-length program satisfying task examples.

        Returns (best_program, total_candidates_evaluated).
        """
        frontier: list[tuple[float, int, list[str]]] = []
        counter = itertools.count()

        # Evaluation cache: (tuple(primitives), tuple(input)) -> tuple(output)
        memo: dict[tuple[tuple[str, ...], tuple[str, ...]], tuple[str, ...]] = {}

        def eval_prog_cached(prims: list[str], examples: list[tuple[list[str], list[str]]]) -> float:
            if not examples:
                return 0.0
            correct = 0
            prims_tuple = tuple(prims)
            for inp, expected in examples:
                inp_t = tuple(inp)
                key = (prims_tuple, inp_t)
                if key in memo:
                    res_t = memo[key]
                else:
                    curr = list(inp)
                    valid = True
                    for p in prims:
                        fn = PRIMITIVE_REGISTRY.get(p)
                        if fn is None:
                            valid = False
                            break
                        curr = fn(curr)
                    res_t = tuple(curr) if valid else ()
                    memo[key] = res_t
                if list(res_t) == expected:
                    correct += 1
            return correct / len(examples)

        # Seed frontier with depth 1
        for p in self.primitives:
            acc = eval_prog_cached([p], task.train_examples)
            if acc == 1.0:
                return Program(primitives=[p]), 1
            error = 1.0 - acc
            prim_cost = self.primitive_weights.get(p, 1.0)
            cost = self.complexity_weight * 1 + self.error_weight * error + prim_cost
            heapq.heappush(frontier, (cost, next(counter), [p]))

        evaluations = len(self.primitives)

        while frontier and evaluations < max_evaluations:
            cost, _, current_prims = heapq.heappop(frontier)

            # Expand if depth allows
            if len(current_prims) < self.max_depth:
                for next_prim in self.primitives:
                    new_prims = current_prims + [next_prim]
                    evaluations += 1
                    new_acc = eval_prog_cached(new_prims, task.train_examples)
                    if new_acc == 1.0:
                        # Discovered perfect explanation with minimal description length
                        return Program(primitives=new_prims), evaluations

                    new_error = 1.0 - new_acc
                    prim_cost = sum(self.primitive_weights.get(p, 1.0) for p in new_prims)
                    new_cost = (
                        self.complexity_weight * len(new_prims)
                        + self.error_weight * new_error
                        + prim_cost
                    )
                    heapq.heappush(frontier, (new_cost, next(counter), new_prims))

        return None, evaluations

    @staticmethod
    def anti_unify(programs: list[Program]) -> list[list[str]]:
        """Extract common primitive subsequences across multiple successful programs.

        Implements DreamCoder-style library learning via common subexpression mining.
        """
        if len(programs) < 2:
            return []

        from collections import Counter

        subseq_counts: Counter[tuple[str, ...]] = Counter()
        for prog in programs:
            prims = prog.primitives
            for length in range(2, len(prims) + 1):
                for i in range(len(prims) - length + 1):
                    sub = tuple(prims[i : i + length])
                    subseq_counts[sub] += 1

        # Return subsequences that appear in >= 2 programs
        frequent = [list(sub) for sub, count in subseq_counts.items() if count >= 2]
        # Sort by length descending (prefer larger macro-abstractions)
        frequent.sort(key=lambda s: len(s), reverse=True)
        return frequent
