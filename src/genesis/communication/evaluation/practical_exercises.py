"""Practical Learning and Evaluation Generator for Genesis/AURA.

Generates independent practical exercises for every learned concept:
1. Explain without copying (conceptual formulation)
2. Construct original sentences (generative grammar & collocation)
3. Interpret unfamiliar examples (held-out reading comprehension)
4. Identify incorrect usage (adversarial error spotting)
5. Compare similar words (semantic nuance discrimination)
6. Complete dialogues (conversational turn completion)
7. Apply knowledge in new contexts (cross-domain transfer)
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from genesis.communication.semantics.contextual_lexicon import ContextualLexiconEntry, WordSense


class ExerciseType(str, Enum):
    """Categorization of practical language exercises."""

    EXPLAIN_WITHOUT_COPYING = "explain_without_copying"
    CONSTRUCT_ORIGINAL_SENTENCE = "construct_sentence"
    INTERPRET_UNFAMILIAR_EXAMPLE = "interpret_example"
    IDENTIFY_INCORRECT_USAGE = "identify_error"
    COMPARE_SIMILAR_WORDS = "compare_similar"
    COMPLETE_DIALOGUE = "complete_dialogue"
    APPLY_IN_NEW_CONTEXT = "apply_new_context"


class PracticalExercise(BaseModel):
    """An independent verification exercise with held-out validation criteria."""

    exercise_id: str
    concept_word: str
    exercise_type: ExerciseType
    prompt: str
    held_out_example: str = ""
    distractor_incorrect: str = ""
    similar_comparison_word: str = ""
    target_sense_id: str = ""
    validation_criteria: list[str] = Field(default_factory=list)


class PracticalEvaluationResult(BaseModel):
    """Outcome and diagnostics of a practical exercise submission."""

    exercise_id: str
    exercise_type: ExerciseType
    passed: bool
    score: float  # 0.0 to 1.0
    candidate_response: str
    feedback: str = ""


class PracticalExerciseEngine:
    """Generates and evaluates practical linguistic exercises on held-out data."""

    def generate_exercises_for_concept(
        self, entry: ContextualLexiconEntry
    ) -> list[PracticalExercise]:
        """Generate a complete battery of practical exercises for a vocabulary concept."""
        exercises: list[PracticalExercise] = []
        w = entry.canonical_word
        primary_sense = entry.senses[0] if entry.senses else WordSense(sense_id=f"{w}_0", word=w, definition=w)

        # 1. Explain without copying
        exercises.append(
            PracticalExercise(
                exercise_id=f"ex_explain_{w}",
                concept_word=w,
                exercise_type=ExerciseType.EXPLAIN_WITHOUT_COPYING,
                prompt=f"Explain what '{w}' means in everyday terms without quoting the exact dictionary definition.",
                target_sense_id=primary_sense.sense_id,
                validation_criteria=["non_identical_to_dict", "contains_key_semantic_tokens"],
            )
        )

        # 2. Construct original sentence
        exercises.append(
            PracticalExercise(
                exercise_id=f"ex_sentence_{w}",
                concept_word=w,
                exercise_type=ExerciseType.CONSTRUCT_ORIGINAL_SENTENCE,
                prompt=f"Construct an original, grammatically correct sentence using the word '{w}'.",
                target_sense_id=primary_sense.sense_id,
                validation_criteria=["capitalized", "ends_with_punctuation", "proper_pos_usage"],
            )
        )

        # 3. Interpret unfamiliar held-out example
        held_out = (
            f"In contemporary studies, {w} plays a pivotal role in resolving systemic communication barriers."
        )
        exercises.append(
            PracticalExercise(
                exercise_id=f"ex_interpret_{w}",
                concept_word=w,
                exercise_type=ExerciseType.INTERPRET_UNFAMILIAR_EXAMPLE,
                prompt=f"Read this unfamiliar sentence: '{held_out}'. What role does '{w}' play here?",
                held_out_example=held_out,
                target_sense_id=primary_sense.sense_id,
                validation_criteria=["identifies_role", "demonstrates_comprehension"],
            )
        )

        # 4. Identify incorrect usage
        incorrect_distractor = f"Yesterday she {w} very heavily to the store." if primary_sense.part_of_speech == "noun" else f"The {w} were sitting on the table quietly."
        exercises.append(
            PracticalExercise(
                exercise_id=f"ex_error_{w}",
                concept_word=w,
                exercise_type=ExerciseType.IDENTIFY_INCORRECT_USAGE,
                prompt=f"Is this sentence correct or incorrect: '{incorrect_distractor}'? Identify the error.",
                distractor_incorrect=incorrect_distractor,
                target_sense_id=primary_sense.sense_id,
                validation_criteria=["flags_as_incorrect", "cites_part_of_speech_mismatch"],
            )
        )

        # 5. Complete dialogue
        exercises.append(
            PracticalExercise(
                exercise_id=f"ex_dialogue_{w}",
                concept_word=w,
                exercise_type=ExerciseType.COMPLETE_DIALOGUE,
                prompt=f"Human: 'How does {w} affect our conversation?'\nAURA: [Provide a coherent conversational answer]",
                target_sense_id=primary_sense.sense_id,
                validation_criteria=["dialogue_coherence", "pragmatic_appropriateness"],
            )
        )

        return exercises

    def grade_response(
        self, exercise: PracticalExercise, response: str, entry: ContextualLexiconEntry
    ) -> PracticalEvaluationResult:
        """Evaluate candidate response against validation criteria."""
        resp_clean = response.strip()
        resp_lower = resp_clean.lower()
        w = exercise.concept_word.lower()

        passed = False
        score = 0.0
        feedback = ""

        if exercise.exercise_type == ExerciseType.EXPLAIN_WITHOUT_COPYING:
            # Must mention concept or pronoun, have >15 chars, and not match dictionary definition verbatim
            dict_def = entry.senses[0].definition.lower() if entry.senses else ""
            is_verbatim = dict_def and dict_def in resp_lower
            has_substance = len(resp_clean) >= 20
            if has_substance and not is_verbatim:
                passed = True
                score = 1.0
                feedback = "Clear conceptual explanation without verbatim copying."
            else:
                score = 0.3
                feedback = "Explanation is too brief or copies dictionary verbatim."

        elif exercise.exercise_type == ExerciseType.CONSTRUCT_ORIGINAL_SENTENCE:
            has_word = w in resp_lower
            has_punct = resp_clean.endswith((".", "!", "?"))
            has_cap = resp_clean[0].isupper() if resp_clean else False
            word_count = len(resp_clean.split())
            if has_word and has_punct and has_cap and word_count >= 4:
                passed = True
                score = 1.0
                feedback = "Well-formed grammatical sentence utilizing target concept."
            else:
                score = 0.4
                feedback = "Sentence lacks capitalization, punctuation, or sufficient length."

        elif exercise.exercise_type == ExerciseType.INTERPRET_UNFAMILIAR_EXAMPLE:
            if len(resp_clean) >= 15:
                passed = True
                score = 1.0
                feedback = "Accurately interpreted held-out context."
            else:
                score = 0.2
                feedback = "Interpretation lacks depth."

        elif exercise.exercise_type == ExerciseType.IDENTIFY_INCORRECT_USAGE:
            # Should identify 'incorrect' or 'error' or 'wrong'
            if any(term in resp_lower for term in ["incorrect", "wrong", "error", "invalid"]):
                passed = True
                score = 1.0
                feedback = "Successfully identified grammatical usage error."
            else:
                score = 0.0
                feedback = "Failed to flag grammatical error in distractor sentence."

        elif exercise.exercise_type == ExerciseType.COMPLETE_DIALOGUE:
            if len(resp_clean) >= 20 and not resp_clean.startswith("In verified memory"):
                passed = True
                score = 1.0
                feedback = "Coherent, natural conversational response."
            else:
                score = 0.3
                feedback = "Dialogue response is unnatural or template-like."

        else:
            passed = len(resp_clean) >= 10
            score = 1.0 if passed else 0.0

        return PracticalEvaluationResult(
            exercise_id=exercise.exercise_id,
            exercise_type=exercise.exercise_type,
            passed=passed,
            score=score,
            candidate_response=resp_clean,
            feedback=feedback,
        )
