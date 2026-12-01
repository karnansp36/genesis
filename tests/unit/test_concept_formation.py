"""Unit tests for Cognitive Concept Formation and Statistical Semantic Association."""

from __future__ import annotations

from genesis.learning.concept_formation import ConceptNetwork
from genesis.reasoning.qa import answer_question


def test_concept_network_training_and_pmi() -> None:
    net = ConceptNetwork(storage_path=None, auto_load=False)

    # Train on related sentences
    text = (
        "Active listening improves English communication and conversational fluency. "
        "Verbal communication and nonverbal cues enhance dialogue and mutual understanding. "
        "Active listening and verbal communication require empathy and clarity."
    )
    result = net.train_on_text(text)
    assert result["tokens_added"] > 0
    assert result["pairs_added"] > 0

    # Words that co-occurred frequently should have positive PMI
    pmi = net.compute_pmi("active", "listening")
    assert pmi > 0.0

    # Associations check
    assocs = net.get_top_associations("listening")
    assert len(assocs) > 0

    summary = net.get_summary()
    assert summary["training_cycles"] >= 1
    assert summary["total_tokens_processed"] > 0


def test_qa_lexicon_and_model_response() -> None:
    kb = {
        "english_knowledge": {
            "lexicon": {
                "articulate": {
                    "word": "articulate",
                    "part_of_speech": "verb",
                    "phonetic": "/ɑː(ɹ)ˈtɪk.jʊ.lət/",
                    "definition": "To express ideas clearly and effectively in speech or writing.",
                    "example_sentences": ["She was able to articulate her vision clearly."],
                    "synonyms": ["express", "enunciate", "pronounce"],
                }
            },
            "definitions": {},
            "relations": [],
            "vocabulary": ["articulate"],
        }
    }

    # Ask for articulate definition
    resp = answer_question("What does articulate mean?", kb)
    assert resp.found is True
    assert "verb" in resp.answer.lower()
    assert "express ideas clearly" in resp.answer.lower()
    assert "articulate her vision" in resp.answer.lower()

    # Ask about the model and training techniques
    resp_model = answer_question("What techniques are used to train the model?", kb)
    assert resp_model.found is True
    assert "pointwise mutual information" in resp_model.answer.lower()
