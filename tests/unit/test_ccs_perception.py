"""Tests for CCS Phase C1: Language Perception Engine."""
from genesis.communication.perception.normalizer import InputNormalizer
from genesis.communication.perception.tokenizer import Tokenizer
from genesis.communication.perception.morphology import MorphologicalAnalyzer
from genesis.communication.perception.syntax import SyntaxAnalyzer


class TestInputNormalizer:
    def setup_method(self):
        self.normalizer = InputNormalizer()

    def test_lowercase(self):
        assert self.normalizer.normalize("HELLO WORLD") == "hello world"

    def test_contraction_dont(self):
        result = self.normalizer.normalize("I don't know")
        assert "do not" in result

    def test_contraction_cant(self):
        result = self.normalizer.normalize("I can't do it")
        assert "cannot" in result

    def test_contraction_im(self):
        result = self.normalizer.normalize("I'm learning")
        assert "i am" in result

    def test_strip_whitespace(self):
        assert self.normalizer.normalize("  hello   world  ") == "hello world"


class TestTokenizer:
    def setup_method(self):
        self.tokenizer = Tokenizer()

    def test_basic_tokenization(self):
        tokens = self.tokenizer.tokenize("The dog runs fast")
        assert len(tokens) == 4

    def test_det_pos(self):
        tokens = self.tokenizer.tokenize("The dog")
        assert tokens[0].pos == "DET"

    def test_noun_pos(self):
        tokens = self.tokenizer.tokenize("The dog")
        assert tokens[1].pos == "NOUN"

    def test_adv_pos(self):
        tokens = self.tokenizer.tokenize("runs quickly")
        assert tokens[1].pos == "ADV"

    def test_question_mark_handled(self):
        tokens = self.tokenizer.tokenize("What is English?")
        surfaces = [t.surface.lower() for t in tokens]
        assert "english" in surfaces or any("english" in s for s in surfaces)


class TestMorphologicalAnalyzer:
    def setup_method(self):
        self.morph = MorphologicalAnalyzer()

    def test_lemmatize_running(self):
        assert self.morph.lemmatize("running", "VERB") == "run"

    def test_lemmatize_studies(self):
        result = self.morph.lemmatize("studies", "NOUN")
        assert result == "study"

    def test_lemmatize_children(self):
        result = self.morph.lemmatize("children", "NOUN")
        assert result == "child"

    def test_irregular_verb_was(self):
        result = self.morph.lemmatize("was", "VERB")
        assert result == "be"


class TestSyntaxAnalyzer:
    def setup_method(self):
        self.tokenizer = Tokenizer()
        self.syntax = SyntaxAnalyzer()

    def test_question_detection_what(self):
        tokens = self.tokenizer.tokenize("What is English?")
        result = self.syntax.analyze(tokens)
        assert result["is_question"] is True
        assert result["sentence_type"] == "interrogative"

    def test_declarative_detection(self):
        tokens = self.tokenizer.tokenize("English is a language.")
        result = self.syntax.analyze(tokens)
        assert result["sentence_type"] == "declarative"

    def test_yes_no_question(self):
        tokens = self.tokenizer.tokenize("Can you speak English?")
        result = self.syntax.analyze(tokens)
        assert result["is_question"] is True

    def test_question_word_extraction(self):
        tokens = self.tokenizer.tokenize("What is a noun?")
        result = self.syntax.analyze(tokens)
        assert result.get("question_word") == "what"
