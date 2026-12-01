"""Tests for CCS GrammarEngine."""
from genesis.communication.generation.grammar import GrammarEngine, IRREGULAR_VERBS


class TestGrammarEngine:
    def setup_method(self):
        self.grammar = GrammarEngine()

    def test_article_a(self):
        assert self.grammar.choose_article("book") == "a"

    def test_article_an(self):
        assert self.grammar.choose_article("apple") == "an"

    def test_article_an_hour(self):
        assert self.grammar.choose_article("hour") == "an"

    def test_article_a_university(self):
        assert self.grammar.choose_article("university") == "a"

    def test_make_plural_regular(self):
        assert self.grammar.make_plural("book") == "books"

    def test_make_plural_irregular(self):
        assert self.grammar.make_plural("child") == "children"

    def test_make_plural_es(self):
        assert self.grammar.make_plural("box") == "boxes"

    def test_conjugate_be_singular(self):
        assert self.grammar.conjugate_be("she", "present") == "is"

    def test_conjugate_be_plural(self):
        assert self.grammar.conjugate_be("they", "present") == "are"

    def test_conjugate_be_past(self):
        assert self.grammar.conjugate_be("he", "past") == "was"

    def test_irregular_verb_past_go(self):
        assert IRREGULAR_VERBS["go"]["past"] == "went"
