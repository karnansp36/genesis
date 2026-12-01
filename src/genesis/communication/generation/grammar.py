"""CCS Grammar Engine — full rule-based English grammar system.

Implements:
- Article selection (a/an) with silent-h and consonant-u handling
- Subject-verb agreement
- Irregular plurals and verbs
- Pronoun case selection
- Grammar correction

This is a fully implemented module (not a stub) for Phase C1.
"""
from __future__ import annotations
import re

# ============================================================
# Knowledge Bases
# ============================================================

IRREGULAR_PLURALS: dict[str, str] = {
    "child": "children", "person": "people", "man": "men", "woman": "women",
    "foot": "feet", "tooth": "teeth", "goose": "geese", "mouse": "mice",
    "ox": "oxen", "leaf": "leaves", "knife": "knives", "life": "lives",
    "wolf": "wolves", "half": "halves", "self": "selves", "elf": "elves",
    "loaf": "loaves", "scarf": "scarves", "shelf": "shelves", "thief": "thieves",
}

SINGULAR_TO_PLURAL: dict[str, str] = {v: k for k, v in IRREGULAR_PLURALS.items()}

IRREGULAR_VERBS: dict[str, dict[str, str]] = {
    "go": {"past": "went", "past_participle": "gone", "third_person": "goes"},
    "be": {"past": "was", "past_participle": "been", "third_person": "is"},
    "have": {"past": "had", "past_participle": "had", "third_person": "has"},
    "do": {"past": "did", "past_participle": "done", "third_person": "does"},
    "say": {"past": "said", "past_participle": "said", "third_person": "says"},
    "get": {"past": "got", "past_participle": "gotten", "third_person": "gets"},
    "make": {"past": "made", "past_participle": "made", "third_person": "makes"},
    "know": {"past": "knew", "past_participle": "known", "third_person": "knows"},
    "think": {"past": "thought", "past_participle": "thought", "third_person": "thinks"},
    "see": {"past": "saw", "past_participle": "seen", "third_person": "sees"},
    "come": {"past": "came", "past_participle": "come", "third_person": "comes"},
    "want": {"past": "wanted", "past_participle": "wanted", "third_person": "wants"},
    "use": {"past": "used", "past_participle": "used", "third_person": "uses"},
    "find": {"past": "found", "past_participle": "found", "third_person": "finds"},
    "give": {"past": "gave", "past_participle": "given", "third_person": "gives"},
    "tell": {"past": "told", "past_participle": "told", "third_person": "tells"},
    "work": {"past": "worked", "past_participle": "worked", "third_person": "works"},
    "call": {"past": "called", "past_participle": "called", "third_person": "calls"},
    "try": {"past": "tried", "past_participle": "tried", "third_person": "tries"},
    "ask": {"past": "asked", "past_participle": "asked", "third_person": "asks"},
    "need": {"past": "needed", "past_participle": "needed", "third_person": "needs"},
    "feel": {"past": "felt", "past_participle": "felt", "third_person": "feels"},
    "leave": {"past": "left", "past_participle": "left", "third_person": "leaves"},
    "put": {"past": "put", "past_participle": "put", "third_person": "puts"},
    "mean": {"past": "meant", "past_participle": "meant", "third_person": "means"},
    "keep": {"past": "kept", "past_participle": "kept", "third_person": "keeps"},
    "run": {"past": "ran", "past_participle": "run", "third_person": "runs"},
    "write": {"past": "wrote", "past_participle": "written", "third_person": "writes"},
    "read": {"past": "read", "past_participle": "read", "third_person": "reads"},
    "sit": {"past": "sat", "past_participle": "sat", "third_person": "sits"},
    "stand": {"past": "stood", "past_participle": "stood", "third_person": "stands"},
    "hold": {"past": "held", "past_participle": "held", "third_person": "holds"},
    "bring": {"past": "brought", "past_participle": "brought", "third_person": "brings"},
    "begin": {"past": "began", "past_participle": "begun", "third_person": "begins"},
    "show": {"past": "showed", "past_participle": "shown", "third_person": "shows"},
    "hear": {"past": "heard", "past_participle": "heard", "third_person": "hears"},
    "play": {"past": "played", "past_participle": "played", "third_person": "plays"},
    "turn": {"past": "turned", "past_participle": "turned", "third_person": "turns"},
    "move": {"past": "moved", "past_participle": "moved", "third_person": "moves"},
    "live": {"past": "lived", "past_participle": "lived", "third_person": "lives"},
    "learn": {"past": "learned", "past_participle": "learned", "third_person": "learns"},
    "speak": {"past": "spoke", "past_participle": "spoken", "third_person": "speaks"},
    "lead": {"past": "led", "past_participle": "led", "third_person": "leads"},
    "eat": {"past": "ate", "past_participle": "eaten", "third_person": "eats"},
    "fall": {"past": "fell", "past_participle": "fallen", "third_person": "falls"},
    "build": {"past": "built", "past_participle": "built", "third_person": "builds"},
    "send": {"past": "sent", "past_participle": "sent", "third_person": "sends"},
    "break": {"past": "broke", "past_participle": "broken", "third_person": "breaks"},
    "cut": {"past": "cut", "past_participle": "cut", "third_person": "cuts"},
    "draw": {"past": "drew", "past_participle": "drawn", "third_person": "draws"},
    "drive": {"past": "drove", "past_participle": "driven", "third_person": "drives"},
    "buy": {"past": "bought", "past_participle": "bought", "third_person": "buys"},
    "choose": {"past": "chose", "past_participle": "chosen", "third_person": "chooses"},
    "drink": {"past": "drank", "past_participle": "drunk", "third_person": "drinks"},
}

VOWEL_SOUNDS: frozenset[str] = frozenset({"a", "e", "i", "o", "u"})

# Words beginning with 'h' but pronounced with silent h (use "an")
SILENT_H_WORDS: frozenset[str] = frozenset({
    "hour", "honest", "honour", "honor", "heir", "herb",
    "hourly", "honesty", "honorary",
})

# Words beginning with vowel letters but pronounced with consonant sounds (use "a")
CONSONANT_U_WORDS: frozenset[str] = frozenset({
    "uniform", "university", "union", "unit", "unique", "universal",
    "user", "use", "useful", "used", "usage", "using",
    "europe", "european", "euphony", "eulogy", "eunuch",
    "ukulele", "ubiquitous", "utility",
})

# Singular pronouns
SINGULAR_SUBJECTS = frozenset({
    "i", "he", "she", "it", "this", "that", "one",
})
PLURAL_SUBJECTS = frozenset({
    "we", "they", "these", "those", "you",
})

# Pronoun tables
PRONOUN_TABLE: dict[str, dict[str, str]] = {
    # gender/number → case → pronoun
    "male_singular": {
        "subjective": "he", "objective": "him", "possessive": "his",
        "reflexive": "himself",
    },
    "female_singular": {
        "subjective": "she", "objective": "her", "possessive": "her",
        "reflexive": "herself",
    },
    "neuter_singular": {
        "subjective": "it", "objective": "it", "possessive": "its",
        "reflexive": "itself",
    },
    "first_person_singular": {
        "subjective": "I", "objective": "me", "possessive": "my",
        "reflexive": "myself",
    },
    "second_person": {
        "subjective": "you", "objective": "you", "possessive": "your",
        "reflexive": "yourself",
    },
    "first_person_plural": {
        "subjective": "we", "objective": "us", "possessive": "our",
        "reflexive": "ourselves",
    },
    "third_person_plural": {
        "subjective": "they", "objective": "them", "possessive": "their",
        "reflexive": "themselves",
    },
}


class GrammarEngine:
    """Full rule-based English grammar engine.

    Provides article selection, subject-verb agreement, pluralization,
    pronoun case selection, and sentence grammar correction.
    """

    # Expose knowledge bases as class attributes for external access
    IRREGULAR_PLURALS = IRREGULAR_PLURALS
    IRREGULAR_VERBS = IRREGULAR_VERBS
    VOWEL_SOUNDS = VOWEL_SOUNDS
    SILENT_H_WORDS = SILENT_H_WORDS
    CONSONANT_U_WORDS = CONSONANT_U_WORDS

    def choose_article(self, word: str) -> str:
        """Return 'a' or 'an' based on the phonetic sound of the word.

        Handles:
        - Silent h words: 'an hour', 'an honest'
        - Consonant-sounding u/eu: 'a university', 'a user'
        - Standard vowel/consonant rules

        Args:
            word: The word immediately following the article.

        Returns:
            'a' or 'an'
        """
        w = word.strip().lower()
        if not w:
            return "a"

        # Silent h words use "an"
        if w in SILENT_H_WORDS or any(w.startswith(hw) for hw in SILENT_H_WORDS):
            return "an"

        # Consonant-sounding u/eu words use "a"
        if w in CONSONANT_U_WORDS or any(w.startswith(cuw) for cuw in CONSONANT_U_WORDS):
            return "a"

        # Standard vowel check
        if w[0] in VOWEL_SOUNDS:
            return "an"

        return "a"

    def conjugate_be(self, subject: str, tense: str) -> str:
        """Return the correct form of 'be' for a given subject and tense.

        Args:
            subject: The subject pronoun/noun (he, she, they, I, we, etc.)
            tense: 'present', 'past', or 'future'

        Returns:
            Conjugated form of 'be'.
        """
        subj = subject.lower().strip()
        if tense == "future":
            return "will be"
        elif tense == "past":
            if subj in ("i", "he", "she", "it") or subj not in PLURAL_SUBJECTS:
                return "was"
            return "were"
        else:  # present
            if subj == "i":
                return "am"
            elif subj in ("he", "she", "it") or (subj not in PLURAL_SUBJECTS and subj not in ("i", "you")):
                return "is"
            return "are"

    def make_plural(self, noun: str) -> str:
        """Return the plural form of a noun.

        Handles irregular plurals and standard suffix rules:
        - -s, -x, -z, -ch, -sh → +es
        - consonant + y → -y + ies
        - consonant + f/fe → -f + ves
        - otherwise → +s

        Args:
            noun: Singular noun.

        Returns:
            Plural form.
        """
        word = noun.strip().lower()
        if not word:
            return noun

        # Check irregular plurals
        if word in IRREGULAR_PLURALS:
            return IRREGULAR_PLURALS[word]

        # -s, -x, -z, -ch, -sh endings → +es
        if re.search(r"(s|x|z|ch|sh)$", word):
            return word + "es"

        # consonant + y → -y + ies
        if word.endswith("y") and len(word) > 1 and word[-2] not in "aeiou":
            return word[:-1] + "ies"

        # -f or -fe → -ves (self → selves, life → lives)
        if word.endswith("fe"):
            return word[:-2] + "ves"
        if word.endswith("f") and not word.endswith("ff"):
            return word[:-1] + "ves"

        # -o endings → some get -es (tomato → tomatoes), others just -s
        # For now, common ones:
        TOMATO_WORDS = {"tomato", "potato", "echo", "hero", "veto", "torpedo"}
        if word in TOMATO_WORDS:
            return word + "es"

        # Default: +s
        return word + "s"

    def make_singular(self, noun: str) -> str:
        """Return the singular form of a plural noun.

        Args:
            noun: Plural noun.

        Returns:
            Singular form.
        """
        word = noun.strip().lower()
        if not word:
            return noun

        # Check reverse irregular plurals
        if word in SINGULAR_TO_PLURAL:
            return SINGULAR_TO_PLURAL[word]

        # -ies → y
        if word.endswith("ies") and len(word) > 4:
            return word[:-3] + "y"
        # -ves → f
        if word.endswith("ves") and len(word) > 4:
            return word[:-3] + "f"
        # -es → (remove es for s/x/z/ch/sh endings)
        if word.endswith("es") and len(word) > 3:
            stem = word[:-2]
            if re.search(r"(s|x|z|ch|sh)$", stem):
                return stem
            return word[:-1]  # Just remove s
        # -s → remove s
        if word.endswith("s") and len(word) > 2 and not word.endswith("ss"):
            return word[:-1]

        return word

    def fix_subject_verb_agreement(self, subject: str, verb: str) -> str:
        """Return the correct verb form agreeing with the subject.

        Args:
            subject: The subject of the sentence.
            verb: The base form of the verb.

        Returns:
            Correctly conjugated verb.
        """
        subj = subject.lower().strip()
        v = verb.lower().strip()

        # Check if verb is 'be'
        if v == "be":
            return self.conjugate_be(subj, "present")

        # Third-person singular subjects require -s/-es
        is_third_singular = (
            subj in ("he", "she", "it")
            or (subj not in PLURAL_SUBJECTS and subj not in ("i", "you") and subj not in {"i"})
        )

        if is_third_singular:
            # Check irregular verb table
            if v in IRREGULAR_VERBS:
                return IRREGULAR_VERBS[v]["third_person"]
            # Apply regular third-person -s
            if v.endswith(("s", "x", "z", "ch", "sh", "o")):
                return v + "es"
            if v.endswith("y") and len(v) > 1 and v[-2] not in "aeiou":
                return v[:-1] + "ies"
            return v + "s"

        return v  # Base form for plural/I/you subjects

    def select_pronoun(self, entity: str, case: str) -> str:
        """Select the appropriate pronoun for an entity.

        Args:
            entity: Entity description (e.g., 'male', 'female', 'it', 'they', 'I', 'we').
            case: Grammatical case: 'subjective', 'objective', 'possessive', 'reflexive'.

        Returns:
            The correct pronoun.
        """
        e = entity.lower().strip()

        # Map entity descriptions to pronoun categories
        if e in ("i", "first_person", "speaker"):
            category = "first_person_singular"
        elif e in ("you", "second_person", "listener"):
            category = "second_person"
        elif e in ("he", "male", "man", "boy", "him"):
            category = "male_singular"
        elif e in ("she", "female", "woman", "girl", "her"):
            category = "female_singular"
        elif e in ("we", "first_person_plural", "us"):
            category = "first_person_plural"
        elif e in ("they", "them", "third_person_plural"):
            category = "third_person_plural"
        else:
            category = "neuter_singular"  # Default to 'it'

        pronouns = PRONOUN_TABLE.get(category, PRONOUN_TABLE["neuter_singular"])
        return pronouns.get(case, pronouns["subjective"])

    def correct_grammar(self, sentence: str) -> str:
        """Apply grammar correction rules to a sentence.

        Fixes:
        - 'a' vs 'an' before words
        - Double spaces
        - Basic capitalization

        Args:
            sentence: Input sentence to correct.

        Returns:
            Grammatically corrected sentence.
        """
        if not sentence.strip():
            return sentence

        # Fix 'a' vs 'an' article usage
        def fix_article(match: re.Match) -> str:
            article = match.group(1)
            word = match.group(2)
            correct_article = self.choose_article(word)
            # Preserve capitalization
            if article[0].isupper():
                correct_article = correct_article.capitalize()
            return f"{correct_article} {word}"

        result = re.sub(r"\b(a|an)\s+(\w+)", fix_article, sentence, flags=re.IGNORECASE)

        # Fix double spaces
        result = re.sub(r"\s{2,}", " ", result)

        # Capitalize first letter of sentence
        if result and not result[0].isupper():
            result = result[0].upper() + result[1:]

        return result.strip()
