"""Context-Aware Utterance Normalizer, Typo Corrector, and Discourse Resolver for Genesis.

Provides robust, pure-Python, deterministic utterance preprocessing:
1. Slang and phonetic contraction expansion ("wat" -> "what", "wy" -> "why", "lisn" -> "listen").
2. Damerau-Levenshtein edit-distance typo restoration against English & domain vocabularies.
3. Discourse context boosting: Prioritizes vocabulary from recent conversation turns and active topics.
4. Anaphora & Coreference Resolution: Resolves pronouns ("that", "it", "this") using recent dialogue context.
"""

from __future__ import annotations

import re
import string
from collections import defaultdict
from typing import Any


def damerau_levenshtein_distance(s1: str, s2: str) -> int:
    """Compute Damerau-Levenshtein distance (insertions, deletions, substitutions, transpositions)."""
    d: dict[tuple[int, int], int] = {}
    len1 = len(s1)
    len2 = len(s2)
    for i in range(-1, len1 + 1):
        d[(i, -1)] = i + 1
    for j in range(-1, len2 + 1):
        d[(-1, j)] = j + 1

    for i in range(len1):
        for j in range(len2):
            cost = 0 if s1[i] == s2[j] else 1
            d[(i, j)] = min(
                d[(i - 1, j)] + 1,        # deletion
                d[(i, j - 1)] + 1,        # insertion
                d[(i - 1, j - 1)] + cost,  # substitution
            )
            if i > 0 and j > 0 and s1[i] == s2[j - 1] and s1[i - 1] == s2[j]:
                d[(i, j)] = min(d[(i, j)], d[(i - 2, j - 2)] + cost)  # transposition

    return d[(len1 - 1, len2 - 1)]


class ContextAwareNormalizer:
    """Corrects user typos and restores intended meaning using discourse context and edit distance."""

    # 1. Phonetic & Slang Fast-Map
    PHONETIC_SLANG_MAP: dict[str, str] = {
        "doo": "do",
        "du": "do",
        "wat": "what",
        "wht": "what",
        "wats": "what is",
        "whats": "what is",
        "wy": "why",
        "hw": "how",
        "plz": "please",
        "pls": "please",
        "peopl": "people",
        "ppl": "people",
        "lisn": "listen",
        "listn": "listen",
        "listning": "listening",
        "undarstanding": "understanding",
        "understandng": "understanding",
        "misunderstnding": "misunderstanding",
        "misunderstndings": "misunderstandings",
        "misunderstandng": "misunderstanding",
        "cretes": "creates",
        "crete": "create",
        "u": "you",
        "ur": "your",
        "ya": "you",
        "luv": "love",
        "r": "are",
        "bcoz": "because",
        "cuz": "because",
        "cos": "because",
        "dont": "do not",
        "doesnt": "does not",
        "isnt": "is not",
        "arent": "are not",
        "wasnt": "was not",
        "werent": "were not",
        "cant": "cannot",
        "wont": "will not",
        "didnt": "did not",
        "couldnt": "could not",
        "shouldnt": "should not",
        "wouldnt": "would not",
        "thats": "that is",
        "tht": "that",
        "wud": "would",
        "shud": "should",
        "cud": "could",
        "diff": "difference",
        "conv": "conversation",
        "convo": "conversation",
        "convarsation": "conversation",
        "conversasion": "conversation",
        "im": "i am",
        "ive": "i have",
        "id": "i would",
        "y": "why",
        "awarness": "awareness",
        "continouse": "continuous",
        "continously": "continuously",
    }

    # 2. Foundational English & Domain Lexicon
    CORE_VOCABULARY: set[str] = {
        # Structural words
        "what", "why", "how", "who", "whom", "whose", "when", "where", "which",
        "is", "are", "am", "was", "were", "be", "been", "being",
        "do", "does", "did", "done", "have", "has", "had", "having",
        "can", "could", "shall", "should", "will", "would", "may", "might", "must",
        "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
        "my", "your", "his", "its", "our", "their", "this", "that", "these", "those",
        "the", "a", "an", "in", "on", "at", "to", "for", "with", "without", "by", "from",
        "about", "into", "through", "after", "before", "under", "over", "between", "among",
        "and", "or", "but", "because", "if", "when", "while", "unless", "although", "since",
        "then", "now", "so", "also", "too", "very", "quite", "more", "most", "less", "least", "better", "worse", "well",
        "not", "always", "never", "sometimes", "often", "rarely", "usually", "seldom",
        "other", "another", "one", "ones", "two", "three", "first", "second", "third", "last", "next", "same", "different",
        "latest", "recent", "recently", "breakthrough", "breakthroughs",
        "chat", "chats", "chatting", "chatted",
        "wow", "cool", "super", "awesome", "smart", "proud",
        "grow", "grows", "growing", "growth", "grown", "grew",
        "remember", "remembers", "remembering", "remembered",
        "kalki", "karnan", "karna", "mahabharatha", "mahabharata",
        "ziya", "kavya",
        "develop", "developer", "developers", "development", "developments",
        "option", "options", "alternative", "alternatives",
        "python", "rust", "code", "coding", "software", "program", "programming",
        # Social & Polite discourse
        "nice", "meet", "meeting", "met", "welcome", "pleasure", "glad", "morning", "evening", "afternoon", "night",
        "bye", "goodbye", "later", "soon", "again", "appreciate", "appreciated", "appreciating", "appreciation",
        "friend", "friends", "friendly", "friendship", "care", "caring", "connect", "connecting",
        # Programming & Technical execution
        "output", "outputs", "outputting", "input", "inputs", "inputting",
        "review", "reviews", "reviewing", "reviewed", "reviewer",
        "debug", "debugging", "debugged", "debugger",
        "function", "functions", "method", "methods", "class", "classes",
        "loop", "loops", "looping", "variable", "variables", "constant", "constants",
        "game", "games", "guess", "guessing", "guessed", "guesses",
        "number", "numbers", "even", "odd", "prime", "integer", "float", "boolean",
        "string", "strings", "list", "lists", "dict", "dicts", "dictionary", "dictionaries",
        "array", "arrays", "print", "printing", "printed", "return", "returns", "returning", "returned",
        "example", "examples", "sample", "samples", "instance", "instances",
        "syntax", "runtime", "compile", "compiler", "compiling", "traceback", "error", "errors", "exception", "exceptions",
        # Common dialogue verbs & words
        "tell", "tells", "telling", "told",
        "ask", "asks", "asking", "asked",
        "say", "says", "saying", "said",
        "please", "thank", "thanks", "thank you",
        "help", "helps", "helping", "helped",
        "mean", "means", "meaning", "meant",
        "think", "thinks", "thinking", "thought",
        "know", "knows", "knowing", "knew", "known",
        "see", "sees", "seeing", "saw", "seen",
        "look", "looks", "looking", "looked",
        "feel", "feels", "feeling", "felt",
        "make", "makes", "making", "made",
        "give", "gives", "giving", "gave", "given",
        "take", "takes", "taking", "took", "taken",
        "get", "gets", "getting", "got", "gotten",
        "find", "finds", "finding", "found",
        "show", "shows", "showing", "shown",
        "explain", "explains", "explaining", "explained",
        "solve", "solves", "solving", "solved",
        "prove", "proves", "proving", "proved",
        "learn", "learns", "learning", "learned",
        "work", "working", "worked", "works",
        "do", "doing", "does", "did", "done",
        "status", "health", "state", "current", "telemetry",
        "project", "session", "topic", "task", "tasks", "continue", "resume", "recover",
        "self", "yourself", "quality", "response", "evolve", "evolution", "upgrade", "optimize", "algorithm",
        "repeat", "repetitive", "repeating", "repetition", "pipeline", "reasoning",
        "bicycle", "analogy", "plain", "terms",
        "eat", "eating", "ate", "sleep", "sleeping", "drink", "drinking", "breathe", "food", "water", "coffee",
        "tired", "hungry",
        "simple", "simpler", "simply", "words", "world", "time", "day", "good", "bad", "great",
        "yes", "no", "okay", "ok", "sure", "right", "hello", "hi", "hey",
        # Relational & Cognitive terms
        "conversation", "conversations", "conversational",
        "listen", "listens", "listening", "listener", "listeners",
        "hear", "hears", "hearing",
        "understand", "understands", "understanding",
        "comprehend", "comprehends", "comprehension",
        "misunderstand", "misunderstands", "misunderstanding", "misunderstandings",
        "pretend", "pretends", "pretending", "pretense",
        "fake", "fakes", "faking", "genuine", "sincere", "sincerity",
        "empathy", "empathetic", "emotion", "emotions", "emotional",
        "debt", "debts", "favor", "favors", "gratitude", "grateful",
        "reciprocity", "reciprocal", "balance", "balanced",
        "request", "requests", "demand", "demands", "command", "commands",
        "joke", "jokes", "humor", "laughter", "joy", "warmth", "tension", "relief",
        "speak", "speaks", "speaking", "speaker", "speakers",
        "talk", "talks", "talking", "share", "shares", "sharing",
        "create", "creates", "creating", "creation",
        "improve", "improves", "improving", "improvement",
        "enhance", "enhances", "enhancing", "enhancement",
        "strengthen", "strengthens", "strengthening",
        "weaken", "weakens", "weakening",
        "cause", "causes", "causing",
        "result", "results", "resulting",
        "lead", "leads", "leading",
        "depend", "depends", "depending",
        "require", "requires", "requiring",
        "difference", "differences", "different", "differ", "differs",
        "similar", "similarity", "passive", "active",
        "people", "person", "human", "humans", "mind", "minds",
        "trust", "honesty", "presence", "attention", "compliance",
        "machine", "learning", "artificial", "intelligence", "autonomous",
        "agent", "agents", "system", "model", "knowledge", "memory", "research",
        "concept", "concepts", "word", "words", "language", "dialogue", "practice",
        "love", "likes", "like", "loved", "loving", "english", "wrong", "incorrect", "mistake", "credit", "feedback",
        "tiring", "tired", "exhausted", "busy", "relax", "cooking", "cook", "pasta", "italian",
        # Emotional, Psychological & Social engagement vocabulary
        "bored", "boredom", "boring", "excited", "exciting", "excitement", "curious", "curiosity",
        "happy", "happiness", "sad", "sadness", "lonely", "loneliness", "stressed", "stress",
        "relaxed", "relaxation", "fatigue", "fun", "enjoy", "enjoyment", "bother", "bothered",
        "scared", "fear", "angry", "anger", "calm", "peace", "chill", "entertain", "entertained", "entertaining", "entertainment",
        # Culinary, Food & Preference vocabulary
        "briyani", "biryani", "pizza", "burger", "rice", "curry", "soup", "bread", "salad",
        "noodle", "noodles", "sushi", "cake", "cookie", "cookies", "fruit", "fruits", "apple",
        "mango", "banana", "chicken", "paneer", "meat", "veg", "vegetarian", "spicy", "sweet",
        "flavor", "flavors", "delicious", "tasty", "favorite", "favourite", "dishes", "dish",
        "food", "foods", "meal", "meals", "dinner", "lunch", "breakfast",
        # Conversational repair, Dialogue, Exploration & Cognitive terms
        "remove", "removes", "removing", "removed", "delete", "deletes", "deleting", "deleted",
        "text", "texts", "textual", "chat", "chats", "chatting", "chatted",
        "fix", "fixes", "fixing", "fixed", "hardcode", "hardcodes", "hardcoded", "hardcoding",
        "ai", "bot", "assistant",
        "asked", "asking", "said", "saying", "answer", "answers", "answering", "answered",
        "reply", "replies", "replying", "replied", "replay", "replaying", "replayed",
        "message", "messages", "messaging",
        "need", "needs", "needed", "needing",
        "correct", "corrects", "corrected", "correcting", "correction", "corrections",
        "proper", "properly", "appropriate", "appropriately",
        "explore", "explores", "exploring", "explored", "exploration", "exploratory",
        "continuous", "continuously", "continuity",
        "feedback", "feedbacks",
        "validate", "validates", "validating", "validated", "validation",
        "valid", "truth", "true", "accurate", "accuracy", "factual",
        "natural", "naturally", "fluent", "fluently",
        "reference", "references", "referenced", "referencing",
        "information", "inform", "informs", "informed",
        "aware", "awareness", "cognitive", "cognition",
        "connect", "connects", "connected", "connecting", "connection", "connections",
        "use", "uses", "used", "using", "user", "users",
        "hard", "soft", "easy", "complex", "simple",
        "solve", "solves", "solving", "solved", "solution", "solutions",
        "problem", "problems",
        "quantum", "qubit", "qubits", "superposition", "entanglement", "physics", "science",
        "computer", "computers", "compute", "computing",
        # Narrative, Creative & Code terms
        "write", "writes", "writing", "written", "writer",
        "story", "stories", "plot", "plots", "narrative", "narratives",
        "character", "characters", "climax", "conflict", "theme",
        "walk", "walks", "walking", "step", "steps", "world", "worlds",
        "code", "codes", "coding", "codebase", "architecture", "modify",
        "tool", "tools", "synthesize", "engine", "engines", "aware", "awareness",
        # Media, Visual & Multimodal vocabulary
        "image", "images", "picture", "pictures", "photo", "photos", "graphic", "graphics",
        "media", "video", "videos", "audio", "draw", "drawing", "visual", "visuals",
        "file", "files", "process", "processing", "processed", "processor",
        "generate", "generated", "generating", "generator", "generation",
        "pixel", "pixels", "color", "colors", "matrix", "tensor", "tensors",
        "general", "generally", "specific", "specifically",
        # Standard English Contractions & Conversational Adjectives
        "that's", "thats", "it's", "its", "what's", "whats", "how's", "hows", "who's", "whos",
        "where's", "wheres", "there's", "theres", "here's", "heres", "let's", "lets",
        "i'm", "im", "you're", "youre", "we're", "they're", "theyre",
        "i've", "ive", "you've", "youve", "we've", "weve", "they've", "theyve",
        "i'll", "ill", "you'll", "youll", "we'll", "they'll", "he'll", "she'll", "it'll",
        "i'd", "you'd", "we'd", "they'd", "he'd", "she'd",
        "don't", "dont", "doesn't", "doesnt", "didn't", "didnt",
        "isn't", "isnt", "aren't", "arent", "wasn't", "wasnt", "weren't", "werent",
        "haven't", "havent", "hasn't", "hasnt", "hadn't", "hadnt",
        "won't", "wont", "can't", "cant", "couldn't", "couldnt",
        "shouldn't", "shouldnt", "wouldn't", "wouldnt",
        "amazing", "awesome", "incredible", "cool", "exciting", "satisfying",
        "confused", "confusing", "confusion", "unclear", "fuzzy", "tricky",
        "haha", "hahaha", "hahahaha", "lol", "lmao", "rofl", "hehe",
        "react", "component", "components", "render", "rendering", "rendered",
        "blank", "mount", "mounting", "mounted", "hook", "hooks", "state", "props",
        "bank", "banks",
    }

    def __init__(self) -> None:
        self.vocab = set(self.CORE_VOCABULARY)
        self.vocab_by_len: dict[int, list[str]] = defaultdict(list)
        for w in self.vocab:
            self.vocab_by_len[len(w)].append(w)

    def register_vocabulary(self, words: list[str]) -> None:
        """Dynamically expand vocabulary with domain entities or discovered concepts."""
        for w in words:
            clean = w.lower().strip()
            if clean and clean not in self.vocab:
                self.vocab.add(clean)
                self.vocab_by_len[len(clean)].append(clean)

    def extract_discourse_vocabulary(
        self,
        recent_history: list[dict[str, Any]],
        active_concept: str = "",
        active_topic: str = "",
    ) -> set[str]:
        """Collect salient context vocabulary from recent conversation turns to prioritize corrections."""
        discourse_words = set()
        if active_concept:
            for w in active_concept.lower().split():
                if len(w) > 2:
                    discourse_words.add(w)
        if active_topic:
            for w in active_topic.lower().split():
                if len(w) > 2:
                    discourse_words.add(w)

        for msg in recent_history[-6:]:
            content = msg.get("content", "").lower()
            tokens = [t.strip(string.punctuation) for t in content.split()]
            for t in tokens:
                if len(t) > 2 and t in self.vocab:
                    discourse_words.add(t)

        return discourse_words

    def correct_word(self, word: str, discourse_vocab: set[str] | None = None) -> tuple[str, bool]:
        """Find the most probable correction for a word using context boosting and edit distance."""
        clean = word.lower().strip()
        if not clean:
            return word, False

        # Exact match in vocabulary
        if clean in self.vocab:
            return clean, False

        # Check phonetic / slang map first (catches common misspellings before suffix rules)
        if clean in self.PHONETIC_SLANG_MAP:
            return self.PHONETIC_SLANG_MAP[clean], True

        # Morphological check for valid regular English inflections
        for suffix in ("s", "es", "ed", "ing", "ly", "tion", "tions", "ment", "ments", "ness", "able"):
            if clean.endswith(suffix) and len(clean) > len(suffix) + 2:
                stem = clean[:-len(suffix)]
                if stem in self.vocab or (stem + "e") in self.vocab:
                    return clean, False

        # Words with length <= 4: never blindly guess or mutate short words unless in discourse context
        if len(clean) <= 4 and not discourse_vocab:
            return word, False

        # Words with length < 3 that aren't known: do not wildly guess
        if len(clean) < 3:
            return word, False

        # Priority 1: Check Discourse Context Vocabulary (Edit distance <= 2)
        if discourse_vocab:
            best_disc = None
            best_dist = 99
            for cand in discourse_vocab:
                if abs(len(cand) - len(clean)) <= 2:
                    dist = damerau_levenshtein_distance(clean, cand)
                    if dist <= 2 and dist < best_dist:
                        best_dist = dist
                        best_disc = cand
            if best_disc and best_dist <= 2:
                return best_disc, True

        # Priority 2: General Vocabulary Candidate Search
        # Filter candidate pool to lengths within +/- 2
        l = len(clean)
        candidate_pool: list[str] = []
        for dl in range(-2, 3):
            candidate_pool.extend(self.vocab_by_len.get(l + dl, []))

        # Sort candidate pool: words starting with the same character get checked first
        first_char = clean[0]
        same_first = [c for c in candidate_pool if c[0] == first_char]
        other_first = [c for c in candidate_pool if c[0] != first_char]

        max_allowed_dist = 1 if l <= 4 else (2 if l <= 8 else 3)
        best_cand = None
        min_dist = max_allowed_dist + 1

        # Check candidates sharing first character first (normal typos preserve first letter)
        for cand in same_first:
            dist = damerau_levenshtein_distance(clean, cand)
            if dist < min_dist:
                min_dist = dist
                best_cand = cand
                if dist == 1:
                    break

        # Check other candidates only if no same-first match, and strictly limit cross-initial distance to 1
        if min_dist > 1:
            for cand in other_first:
                dist = damerau_levenshtein_distance(clean, cand)
                # Disallow cross-initial substitution of distance >= 2 for words of length <= 6
                # (e.g. never allow "bored" -> "word")
                if dist == 1 and dist < min_dist:
                    min_dist = dist
                    best_cand = cand
                    break

        if best_cand and min_dist <= max_allowed_dist:
            return best_cand, True

        return word, False

    def normalize(
        self,
        text: str,
        recent_history: list[dict[str, Any]] | None = None,
        active_concept: str = "",
        active_topic: str = "",
    ) -> tuple[str, dict[str, str]]:
        """Normalize an input utterance: expand slang, correct typos, and resolve discourse references."""
        raw = text.strip()
        if not raw:
            return "", {}

        # 1. Collect discourse context
        discourse_vocab = self.extract_discourse_vocabulary(
            recent_history=recent_history or [],
            active_concept=active_concept,
            active_topic=active_topic,
        )

        # 2. Tokenize preserving trailing sentence punctuation
        has_question_mark = "?" in raw
        trailing_punct = "?" if has_question_mark else ("." if raw.endswith(".") else "")

        # Tokenize by whitespace
        tokens = raw.split()
        normalized_tokens: list[str] = []
        corrections: dict[str, str] = {}

        for token in tokens:
            # Strip punctuation for correction inspection
            punct_prefix = ""
            punct_suffix = ""
            while token and token[0] in string.punctuation:
                punct_prefix += token[0]
                token = token[1:]
            while token and token[-1] in string.punctuation:
                punct_suffix = token[-1] + punct_suffix
                token = token[:-1]

            if not token:
                normalized_tokens.append(punct_prefix + punct_suffix)
                continue

            corrected, was_corrected = self.correct_word(token, discourse_vocab=discourse_vocab)
            if was_corrected:
                corrections[token] = corrected
                # Preserve capitalization of original if capitalized
                if token[0].isupper() and len(corrected) > 1:
                    corrected = corrected[0].upper() + corrected[1:]
                normalized_tokens.append(punct_prefix + corrected + punct_suffix)
            else:
                normalized_tokens.append(punct_prefix + token + punct_suffix)

        normalized_sentence = " ".join(normalized_tokens)

        # 3. Coreference & Deictic Pronoun Resolution from previous conversation
        # If user asks "Can it create misunderstandings?" or "Explain that in simple words"
        resolved_concept = active_concept or active_topic
        if resolved_concept and len(resolved_concept.split()) <= 3:
            # "can it ", "does it ", "is it "
            if re.search(r"\b(can|does|could|would|will|is)\s+it\b", normalized_sentence, re.I):
                normalized_sentence = re.sub(
                    r"\b(can|does|could|would|will|is)\s+it\b",
                    rf"\1 {resolved_concept}",
                    normalized_sentence,
                    flags=re.I,
                )
                corrections["it"] = resolved_concept

            # "about it", "about that", "with that"
            if re.search(r"\b(about|with|for)\s+(it|that|this)\b", normalized_sentence, re.I):
                normalized_sentence = re.sub(
                    r"\b(about|with|for)\s+(it|that|this)\b",
                    rf"\1 {resolved_concept}",
                    normalized_sentence,
                    flags=re.I,
                )
                corrections["that"] = resolved_concept

        return normalized_sentence, corrections


# Global singleton normalizer
global_context_normalizer = ContextAwareNormalizer()
