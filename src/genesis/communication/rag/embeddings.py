"""Subword Character N-Gram & Word TF-IDF Vectorizer for Genesis Semantic Operations.

Provides pure-Python, zero-dependency, ultra-fast vectorization:
1. Tokenizes text into words and subword character n-grams (3-grams to 5-grams).
2. Computes L2-normalized sparse TF-IDF vectors.
3. Computes exact cosine similarities and centroid embeddings for prototype matching.
"""

from __future__ import annotations

import collections
import math
import string
from typing import Iterable


class SemanticVectorizer:
    """Lightweight, CPU-native sparse semantic vectorizer."""

    def __init__(self, min_ngram: int = 3, max_ngram: int = 5) -> None:
        self.min_ngram = min_ngram
        self.max_ngram = max_ngram
        self.doc_count = 0
        self.idf: dict[str, float] = collections.defaultdict(float)
        self._fitted = False

    def _tokenize(self, text: str) -> list[str]:
        clean = text.lower().translate(str.maketrans("", "", string.punctuation))
        return [w for w in clean.split() if len(w) > 1]

    def _extract_features(self, text: str) -> dict[str, float]:
        """Extract word unigrams/bigrams and subword character n-grams."""
        clean = " " + text.lower().translate(str.maketrans("", "", string.punctuation)).strip() + " "
        counts: dict[str, float] = collections.defaultdict(float)

        words = clean.split()
        for w in words:
            counts[f"w_{w}"] += 1.0

        for i in range(len(words) - 1):
            counts[f"bi_{words[i]}_{words[i+1]}"] += 1.5

        # Subword character n-grams for typo resilience and morphology
        for n in range(self.min_ngram, self.max_ngram + 1):
            for i in range(len(clean) - n + 1):
                ngram = clean[i : i + n]
                counts[f"ng_{ngram}"] += 0.5

        return counts

    def fit(self, corpus: Iterable[str]) -> None:
        """Fit IDF weights on a collection of documents."""
        df: dict[str, int] = collections.defaultdict(int)
        count = 0
        for doc in corpus:
            count += 1
            features = self._extract_features(doc)
            for k in features:
                df[k] += 1

        self.doc_count = max(1, count)
        for k, v in df.items():
            self.idf[k] = math.log((self.doc_count + 1.0) / (v + 1.0)) + 1.0
        self._fitted = True

    def transform(self, text: str) -> dict[str, float]:
        """Convert a text string into an L2-normalized TF-IDF vector."""
        features = self._extract_features(text)
        vector: dict[str, float] = {}
        norm_sq = 0.0

        for k, tf in features.items():
            idf_val = self.idf.get(k, 1.0)
            weight = (1.0 + math.log(tf)) * idf_val
            vector[k] = weight
            norm_sq += weight * weight

        if norm_sq > 0.0:
            norm = math.sqrt(norm_sq)
            for k in vector:
                vector[k] /= norm

        return vector

    def vectorize(self, text: str) -> dict[str, float]:
        """Alias for transform to produce an L2-normalized vector."""
        return self.transform(text)

    def centroid(self, texts: Iterable[str]) -> dict[str, float]:
        """Compute the L2-normalized centroid vector across multiple exemplar texts."""
        accum: dict[str, float] = collections.defaultdict(float)
        count = 0
        for t in texts:
            vec = self.transform(t)
            for k, v in vec.items():
                accum[k] += v
            count += 1

        if not accum or count == 0:
            return {}

        norm_sq = sum(v * v for v in accum.values())
        if norm_sq > 0.0:
            norm = math.sqrt(norm_sq)
            return {k: v / norm for k, v in accum.items()}
        return dict(accum)

    def cosine_similarity(self, vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
        """Compute cosine similarity between two sparse/dense unit vectors."""
        if not vec_a or not vec_b:
            return 0.0
        # Iterate over smaller vector for speed
        if len(vec_a) > len(vec_b):
            vec_a, vec_b = vec_b, vec_a

        dot = sum(val * vec_b.get(k, 0.0) for k, val in vec_a.items())
        return max(0.0, min(1.0, dot))

    def similarity(self, text_a: str, text_b: str) -> float:
        """Compute direct semantic similarity between two text snippets."""
        return self.cosine_similarity(self.transform(text_a), self.transform(text_b))


# Global singleton vectorizer
global_semantic_vectorizer = SemanticVectorizer()
