from __future__ import annotations

from typing import List, Sequence

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize


class EmbeddingService:
    def __init__(self) -> None:
        self._backend = "hashing"
        self._model = None
        self._vectorizer = HashingVectorizer(
            n_features=768, alternate_sign=False, stop_words="english", norm="l2"
        )
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._model = SentenceTransformer("all-MiniLM-L6-v2")
            self._backend = "sbert"
        except Exception:
            self._model = None

    @property
    def backend(self) -> str:
        return self._backend

    def encode(self, texts: Sequence[str], corpus: Sequence[str] | None = None) -> List[List[float]]:
        if not texts:
            return []

        if self._backend == "sbert" and self._model is not None:
            vectors = self._model.encode(list(texts), normalize_embeddings=True)
            return vectors.tolist()

        matrix = self._vectorizer.transform(list(texts))
        normalized = normalize(matrix)
        return normalized.toarray().tolist()

    @staticmethod
    def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
        vec_a = np.array(a)
        vec_b = np.array(b)
        if not vec_a.size or not vec_b.size:
            return 0.0
        denominator = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
        if denominator == 0:
            return 0.0
        return float(np.dot(vec_a, vec_b) / denominator)
