"""Turn text into vectors.

Two embedders share the same interface: embed(list[str]) -> list[list[float]].
- SentenceTransformerEmbedder: a real semantic model (use this for practice).
- HashEmbedder: no download, no GPU. It only captures word overlap, not meaning.
  It exists so the pipeline runs offline and in CI tests.
"""
from __future__ import annotations

import hashlib
import math
import re

from . import config


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = config.EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer  # imported lazily
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> list[list[float]]:
        # normalize_embeddings=True -> unit vectors, so cosine similarity = dot product
        vectors = self.model.encode(texts, normalize_embeddings=True, batch_size=32)
        return [v.tolist() for v in vectors]


class HashEmbedder:
    """Feature hashing of words and character 3-grams into a fixed-size vector."""

    def __init__(self, dim: int = config.EMBEDDING_DIM):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        words = re.findall(r"\w+", text.lower())
        grams = [w[i:i + 3] for w in words if len(w) > 3 for i in range(len(w) - 2)]
        return words + grams

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            v = [0.0] * self.dim
            for f in self._features(text):
                h = int(hashlib.md5(f.encode()).hexdigest(), 16)
                v[h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out


_embedder = None


def get_embedder():
    """Load the embedder once and reuse it (loading a model is slow)."""
    global _embedder
    if _embedder is None:
        _embedder = HashEmbedder() if config.EMBEDDER == "hash" else SentenceTransformerEmbedder()
        if _embedder.dim != config.EMBEDDING_DIM:
            raise ValueError(
                f"Model outputs {_embedder.dim} dims but EMBEDDING_DIM={config.EMBEDDING_DIM}. "
                "Update EMBEDDING_DIM and re-run `python -m rag.db --reset`."
            )
    return _embedder
