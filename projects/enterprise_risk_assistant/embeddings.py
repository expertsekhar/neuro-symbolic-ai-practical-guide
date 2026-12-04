"""Optional sentence-transformer embedding provider for the RAG teaching project."""
from __future__ import annotations
from typing import Protocol, Sequence
import numpy as np

class EmbeddingProvider(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray: ...

class SentenceTransformerProvider:
    """Lazy local embedding provider; model weights are downloaded by sentence-transformers."""
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Install requirements-semantic.txt to enable semantic embeddings") from exc
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self.model.encode(list(texts), convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(vectors, dtype=float)

def semantic_scores(query: str, documents: Sequence[str], provider: EmbeddingProvider) -> list[float]:
    """Return cosine similarities; provider output is normalized defensively here."""
    if not query.strip() or not documents:
        return []
    vectors = np.asarray(provider.encode([query, *documents]), dtype=float)
    if vectors.ndim != 2 or vectors.shape[0] != len(documents) + 1:
        raise ValueError("Embedding provider returned an invalid matrix shape")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized = vectors / np.maximum(norms, 1e-12)
    return (normalized[1:] @ normalized[0]).astype(float).tolist()
