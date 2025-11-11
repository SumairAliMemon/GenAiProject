"""Embeddings service wrapper.

This module attempts to use sentence-transformers when available and falls back to a
deterministic hashing-based embedding if not installed. The fallback ensures the app
can start even if heavy ML libraries are not yet installed.
"""
from typing import List


class EmbeddingsService:
    def __init__(self, model_name: str = "all-mpnet-base-v2"):
        """Initialize embeddings service with a better model.
        
        Args:
            model_name: Sentence transformer model name
                - all-MiniLM-L6-v2: 384 dim, fast, good for basic tasks (~90MB)
                - all-mpnet-base-v2: 768 dim, better quality, recommended (~420MB)
                - paraphrase-multilingual-mpnet-base-v2: 768 dim, multilingual (~1GB)
        """
        self._model = None
        try:
            from sentence_transformers import SentenceTransformer

            # Using all-mpnet-base-v2 for better embeddings (768 dimensions)
            self._model = SentenceTransformer(model_name)
        except Exception:
            # model not available — we'll use fallback
            self._model = None

    def get_embedding(self, text: str) -> List[float]:
        """Return an embedding for `text`.

        If sentence-transformers is available, returns that model's embedding (a list of floats).
        Otherwise returns a small deterministic float vector derived from the text.
        """
        if self._model is not None:
            emb = self._model.encode(text)
            return [float(x) for x in emb.tolist()]

        # fallback: simple deterministic embedding
        # split into up to 8 buckets of char codes normalized
        values = [0.0] * 8
        for i, ch in enumerate(text[:256]):
            values[i % 8] += ord(ch)
        # normalize
        total = sum(values) or 1.0
        return [v / total for v in values]


_default = EmbeddingsService()


def get_default_embedding(text: str) -> List[float]:
    """Get embedding using the default service."""
    return _default.get_embedding(text)
