"""Stage 1: E5-base-v2 embeddings, backed by the content-addressed cache."""
from __future__ import annotations

from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .cache import DEFAULT_IDENTITY, EmbeddingCache
from .config import ARTIFACTS


def encoder_identity():
    versions = "/".join(f"{name}={version(name)}" for name in
                        ("torch", "sentence-transformers", "transformers", "tokenizers"))
    return replace(DEFAULT_IDENTITY, inference=f"{DEFAULT_IDENTITY.inference}/{versions}")


class E5:
    """Thin wrapper: prefixes, normalisation, and cache lookups."""

    def __init__(self, device: str | None = None, cache_path: Path | None = None):
        if device not in (None, "cpu"):
            raise ValueError("The E5 encoder requires CPU execution")
        from sentence_transformers import SentenceTransformer

        identity = encoder_identity()
        self.device = "cpu"
        self.batch_size = 16
        if cache_path is None:
            cache_path = ARTIFACTS / "embedding_cache" / f"{identity.fingerprint}.npz"
        self.cache = EmbeddingCache(cache_path, identity)
        self.model = SentenceTransformer(identity.model, revision=identity.model_revision,
                                         device=self.device, trust_remote_code=False,
                                         model_kwargs={"torch_dtype": "float32", "use_safetensors": True})
        self.model.max_seq_length = identity.max_length
        dimension = getattr(self.model, "get_embedding_dimension", None)
        if dimension is None:
            dimension = self.model.get_sentence_embedding_dimension
        if (dimension() != identity.dimensions
                or self.model.tokenizer.truncation_side != "right"):
            raise ValueError("Pinned E5 snapshot does not match the embedding identity")

    def _encode_raw(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 64,
        )

    def encode_docs(self, texts) -> tuple[np.ndarray, int]:
        return self.cache.get_many([DEFAULT_IDENTITY.document_prefix + t for t in texts], self._encode_raw)

    def encode_queries(self, texts) -> tuple[np.ndarray, int]:
        return self.cache.get_many([DEFAULT_IDENTITY.query_prefix + t for t in texts], self._encode_raw)

    def encode_query(self, text: str) -> np.ndarray:
        """Encode one query without adding it to the persistent document cache."""
        return self._encode_raw([DEFAULT_IDENTITY.query_prefix + text])[0]

    def save(self) -> None:
        self.cache.save()
