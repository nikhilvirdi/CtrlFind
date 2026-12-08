"""Validated content-addressed storage for compatible embedding vectors."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from threading import RLock
from typing import Callable, Sequence
from zipfile import BadZipFile

import numpy as np

from .config import DOC_PREFIX, MAX_SEQ_LEN, MODEL_NAME, QUERY_PREFIX
from .state_io import atomic_output, exclusive_writer


MODEL_REVISION = "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"


@dataclass(frozen=True)
class EmbeddingIdentity:
    """Semantic compatibility of a vector; run and corpus settings belong elsewhere."""

    schema: int = 2
    model: str = MODEL_NAME
    model_revision: str = MODEL_REVISION
    tokenizer: str = MODEL_NAME
    tokenizer_revision: str = MODEL_REVISION
    query_prefix: str = QUERY_PREFIX
    document_prefix: str = DOC_PREFIX
    preprocessing: str = "raw-text-with-prefix"
    max_length: int = MAX_SEQ_LEN
    truncation: str = "right-with-special-tokens"
    pooling: str = "attention-mask-mean"
    normalize: bool = True
    dimensions: int = 768
    dtype: str = "float32"
    inference: str = "sentence-transformers/torch/cpu/float32/eval"

    def __post_init__(self) -> None:
        if self.schema != 2 or self.dtype != "float32":
            raise ValueError("Unsupported embedding cache schema or dtype")
        if type(self.dimensions) is not int or self.dimensions <= 0:
            raise ValueError("Embedding dimensions must be a positive integer")
        if type(self.max_length) is not int or self.max_length <= 0:
            raise ValueError("Maximum sequence length must be a positive integer")
        if type(self.normalize) is not bool:
            raise ValueError("Normalization must be a boolean")
        for revision in (self.model_revision, self.tokenizer_revision):
            if not re.fullmatch("[0-9a-f]{40}", revision):
                raise ValueError("Embedding revisions must be exact Git commit IDs")
        for name in ("model", "tokenizer", "preprocessing", "truncation", "pooling", "inference"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"Missing embedding identity field: {name}")
        if not isinstance(self.query_prefix, str) or not isinstance(self.document_prefix, str):
            raise ValueError("Embedding prefixes must be strings")

    def metadata(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.metadata().encode("utf-8")).hexdigest()


DEFAULT_IDENTITY = EmbeddingIdentity()


def text_key(namespace: str, text: str) -> str:
    return hashlib.sha256(f"{namespace}\x00{text}".encode("utf-8")).hexdigest()


class EmbeddingCache:
    def __init__(self, path: Path, identity: EmbeddingIdentity = DEFAULT_IDENTITY):
        self.path = Path(path)
        self.identity = identity
        self._namespace = identity.fingerprint
        self._index: dict[str, int] = {}
        self._vecs: list[np.ndarray] = []
        self._lock = RLock()
        self.dirty = False
        self._generation = self._disk_generation()
        if self._generation is not None:
            self._load()
            if self._disk_generation() != self._generation:
                raise RuntimeError("Embedding cache changed during load. Reopen it and retry")

    def _disk_generation(self):
        if self.path.is_symlink():
            raise ValueError("Embedding cache cannot be a symlink")
        try:
            info = self.path.stat()
        except FileNotFoundError:
            return None
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns

    def _check_vectors(self, vectors: np.ndarray, count: int) -> None:
        if vectors.shape != (count, self.identity.dimensions) or vectors.dtype != self.identity.dtype:
            raise ValueError("Embedding dimensions or dtype do not match the encoder")
        if not np.isfinite(vectors).all():
            raise ValueError("Embedding contains a non-finite value")
        if self.identity.normalize and not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
            raise ValueError("Embedding vectors are not unit normalized")

    def _load(self) -> None:
        try:
            with np.load(self.path, allow_pickle=False) as archive:
                if sorted(archive.files) != ["keys", "metadata", "vecs"]:
                    raise ValueError("Missing or unexpected cache fields")
                metadata = archive["metadata"]
                if metadata.shape != () or metadata.dtype.kind != "U" or metadata.item() != self.identity.metadata():
                    raise ValueError("Incompatible or malformed embedding identity")
                keys = archive["keys"]
                if keys.ndim != 1 or keys.dtype.kind != "U":
                    raise ValueError("Invalid cache key array")
                index = {key: i for i, key in enumerate(keys.tolist())}
                if len(index) != len(keys) or any(not re.fullmatch("[0-9a-f]{64}", key) for key in index):
                    raise ValueError("Duplicate or malformed embedding keys")
                vectors = archive["vecs"]
                self._check_vectors(vectors, len(keys))
        except (BadZipFile, EOFError, TypeError, ValueError) as exc:
            raise ValueError(f"Cannot use embedding cache {self.path}: {exc}") from exc
        self._index = index
        self._vecs = [vectors]

    def __len__(self) -> int:
        return len(self._index)

    def _matrix(self) -> np.ndarray:
        if len(self._vecs) > 1:
            self._vecs = [np.concatenate(self._vecs, axis=0)]
        if self._vecs:
            return self._vecs[0]
        return np.empty((0, self.identity.dimensions), dtype=self.identity.dtype)

    def get_many(
        self, texts: Sequence[str], encode_fn: Callable[[list[str]], np.ndarray]
    ) -> tuple[np.ndarray, int]:
        """Return vectors in request order, encoding each distinct missing text once."""
        with self._lock:
            keys = [text_key(self._namespace, text) for text in texts]
            missing = {key: text for key, text in zip(keys, texts) if key not in self._index}
            if missing:
                vectors = np.asarray(encode_fn(list(missing.values())))
                self._check_vectors(vectors, len(missing))
                start = len(self._index)
                self._index.update((key, i) for i, key in enumerate(missing, start))
                self._vecs.append(vectors)
                self.dirty = True
            return self._matrix()[[self._index[key] for key in keys]], len(missing)

    def save(self) -> None:
        with self._lock:
            if not self.dirty:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with exclusive_writer(self.path.with_suffix(self.path.suffix + ".lock")):
                if self._disk_generation() != self._generation:
                    raise RuntimeError("Embedding cache changed on disk. Reopen it and retry")
                with atomic_output(self.path) as stream:
                    np.savez(stream, metadata=self.identity.metadata(),
                             keys=np.asarray(list(self._index), dtype="U64"), vecs=self._matrix())
                self._generation = self._disk_generation()
                self.dirty = False
