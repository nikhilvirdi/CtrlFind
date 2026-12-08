"""Partition-scoped access to the pinned CoIR APPS document and judgment tables."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .config import DATASET


DATASET_REVISION = "f22508f96b7a36c2415181ed8bb76f76e04ae2d5"
_CORPUS = "corpus/corpus-00000-of-00001.parquet"
_QUERIES = "queries/queries-00000-of-00001.parquet"


@dataclass
class Corpus:
    doc_ids: list[str]
    doc_texts: list[str]
    titles: list[str] | None = field(default=None, kw_only=True)

    @property
    def retrieval_texts(self) -> list[str]:
        """MTEB passage formatting. Executable source stays in doc_texts."""
        if self.titles is None:
            return [text.strip() for text in self.doc_texts]
        return [
            (title + " " + text).strip() if title else text.strip()
            for title, text in zip(self.titles, self.doc_texts, strict=True)
        ]


@dataclass
class Apps(Corpus):
    query_ids: list[str]
    query_texts: list[str]
    qrels: dict[str, dict[str, int]]


def _read_shard(filename: str, columns: list[str], *, partition: str | None = None) -> list[dict]:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    path = hf_hub_download(repo_id=DATASET, repo_type="dataset", revision=DATASET_REVISION,
                           filename=filename)
    filters = [("partition", "=", partition)] if partition is not None else None
    return pq.read_table(path, columns=columns, filters=filters).to_pylist()


def _ordered_rows(rows: list[dict]) -> list[dict]:
    if not rows:
        raise ValueError("Dataset partition is empty")
    seen = set()
    for row in rows:
        key = row["_id"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("Dataset contains an invalid or duplicate identifier")
        if not isinstance(row["text"], str):
            raise ValueError("Dataset text is missing")
        seen.add(key)
    return sorted(rows, key=lambda row: row["_id"])


def load_corpus(*, training_only: bool = False) -> Corpus:
    """Read only candidate documents. The default is the full retrieval pool."""
    rows = _ordered_rows(_read_shard(_CORPUS, ["_id", "text", "title"],
                                     partition="train" if training_only else None))
    titles = [row["title"] or "" for row in rows]
    if not all(isinstance(title, str) for title in titles):
        raise ValueError("Invalid document title")
    return Corpus([row["_id"] for row in rows], [row["text"] for row in rows], titles=titles)


def _load_queries(partition: Literal["train", "test"], corpus: Corpus) -> Apps:
    rows = _ordered_rows(_read_shard(_QUERIES, ["_id", "text"], partition=partition))
    query_ids = [row["_id"] for row in rows]
    judgments: dict[str, dict[str, int]] = {qid: {} for qid in query_ids}
    doc_ids = set(corpus.doc_ids)
    filename = f"data/{partition}-00000-of-00001.parquet"
    for row in _read_shard(filename, ["query-id", "corpus-id", "score"]):
        qid, did, grade = row["query-id"], row["corpus-id"], row["score"]
        if qid not in judgments or did not in doc_ids:
            raise ValueError("Judgment references a query or document outside the evaluation population")
        if type(grade) is not int or grade < 0:
            raise ValueError("Judgment grades must be nonnegative integers")
        previous = judgments[qid].setdefault(did, grade)
        if previous != grade:
            raise ValueError("Conflicting relevance grades for the same query and document")
    if any(not docs for docs in judgments.values()):
        raise ValueError("An evaluation query lacks relevance judgments")
    return Apps(corpus.doc_ids, corpus.doc_texts, query_ids, [row["text"] for row in rows],
                judgments, titles=corpus.titles)


def load_training(*, training_corpus_only: bool = False) -> Apps:
    """Use only training queries and judgments, optionally also restricting candidates."""
    return _load_queries("train", load_corpus(training_only=training_corpus_only))


def load_heldout(*, authorized: bool = False) -> Apps:
    """Open the sealed query and judgment partition only after explicit authorization."""
    if authorized is not True:
        raise PermissionError("Held-out evaluation requires explicit authorization")
    return _load_queries("test", load_corpus())


def training_version_provenance() -> dict[str, str]:
    return {"dataset": DATASET, "revision": DATASET_REVISION, "partition": "train",
            "eligibility": "training queries, training judgments and training documents"}


def validate_training_version_store(path: Path) -> None:
    marker = path / "provenance.json"
    if (path.resolve() != path.absolute() or marker.is_symlink() or not marker.is_file()
            or json.loads(marker.read_text(encoding="utf-8")) != training_version_provenance()):
        raise ValueError("Version store requires provenance from the pinned training-only builder")
