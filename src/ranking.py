"""Deterministic similarity ranking, stable promotion, and retrieval metrics."""
from __future__ import annotations

from collections.abc import Collection, Hashable, Mapping, Sequence
from math import fsum, isfinite, log2
from typing import TypeVar


T = TypeVar("T", bound=Hashable)
RANKING_VERSION = "cosine-descending-id-ascending-stable-promotion-v1"
METRIC_VERSION = "linear-gain-ndcg-binary-mrr-recall-v1"


def similarity_order(scores: Mapping[T, float], *,
                     tie_keys: Mapping[T, str | tuple[str, str]] | None = None) -> list[T]:
    if not all(isfinite(value) for value in scores.values()):
        raise ValueError("Similarity scores must be finite")
    return sorted(scores, key=lambda key: (-scores[key], tie_keys[key] if tie_keys is not None else key))


def passers_first(ordered: Sequence[T], passing: Collection[T]) -> list[T]:
    return sorted(ordered, key=lambda item: item not in passing)


def retrieval_metrics(ranked: Sequence[T], judgments: Mapping[T, int],
                      cutoffs: Sequence[int] = (10, 50, 100, 200)) -> dict[str, float]:
    """Grades are nonnegative. Ideal DCG and recall use all eligible judgments."""
    ideal = sorted((grade for grade in judgments.values() if grade > 0), reverse=True)
    hits = [judgments.get(item, 0) for item in ranked[:max(cutoffs)]]
    first = next((rank for rank, gain in enumerate(hits, 1) if gain > 0), None)
    result = {}
    for cutoff in cutoffs:
        dcg = sum(gain / log2(rank + 2) for rank, gain in enumerate(hits[:cutoff]))
        idcg = sum(gain / log2(rank + 2) for rank, gain in enumerate(ideal[:cutoff]))
        result[f"ndcg_at_{cutoff}"] = dcg / idcg if idcg else 0.0
        result[f"mrr_at_{cutoff}"] = 1 / first if first is not None and first <= cutoff else 0.0
        result[f"recall_at_{cutoff}"] = sum(gain > 0 for gain in hits[:cutoff]) / len(ideal) if ideal else 0.0
    return result


def mean_metrics(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    return {key: fsum(row[key] for row in rows) / len(rows) for key in rows[0]} if rows else {}
