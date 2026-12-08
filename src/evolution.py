"""Search a snapshot or the union of its distinct document versions.

All versions share a single pool of entries. An entry is a (doc id, text)
pair, so a snippet that did not change between versions is one entry that
belongs to several versions, embedded once and executed once.

Ranking across versions is where the bonus gets hard: a working version and
a buggy version of the same snippet differ by a single operator, so their
embeddings are nearly identical. Running them on the example separates
them, because the buggy one prints the wrong answer.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .execute import VerificationOutcome, verify
from .ranking import passers_first, similarity_order
from .versions import VersionStore, content_hash


@dataclass
class Entry:
    doc_id: str
    text: str
    versions: list[str] = field(default_factory=list)


class History:
    def __init__(self, store: VersionStore, e5, *, snapshot=None):
        t0 = time.perf_counter()
        versions, objects = store.snapshots() if snapshot is None else snapshot
        self.names = list(versions)
        self.entries: list[Entry] = []
        index: dict[tuple[str, str], int] = {}
        self.rows: dict[str, np.ndarray] = {}

        for name in self.names:
            rows = []
            for d, h in sorted(versions[name].items()):
                key = (d, h)
                if key not in index:
                    index[key] = len(self.entries)
                    self.entries.append(Entry(d, objects[h]))
                self.entries[index[key]].versions.append(name)
                rows.append(index[key])
            self.rows[name] = np.array(rows, dtype=int)

        self.tie_keys = {i: (entry.doc_id, content_hash(entry.text)) for i, entry in enumerate(self.entries)}
        self.emb, self.encoded = e5.encode_docs([e.text for e in self.entries])
        e5.save()
        self.order = {n: i for i, n in enumerate(self.names)}
        self.build_seconds = time.perf_counter() - t0
        self._verdicts: dict[tuple[str, str, str, bool], bool] = {}

    def newest(self, i: int) -> int:
        return max(self.order[v] for v in self.entries[i].versions)

    def search(self, q_vec: np.ndarray, version: str | None, k: int):
        """Top k entries by similarity, within one version or across all."""
        rows = self.rows[version] if version else np.arange(len(self.entries))
        sims = self.emb[rows] @ q_vec
        scores = dict(zip(map(int, rows), map(float, sims), strict=True))
        top = similarity_order(scores, tie_keys=self.tie_keys)[:k]
        return top, {i: scores[i] for i in top}

    def judgments(self, relevance: dict[str, int], version: str | None = None, *,
                  excluded: set[int] | None = None) -> dict[int, int]:
        """Project document grades onto all eligible bodies within the selected scope."""
        rows = self.rows[version] if version is not None else range(len(self.entries))
        excluded = excluded or set()
        return {int(i): relevance[self.entries[i].doc_id] for i in rows
                if i not in excluded and relevance.get(self.entries[i].doc_id, 0) > 0}

    def verify(self, cands: list[int], example, *, allow_trailing_padding: bool = False) -> dict[int, bool]:
        """Run candidates on the example, reusing verdicts for code already run."""
        ex_key = (*example, allow_trailing_padding)
        keys = {i: (content_hash(self.entries[i].text), *ex_key) for i in cands}
        todo = [i for i in cands if keys[i] not in self._verdicts]
        observed = {}
        if todo:
            outcomes = verify([self.entries[i].text for i in todo], example,
                              allow_trailing_padding=allow_trailing_padding, detailed=True)
            for i, outcome in zip(todo, outcomes, strict=True):
                observed[i] = outcome is VerificationOutcome.PASS
                if outcome in (VerificationOutcome.PASS, VerificationOutcome.FAIL):
                    self._verdicts[keys[i]] = observed[i]
        return {i: observed[i] if i in observed else self._verdicts[keys[i]] for i in cands}


def rank_similarity(cands, scores):
    return sorted(cands, key=lambda i: -scores[i])


def rank_newest(cands, scores, history: History):
    """Near-identical scores tie, and the newest version wins the tie."""
    return sorted(cands, key=lambda i: (-round(scores[i], 3), -history.newest(i)))


def rank_verified(cands, scores, passed: dict[int, bool]):
    """Promote example passers, retaining similarity order and its ties."""
    return passers_first(rank_similarity(cands, scores), {i for i in passed if passed[i]})
