"""MTEB integration.

MTEB calls encode() and computes similarity itself, so a reranker cannot
live inside an encoder. It lives one level up instead: MTEB uses any model
that already satisfies SearchProtocol as-is, so a SearchEncoderWrapper
subclass passes straight through and can reorder results after the
embedding search.
"""
from __future__ import annotations

import hashlib
import json
import locale
import math
import os
import sys
from pathlib import Path
from typing import Callable, Sequence

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta
from mteb.models.search_wrappers import SearchEncoderWrapper
from mteb.types import PromptType

from . import execute
from .bounded_io import CANDIDATE_OUTPUT_LIMITS
from .cache import DEFAULT_IDENTITY
from .ranking import passers_first, similarity_order
from .config import ADAPT_DEFAULT, ADAPT_LIMIT, DEFAULT_K, EXEC_TIMEOUT
from .encoder import E5
from .execute import VerificationOutcome, allows_trailing_padding, parse_example, verify


def make_meta(name: str) -> ModelMeta:
    # loader and memory_usage_mb are required in mteb 2.21. A missing meta
    # lets evaluation run and then crashes in the result cache.
    return ModelMeta(
        name=name, revision=DEFAULT_IDENTITY.model_revision, release_date="2026-09-24",
        languages=["eng-Latn"], loader=None, memory_usage_mb=418,
        n_parameters=110_000_000, max_tokens=512, embed_dim=768,
        license="mit", open_weights=True, public_training_code=None,
        public_training_data=None, framework=["Sentence Transformers"],
        similarity_fn_name="cosine", use_instructions=True,
        training_datasets=None,
    )


class E5Encoder(AbsEncoder):
    def __init__(self, e5: E5, name: str):
        self.e5 = e5
        self.model = e5.model
        self.mteb_model_meta = make_meta(name)

    def encode(self, inputs, *, task_metadata, hf_split, hf_subset,
               prompt_type=None, **kwargs):
        texts = [t for batch in inputs for t in batch["text"]]
        if prompt_type == PromptType.query:
            emb, n = self.e5.encode_queries(texts)
        else:
            emb, n = self.e5.encode_docs(texts)
        self.e5.save()
        print(f"  {len(texts)} texts, {n} encoded, {len(texts) - n} from cache")
        return emb


CHECKPOINT_SCHEMA = 2


def _digest(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


class IncompleteEvaluationError(RuntimeError):
    """At least one query has missing candidate observations."""


class FatalVerificationError(execute.VerificationInfrastructureError):
    """Preserve observed counts when a runner cannot finish a batch safely."""

    def __init__(self, qid: str, audit: dict):
        super().__init__(f"Verification stopped during query {qid}")
        self.audit = audit


def verification_report(status: str, reason: str, ids: Sequence[str] = (),
                        outcomes: Sequence[VerificationOutcome] = (), *, reused: bool = False) -> dict:
    return {
        "status": status,
        "reason": reason,
        "attempted": 0 if reused else len(ids),
        "reused": len(ids) if reused else 0,
        "attempted_ids": list(ids),
        "outcomes": [result.value for result in outcomes],
        "counts": {result.value: outcomes.count(result) for result in VerificationOutcome},
    }


class VerificationSession:
    """Run a fixed or adaptive policy against supplied, complete similarity scores.

    Checkpoints store complete PASS/FAIL waves only. A timeout is a measured
    nonpass within this run. A new run retries the entire affected query.
    """

    def __init__(self, checkpoint: Path, documents: dict[str, str], *, protocol_id: str,
                 k: int = DEFAULT_K, adapt: bool = False, workers: int | None = None,
                 timeout: float = EXEC_TIMEOUT, verifier: Callable | None = None):
        self.workers = (os.cpu_count() or 2) if workers is None else workers
        if type(k) is not int or k < 1 or (adapt and k != DEFAULT_K):
            raise ValueError("Use positive verification depth, with K50 for ADAPT")
        if type(self.workers) is not int or self.workers < 1 or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Use positive workers and a finite positive timeout")
        if not isinstance(protocol_id, str) or not protocol_id:
            raise ValueError("A verification protocol identity is required")
        self.checkpoint = Path(checkpoint)
        self.documents = documents
        self.k, self.adapt, self.timeout = k, adapt, timeout
        self.verifier = verify if verifier is None else verifier
        runner = Path(execute.__file__)
        sources = [runner, Path(__file__), runner.with_name("bounded_io.py")]
        if os.name == "nt":
            sources.append(runner.with_name("_windows_job.py"))
        self.settings_key = _digest({
            "schema": CHECKPOINT_SCHEMA, "protocol": protocol_id,
            "policy": "adaptive" if adapt else "fixed", "depth": k, "timeout": timeout,
            "workers": self.workers, "platform": sys.platform, "python": sys.version,
            "output_limits": [CANDIDATE_OUTPUT_LIMITS.stdout, CANDIDATE_OUTPUT_LIMITS.stderr],
            "executable": sys.executable, "encoding": locale.getpreferredencoding(False),
            "utf8_mode": sys.flags.utf8_mode, "environment": _digest(dict(os.environ)),
            "source": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        })
        self.saved: dict[str, dict] = {}
        if self.checkpoint.exists():
            with self.checkpoint.open("rb") as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                    except (UnicodeError, ValueError):
                        continue
                    if (isinstance(row, dict) and row.get("schema") == CHECKPOINT_SCHEMA
                            and isinstance(row.get("verification_key"), str)):
                        self.saved[row["verification_key"]] = row

    def _resume(self, key: str, qid: str, candidates: list[str]) -> list[VerificationOutcome] | None:
        row = self.saved.get(key)
        if row is None or row.get("qid") != qid:
            return None
        ids, values = row.get("attempted_ids"), row.get("outcomes")
        if not isinstance(ids, list) or not isinstance(values, list) or len(ids) != len(values):
            return None
        if not ids or ids != candidates[:len(ids)] or len(ids) > len(candidates):
            return None
        if any(v not in ("PASS", "FAIL") for v in values):
            return None
        passers = [did for did, outcome in zip(ids, values) if outcome == "PASS"]
        if passers != row.get("passer_ids") or row.get("receipt") != _digest((key, ids, values)):
            return None
        required = self.k if self.adapt and "PASS" in values[:self.k] else len(candidates)
        if len(ids) != min(required, len(candidates)):
            return None
        return [VerificationOutcome(v) for v in values]

    def _save(self, key: str, qid: str, ids: list[str], outcomes: list[VerificationOutcome]) -> None:
        values = [result.value for result in outcomes]
        row = {
            "schema": CHECKPOINT_SCHEMA, "verification_key": key, "qid": qid,
            "attempted_ids": ids, "outcomes": values,
            "passer_ids": [did for did, result in zip(ids, outcomes) if result is VerificationOutcome.PASS],
            "receipt": _digest((key, ids, values)),
        }
        self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with self.checkpoint.open("a", encoding="utf-8") as stream:
            # A partial previous line must not consume a newly completed record.
            stream.write("\n" + json.dumps(row) + "\n")
        self.saved[key] = row

    def rerank(self, qid: str, query: str, hits: dict[str, float], *,
               tie_keys: dict[str, tuple[str, str]] | None = None) -> tuple[list[str], dict]:
        ordered = similarity_order(hits, tie_keys=tie_keys)
        example = parse_example(query)
        if example is None or not ordered:
            reason = "no_supported_example" if example is None else "empty_pool"
            return ordered, verification_report("skipped", reason)

        padding = allows_trailing_padding(query)
        candidates = ordered[:ADAPT_LIMIT if self.adapt else self.k]
        key = _digest((self.settings_key, qid, example, padding,
                       [(did, self.documents[did]) for did in candidates]))
        outcomes = self._resume(key, qid, candidates)
        reused = outcomes is not None
        if outcomes is None:
            outcomes = []
            for wave in (candidates[:self.k], candidates[self.k:]):
                if not wave:
                    continue
                try:
                    observed = self.verifier([self.documents[d] for d in wave], example, self.timeout,
                                             workers=self.workers, allow_trailing_padding=padding, detailed=True)
                    if len(observed) != len(wave) or not all(isinstance(v, VerificationOutcome) for v in observed):
                        raise execute.VerificationInfrastructureError("Incomplete or invalid verifier response")
                except execute.VerificationInfrastructureError as exc:
                    audit = verification_report("fatal", "runner_failure", candidates[:len(outcomes)], outcomes)
                    audit["unresolved_batch_ids"] = wave
                    raise FatalVerificationError(qid, audit) from exc
                outcomes.extend(observed)
                if VerificationOutcome.INFRASTRUCTURE_ERROR in observed:
                    return ordered, verification_report("incomplete", "infrastructure_error",
                                           candidates[:len(outcomes)], outcomes)
                if VerificationOutcome.PASS in observed:
                    break
            if all(result in (VerificationOutcome.PASS, VerificationOutcome.FAIL) for result in outcomes):
                self._save(key, qid, candidates[:len(outcomes)], outcomes)
        attempted = candidates[:len(outcomes)]
        passed = {did for did, result in zip(attempted, outcomes) if result is VerificationOutcome.PASS}
        return passers_first(ordered, passed), verification_report("complete", "verified", attempted, outcomes, reused=reused)


class LiveExecReranker(SearchEncoderWrapper):
    """MTEB adapter. A partial verification run cannot produce a benchmark score."""

    def __init__(self, model, checkpoint: Path, k: int = DEFAULT_K, timeout: float = EXEC_TIMEOUT,
                 *, adapt: bool = ADAPT_DEFAULT, workers: int | None = None, protocol_id: str = "mteb-local"):
        super().__init__(model)
        self.checkpoint = Path(checkpoint)
        if k < 1 or (adapt and k != DEFAULT_K):
            raise ValueError("Use positive verification depth, with K50 for ADAPT")
        if adapt:
            self.checkpoint = self.checkpoint.with_name(f"{self.checkpoint.stem}.adapt{self.checkpoint.suffix}")
        self.k, self.timeout, self.adapt = k, timeout, adapt
        self.workers, self.protocol_id = workers, protocol_id
        self.doc_text: dict[str, str] = {}
        self.query_reports: dict[str, dict] = {}

    def index(self, corpus, **kw):
        self.doc_text = dict(zip(corpus["id"], corpus["text"], strict=True))
        if len(self.doc_text) != len(corpus["id"]):
            raise ValueError("Duplicate corpus document ID")
        return super().index(corpus, **kw)

    def search(self, queries, *, top_k: int | None = None, **kw):
        qtext = dict(zip(queries["id"], queries["text"], strict=True))
        if len(qtext) != len(queries["id"]):
            raise ValueError("Duplicate query ID")
        self.query_reports = {}
        if top_k == 0 or not self.doc_text:
            self.query_reports = {qid: verification_report("skipped", "empty_pool") for qid in qtext}
            return {qid: {} for qid in qtext}
        if top_k is not None and top_k < 0:
            raise ValueError("top_k must be nonnegative")
        # Request every similarity before resolving ties at the verification cutoff.
        hits_by_query = super().search(queries, top_k=len(self.doc_text), **kw)
        session = VerificationSession(self.checkpoint, self.doc_text, k=self.k, adapt=self.adapt,
                                      workers=self.workers, timeout=self.timeout, protocol_id=self.protocol_id)
        results = {}
        for qid, text in qtext.items():
            try:
                ranked, audit = session.rerank(qid, text, hits_by_query[qid])
            except FatalVerificationError as exc:
                self.query_reports[qid] = exc.audit
                raise
            self.query_reports[qid] = audit
            # MTEB breaks numeric ties independently. Unique scores preserve the decided order.
            results[qid] = {did: float(-rank) for rank, did in enumerate(ranked[:top_k])}
        if any(row["status"] == "incomplete" for row in self.query_reports.values()):
            raise IncompleteEvaluationError("Incomplete candidate verification; aggregate evaluation withheld")
        return results
