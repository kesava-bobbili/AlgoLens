#!/usr/bin/env python3
"""Reproducible RAG retrieval evaluation pipeline for AlgoLens.

Compares four retrievers over the exact same multi-format corpus, chunker
(`RAGService._split_text`), evaluation queries, and `fetch_k` candidate pool:
  1. `onnx-minilm-l6-v2`  — AlgoLens local dense neural embedder (ChromaDB cosine)
  2. `lexical-hash-384`   — AlgoLens deterministic blake2b hash fallback (ChromaDB cosine)
  3. `bm25-lexical`       — Standard Okapi BM25 lexical baseline (independent of ChromaDB)
  4. `hybrid-rrf`         — Offline research candidate ONLY (NOT wired into production):
                            Reciprocal Rank Fusion over `onnx-minilm-l6-v2` + `bm25-lexical`

Methodology:
  - Answerable categories (`direct_lookup`, `paraphrase`, `multi_doc`,
    `difficult_terminology`, `ambiguous`, `architecture`) are scored on
    document-level Recall@1, Recall@5, Hit@1, Hit@5, MRR@5, AllFound@5, and
    chunk-level Hit@5 / MRR@5.
  - `unanswerable` queries are STRICTLY EXCLUDED from Recall@k / MRR@k / Hit@k
    denominators and evaluated separately via max-score distributions,
    threshold rejection rate (production cosine threshold 0.05 + sweep), and
    scale-invariant AUROC separating answerable vs unanswerable max scores.
  - `expected_answer_criteria` and `relevant_docs` are strictly withheld from
    retrieval inputs.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.rag_service import RAGService  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = EVAL_DIR / "config.json"
DEFAULT_DATASET = EVAL_DIR / "eval_dataset.json"
DEFAULT_RESULTS_DIR = EVAL_DIR / "results"

ALLOWED_QUERY_TYPES = frozenset(
    {
        "direct_lookup",
        "paraphrase",
        "multi_doc",
        "difficult_terminology",
        "ambiguous",
        "architecture",
        "unanswerable",
        # Legacy aliases kept only for minimal unit-test fixtures
        "lexical",
        "semantic",
        "general",
    }
)
COSINE_RETRIEVERS = frozenset({"onnx-minilm-l6-v2", "lexical-hash-384"})
PRODUCTION_COSINE_THRESHOLD = 0.05


def _bm25_tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    """Pure-Python Okapi BM25 lexical baseline over pre-chunked passages."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not chunks:
            raise ValueError("Cannot initialize BM25Retriever with zero chunks.")
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self._doc_tokens: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for chunk in chunks:
            tokens = _bm25_tokenize(chunk["text"])
            counts = Counter(tokens)
            self._doc_tokens.append(counts)
            self._doc_lens.append(len(tokens))
            for tok in counts:
                df[tok] += 1

        n_docs = len(chunks)
        self._avgdl = (sum(self._doc_lens) / n_docs) if n_docs else 1.0
        self._idf = {
            tok: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        q_tokens = _bm25_tokenize(query)
        scores: list[tuple[float, int]] = []
        for idx, counts in enumerate(self._doc_tokens):
            dl = self._doc_lens[idx]
            score = 0.0
            for tok in q_tokens:
                tf = counts.get(tok, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(tok, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                score += idf * (tf * (self.k1 + 1.0)) / denom
            scores.append((score, idx))

        # Deterministic tie-break by chunk index
        scores.sort(key=lambda item: (-item[0], item[1]))
        results: list[dict[str, Any]] = []
        for score, idx in scores[:top_k]:
            chunk = self.chunks[idx]
            results.append(
                {
                    "filename": chunk["filename"],
                    "chunk_index": chunk["chunk_index"],
                    "score": round(score, 4),
                    "text": chunk["text"],
                }
            )
        return results


class HybridRRFRetriever:
    """Offline research candidate fusing dense MiniLM + BM25 via Reciprocal Rank Fusion.

    NOT wired into AlgoLens production RAGService.
    Score = sum(1 / (rrf_k + rank)) across candidate lists (1-indexed ranks).
    """

    def __init__(
        self,
        dense_fn: Callable[[str, int], list[dict[str, Any]]],
        bm25: BM25Retriever,
        rrf_k: int = 60,
        candidate_k: int = 25,
    ) -> None:
        self._dense_fn = dense_fn
        self._bm25 = bm25
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        cand_k = max(top_k, self.candidate_k)
        dense_hits = self._dense_fn(query, cand_k)
        bm25_hits = self._bm25.retrieve(query, top_k=cand_k)

        fused: dict[tuple[str, int], dict[str, Any]] = {}
        for hit_list in (dense_hits, bm25_hits):
            for rank, hit in enumerate(hit_list, start=1):
                key = (hit["filename"], int(hit["chunk_index"]))
                entry = fused.get(key)
                contrib = 1.0 / (self.rrf_k + rank)
                if entry is None:
                    fused[key] = {
                        "filename": hit["filename"],
                        "chunk_index": int(hit["chunk_index"]),
                        "score": contrib,
                        "text": hit["text"],
                    }
                else:
                    entry["score"] += contrib

        ordered = sorted(
            fused.values(),
            key=lambda item: (-item["score"], item["filename"], item["chunk_index"]),
        )
        out: list[dict[str, Any]] = []
        for item in ordered[:top_k]:
            out.append({**item, "score": round(item["score"], 6)})
        return out


def load_and_chunk_corpus(corpus_dir: Path) -> list[dict[str, Any]]:
    """Extract and chunk every file in corpus_dir using AlgoLens's RAGService."""
    if not corpus_dir.exists() or not corpus_dir.is_dir():
        raise FileNotFoundError(f"Corpus directory does not exist: {corpus_dir}")

    service = RAGService()
    chunks: list[dict[str, Any]] = []
    files = [
        path for path in sorted(corpus_dir.iterdir())
        if path.is_file() and not path.name.startswith(".")
    ]
    if not files:
        raise ValueError(f"Corpus directory is empty: {corpus_dir}")

    for path in files:
        raw_text = service._extract_text(path.name, path.read_bytes())
        clean_text = service._normalize_text(raw_text)
        if not clean_text:
            raise ValueError(f"Corpus document produced zero extractable text: {path.name}")
        doc_chunks = service._split_text(clean_text)
        if not doc_chunks:
            raise ValueError(f"Corpus document produced zero chunks: {path.name}")
        for idx, text in enumerate(doc_chunks):
            if not text.strip():
                raise ValueError(f"Empty chunk encountered in {path.name}:{idx}")
            chunks.append(
                {
                    "id": f"{path.name}:{idx}",
                    "filename": path.name,
                    "file_type": path.suffix.lower().lstrip(".") or "text",
                    "chunk_index": idx,
                    "text": text,
                }
            )
    if not chunks:
        raise ValueError(f"Zero chunks generated from corpus: {corpus_dir}")
    return chunks


def validate_dataset(dataset: list[dict[str, Any]], valid_docs: set[str]) -> None:
    """Validate schema, doc ID integrity, uniqueness, category rules, and non-leakage."""
    if not isinstance(dataset, list) or not dataset:
        raise ValueError("Evaluation dataset must be a non-empty list.")
    if not valid_docs:
        raise ValueError("valid_docs set cannot be empty.")

    doc_stems = {Path(doc).stem.lower() for doc in valid_docs if len(Path(doc).stem) >= 6}
    seen_ids: set[str] = set()
    seen_questions: set[str] = set()

    for row in dataset:
        if not isinstance(row, dict):
            raise ValueError(f"Each dataset row must be a JSON object, got {type(row).__name__}.")
        qid = row.get("id")
        if not qid or not isinstance(qid, str) or qid in seen_ids:
            raise ValueError(f"Duplicate or missing question id: {qid!r}")
        seen_ids.add(qid)

        question = row.get("question", "")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Empty question for {qid}")
        norm_q = re.sub(r"\s+", " ", question.strip().lower())
        if norm_q in seen_questions:
            raise ValueError(f"Duplicate question text detected for {qid}: {question!r}")
        seen_questions.add(norm_q)

        qtype = row.get("query_type", "general")
        if qtype not in ALLOWED_QUERY_TYPES:
            raise ValueError(f"Invalid query_type {qtype!r} for {qid}")

        answerable = row.get("answerable", qtype != "unanswerable")
        if not isinstance(answerable, bool):
            raise ValueError(f"'answerable' must be a boolean for {qid}")
        if qtype == "unanswerable" and answerable:
            raise ValueError(f"unanswerable item {qid} must have answerable=false")
        if qtype != "unanswerable" and not answerable:
            raise ValueError(f"Non-unanswerable item {qid} has answerable=false (use query_type='unanswerable')")

        rel_docs = row.get("relevant_docs")
        if not isinstance(rel_docs, list):
            raise ValueError(f"relevant_docs must be a list for {qid}")

        if not answerable:
            if rel_docs:
                raise ValueError(f"Unanswerable item {qid} must have empty relevant_docs, got {rel_docs}")
            continue

        if not rel_docs:
            raise ValueError(f"Missing relevant_docs for {qid}")
        if len(rel_docs) != len(set(rel_docs)):
            raise ValueError(f"Duplicate entries in relevant_docs for {qid}: {rel_docs}")
        unknown = [d for d in rel_docs if d not in valid_docs]
        if unknown:
            raise ValueError(f"Unknown document IDs in {qid}: {unknown}")
        if qtype in ("multi_doc", "ambiguous") and len(rel_docs) < 2:
            raise ValueError(f"Category {qtype!r} requires >= 2 relevant_docs for {qid}, got {rel_docs}")

        # Guard against accidentally copying expected answer text verbatim into the query
        criteria = str(row.get("expected_answer_criteria", "")).strip().lower()
        if len(criteria) >= 20 and criteria in norm_q:
            raise ValueError(
                f"Potential answer leakage detected in {qid}: expected_answer_criteria appears verbatim in question."
            )
        # Guard against leaking exact filename stems into the question
        for stem in doc_stems:
            if stem in norm_q:
                raise ValueError(
                    f"Potential source filename leakage detected in {qid}: stem {stem!r} appears in question."
                )


def dedupe_ranked_docs(results: list[dict[str, Any]], k: int) -> list[str]:
    seen: set[str] = set()
    ranked: list[str] = []
    for item in results:
        doc = item["filename"]
        if doc not in seen:
            seen.add(doc)
            ranked.append(doc)
        if len(ranked) >= k:
            break
    return ranked


def compute_recall_at_k(ranked_docs: list[str], relevant_docs: set[str], k: int) -> float:
    if not relevant_docs:
        return 0.0
    hits = sum(1 for doc in ranked_docs[:k] if doc in relevant_docs)
    return hits / len(relevant_docs)


def compute_mrr_at_k(ranked_items: list[str], relevant_docs: set[str], k: int) -> float:
    for rank, doc in enumerate(ranked_items[:k], start=1):
        if doc in relevant_docs:
            return 1.0 / rank
    return 0.0


def wilson_ci(successes: int, total: int, z: float = 1.96) -> list[float]:
    """Return 95% Wilson score confidence interval [low, high] for a proportion."""
    if total <= 0:
        return [0.0, 0.0]
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def compute_frr_far(
    ans_scores: list[float],
    unans_scores: list[float],
    threshold: float,
) -> dict[str, Any]:
    """Compute False-Rejection Rate (answerable < t) and False-Acceptance Rate (unanswerable >= t)."""
    n_ans = len(ans_scores)
    n_unans = len(unans_scores)
    fr_count = sum(1 for s in ans_scores if s < threshold)
    fa_count = sum(1 for s in unans_scores if s >= threshold)
    frr = (fr_count / n_ans) if n_ans else 0.0
    far = (fa_count / n_unans) if n_unans else 0.0
    rej_count = n_unans - fa_count
    rej_rate = (rej_count / n_unans) if n_unans else 0.0
    return {
        "threshold": round(float(threshold), 4),
        "n_answerable": n_ans,
        "false_reject_count": fr_count,
        "frr": round(frr, 4),
        "frr_wilson_95ci": wilson_ci(fr_count, n_ans),
        "n_unanswerable": n_unans,
        "false_accept_count": fa_count,
        "far": round(far, 4),
        "far_wilson_95ci": wilson_ci(fa_count, n_unans),
        "unanswerable_rejection_count": rej_count,
        "unanswerable_rejection_rate": round(rej_rate, 4),
    }


def select_cosine_threshold(
    ans_scores: list[float],
    unans_scores: list[float],
    max_frr: float = 0.0,
    grid_min: float = 0.05,
    grid_max: float = 0.90,
    grid_step: float = 0.01,
) -> dict[str, Any]:
    """Select cosine threshold on dev scores ONLY minimizing FAR subject to FRR <= max_frr.

    Ties are broken conservatively toward the lowest threshold achieving the minimum FAR
    to preserve safety margin against false rejections on unseen answerable queries.
    """
    if not ans_scores or not unans_scores:
        raise ValueError("select_cosine_threshold requires non-empty answerable and unanswerable scores.")
    if not (0.0 <= max_frr <= 1.0):
        raise ValueError(f"max_frr must be in [0, 1], got {max_frr}")

    best: tuple[float, float, dict[str, Any]] | None = None
    start = int(round(grid_min * 100))
    end = int(round(grid_max * 100))
    step_int = max(1, int(round(grid_step * 100)))
    for tick in range(start, end + 1, step_int):
        t = round(tick / 100.0, 2)
        stats = compute_frr_far(ans_scores, unans_scores, t)
        if stats["frr"] <= max_frr:
            cand = (stats["far"], t, stats)
            if best is None or cand[0] < best[0] or (cand[0] == best[0] and cand[1] < best[1]):
                best = cand
    if best is None:
        return compute_frr_far(ans_scores, unans_scores, grid_min)
    return best[2]


def validate_disjoint_splits(
    dev_rows: list[dict[str, Any]],
    holdout_rows: list[dict[str, Any]],
) -> None:
    """Assert zero ID or normalized-question overlap between dev and holdout splits."""
    dev_ids = {r["id"] for r in dev_rows}
    hold_ids = {r["id"] for r in holdout_rows}
    dup_ids = dev_ids & hold_ids
    if dup_ids:
        raise ValueError(f"Overlapping IDs between dev and holdout splits: {sorted(dup_ids)}")

    def _norm(q: str) -> str:
        return re.sub(r"\s+", " ", q.strip().lower())

    dev_qs = {_norm(r["question"]) for r in dev_rows}
    hold_qs = {_norm(r["question"]) for r in holdout_rows}
    dup_qs = dev_qs & hold_qs
    if dup_qs:
        raise ValueError(f"Overlapping question text between dev and holdout splits: {sorted(dup_qs)}")


def compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    """Compute exact Mann-Whitney AUROC (tie=0.5) separating answerable (pos) vs unanswerable (neg)."""
    if not pos_scores or not neg_scores:
        return None
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos_scores) * len(neg_scores)), 4)


def _score_summary(scores: list[float]) -> dict[str, float]:
    if not scores:
        return {}
    s = sorted(scores)
    p95_idx = min(len(s) - 1, int(0.95 * len(s)))
    return {
        "count": len(s),
        "min": round(s[0], 4),
        "p50": round(statistics.median(s), 4),
        "mean": round(sum(s) / len(s), 4),
        "p95": round(s[p95_idx], 4),
        "max": round(s[-1], 4),
    }


def _validate_hits(
    hits: list[dict[str, Any]],
    retriever_name: str,
    qid: str,
    valid_docs: set[str],
    rrf_k: int,
) -> None:
    for h in hits:
        score = h.get("score")
        if not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(score):
            raise ValueError(f"Non-finite or invalid score from {retriever_name} on {qid}: {score!r}")
        if retriever_name in COSINE_RETRIEVERS and not (0.0 <= score <= 1.0):
            raise ValueError(f"Cosine score out of [0, 1] from {retriever_name} on {qid}: {score}")
        if retriever_name == "bm25-lexical" and score < 0.0:
            raise ValueError(f"Negative BM25 score from {retriever_name} on {qid}: {score}")
        if retriever_name == "hybrid-rrf":
            upper = 2.0 / (rrf_k + 1.0) + 1e-6
            if not (0.0 <= score <= upper):
                raise ValueError(f"RRF score out of [0, {upper:.6f}] on {qid}: {score}")
        fname = h.get("filename")
        if fname not in valid_docs:
            raise ValueError(f"Retriever {retriever_name} returned unknown filename {fname!r} on {qid}")


def build_chroma_retriever(
    chunks: list[dict[str, Any]],
    mode: str,
) -> tuple[Callable[[str, int], list[dict[str, Any]]], float]:
    """Build an isolated in-memory ChromaDB retriever using AlgoLens's RAGService."""
    import chromadb

    service = RAGService()
    service._hf_token = ""  # Force offline deterministic evaluation
    client = chromadb.Client()
    collection_name = f"eval_{mode}_{time.time_ns()}"
    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    service._collection = collection

    texts = [c["text"] for c in chunks]
    ids = [c["id"] for c in chunks]
    metas = [
        {"filename": c["filename"], "file_type": c["file_type"], "chunk_index": c["chunk_index"]}
        for c in chunks
    ]

    t0 = time.perf_counter()
    if mode == "onnx-minilm-l6-v2":
        embeddings = service._embed_local(texts)
        if service._embed_mode != "local-minilm":
            raise RuntimeError(
                f"Expected local-minilm ONNX embeddings, got {service.embedding_model_name}"
            )
    elif mode == "lexical-hash-384":
        service._embed_mode = "lexical-hash"
        embeddings = service._embed_lexical(texts)
    else:
        raise ValueError(f"Unsupported Chroma retriever mode: {mode}")

    collection.add(ids=ids, documents=texts, metadatas=metas, embeddings=embeddings)
    index_ms = (time.perf_counter() - t0) * 1000.0

    def _query(question: str, fetch_k: int) -> list[dict[str, Any]]:
        return service.retrieve(question, top_k=min(collection.count(), fetch_k))

    return _query, index_ms


def evaluate_retriever(
    name: str,
    retrieve_fn: Callable[[str, int], list[dict[str, Any]]],
    dataset: list[dict[str, Any]],
    top_k: int,
    index_ms: float,
    valid_docs: set[str],
    fetch_k: int,
    warmup_queries: int = 2,
    cosine_thresholds: list[float] | None = None,
    rrf_k: int = 60,
) -> dict[str, Any]:
    answerable_rows = [r for r in dataset if r.get("answerable", r.get("query_type") != "unanswerable")]
    unanswerable_rows = [r for r in dataset if not r.get("answerable", r.get("query_type") != "unanswerable")]

    # Warm up runtime caches before measuring query latencies (unmeasured)
    for row in answerable_rows[:warmup_queries]:
        retrieve_fn(str(row["question"]), fetch_k)

    per_query: list[dict[str, Any]] = []
    unanswerable_records: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in answerable_rows:
        # Strictly pass ONLY the question string (never expected_answer_criteria or relevant_docs)
        question_text = str(row["question"])
        relevant = set(row["relevant_docs"])
        qtype = row.get("query_type", "general")

        t0 = time.perf_counter()
        raw_hits = retrieve_fn(question_text, fetch_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if elapsed_ms < 0.0:
            raise ValueError(f"Negative latency measured on {row['id']}")
        _validate_hits(raw_hits, name, row["id"], valid_docs, rrf_k)
        latencies_ms.append(elapsed_ms)

        chunk_docs = [h["filename"] for h in raw_hits[:top_k]]
        doc_ranked = dedupe_ranked_docs(raw_hits, top_k)

        recall_1 = compute_recall_at_k(doc_ranked, relevant, 1)
        recall_k = compute_recall_at_k(doc_ranked, relevant, top_k)
        hit_1 = 1.0 if any(d in relevant for d in doc_ranked[:1]) else 0.0
        hit_k = 1.0 if any(d in relevant for d in doc_ranked[:top_k]) else 0.0
        all_found_k = 1.0 if relevant.issubset(set(doc_ranked[:top_k])) else 0.0
        doc_mrr = compute_mrr_at_k(doc_ranked, relevant, top_k)
        chunk_mrr = compute_mrr_at_k(chunk_docs, relevant, top_k)
        chunk_hit = 1.0 if any(d in relevant for d in chunk_docs) else 0.0
        max_score = max((h["score"] for h in raw_hits[:top_k]), default=0.0)

        rec = {
            "id": row["id"],
            "query_type": qtype,
            "question": question_text,
            "relevant_docs": sorted(relevant),
            "top_docs": doc_ranked,
            "max_score": round(max_score, 6),
            "top_chunks": [
                {"filename": h["filename"], "chunk_index": h["chunk_index"], "score": h["score"]}
                for h in raw_hits[:top_k]
            ],
            "recall_at_1": round(recall_1, 4),
            f"recall_at_{top_k}": round(recall_k, 4),
            "hit_at_1": hit_1,
            f"hit_at_{top_k}": hit_k,
            f"all_found_at_{top_k}": all_found_k,
            f"doc_mrr_at_{top_k}": round(doc_mrr, 4),
            f"chunk_hit_at_{top_k}": chunk_hit,
            f"chunk_mrr_at_{top_k}": round(chunk_mrr, 4),
            "latency_ms": round(elapsed_ms, 3),
        }
        per_query.append(rec)
        by_type[qtype].append(rec)

    # Assert strict separation: zero unanswerable queries entered Recall@k denominator
    assert all(r["query_type"] != "unanswerable" for r in per_query)

    for row in unanswerable_rows:
        question_text = str(row["question"])
        t0 = time.perf_counter()
        raw_hits = retrieve_fn(question_text, fetch_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _validate_hits(raw_hits, name, row["id"], valid_docs, rrf_k)
        max_score = max((h["score"] for h in raw_hits[:top_k]), default=0.0)
        unanswerable_records.append(
            {
                "id": row["id"],
                "question": question_text,
                "max_score": round(max_score, 6),
                "top_docs": dedupe_ranked_docs(raw_hits, top_k),
                "top_chunks": [
                    {"filename": h["filename"], "chunk_index": h["chunk_index"], "score": h["score"]}
                    for h in raw_hits[:top_k]
                ],
                "latency_ms": round(elapsed_ms, 3),
            }
        )

    def _mean(items: list[dict[str, Any]], key: str) -> float:
        return round(sum(x[key] for x in items) / len(items), 4) if items else 0.0

    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))

    type_breakdown = {}
    for qtype, items in sorted(by_type.items()):
        entry: dict[str, Any] = {
            "count": len(items),
            "recall_at_1": _mean(items, "recall_at_1"),
            f"recall_at_{top_k}": _mean(items, f"recall_at_{top_k}"),
            "hit_at_1": _mean(items, "hit_at_1"),
            f"hit_at_{top_k}": _mean(items, f"hit_at_{top_k}"),
            f"all_found_at_{top_k}": _mean(items, f"all_found_at_{top_k}"),
            f"doc_mrr_at_{top_k}": _mean(items, f"doc_mrr_at_{top_k}"),
            f"chunk_mrr_at_{top_k}": _mean(items, f"chunk_mrr_at_{top_k}"),
        }
        if qtype == "multi_doc":
            entry["recall_at_1_ceiling"] = round(
                sum(1.0 / len(x["relevant_docs"]) for x in items) / len(items), 4
            )
        type_breakdown[qtype] = entry

    # Unanswerable evaluation (strictly separate from retrieval metrics)
    ans_max_scores = [r["max_score"] for r in per_query]
    unans_max_scores = [r["max_score"] for r in unanswerable_records]
    auroc = compute_auroc(ans_max_scores, unans_max_scores)
    thresholds = cosine_thresholds or [PRODUCTION_COSINE_THRESHOLD, 0.15, 0.25, 0.35, 0.50]

    unanswerable_eval: dict[str, Any] = {
        "count": len(unanswerable_records),
        "score_scale": (
            "cosine [0,1]"
            if name in COSINE_RETRIEVERS
            else ("okapi_bm25 [0,inf)" if name == "bm25-lexical" else f"rrf [0,{2/(rrf_k+1):.4f}]")
        ),
        "answerable_max_score_dist": _score_summary(ans_max_scores),
        "unanswerable_max_score_dist": _score_summary(unans_max_scores),
        "auroc_answerable_vs_unanswerable": auroc,
        "per_query": unanswerable_records,
    }
    if unanswerable_records:
        if name in COSINE_RETRIEVERS:
            unanswerable_eval["prod_threshold_0.05_rejection_rate"] = round(
                sum(1 for s in unans_max_scores if s < PRODUCTION_COSINE_THRESHOLD) / len(unans_max_scores), 4
            )
            unanswerable_eval["prod_threshold_0.05_false_reject_rate"] = round(
                sum(1 for s in ans_max_scores if s < PRODUCTION_COSINE_THRESHOLD) / len(ans_max_scores), 4
            )
            unanswerable_eval["threshold_sweep"] = [
                {
                    "threshold": th,
                    "unanswerable_rejection_rate": round(
                        sum(1 for s in unans_max_scores if s < th) / len(unans_max_scores), 4
                    ),
                    "answerable_false_reject_rate": round(
                        sum(1 for s in ans_max_scores if s < th) / len(ans_max_scores), 4
                    ),
                }
                for th in thresholds
            ]
        elif name == "bm25-lexical":
            unanswerable_eval["zero_score_rejection_rate"] = round(
                sum(1 for s in unans_max_scores if s == 0.0) / len(unans_max_scores), 4
            )
            unanswerable_eval["note"] = (
                "Raw Okapi BM25 scores are unbounded; AlgoLens's 0.05 cosine threshold is not directly comparable."
            )
        else:
            unanswerable_eval["note"] = (
                "RRF scores are rank-based in [0, 2/(rrf_k+1)]; always nonzero whenever candidate pools are non-empty, "
                "so threshold gating must use the underlying cosine/BM25 score."
            )

    return {
        "retriever": name,
        "is_production_path": name in ("onnx-minilm-l6-v2", "lexical-hash-384"),
        "num_answerable_queries": len(answerable_rows),
        "num_unanswerable_queries": len(unanswerable_rows),
        "fetch_k": fetch_k,
        "timing": {
            "method": "time.perf_counter() single timed pass over answerable queries after warmup",
            "warmup_queries": min(warmup_queries, len(answerable_rows)),
            "sample_count": len(latencies_ms),
        },
        "index_ms": round(index_ms, 2),
        "query_latency_p50_ms": round(statistics.median(sorted_lat), 3) if sorted_lat else 0.0,
        "query_latency_p95_ms": round(sorted_lat[p95_idx], 3) if sorted_lat else 0.0,
        "metrics": {
            "recall_at_1": _mean(per_query, "recall_at_1"),
            f"recall_at_{top_k}": _mean(per_query, f"recall_at_{top_k}"),
            "hit_at_1": _mean(per_query, "hit_at_1"),
            f"hit_at_{top_k}": _mean(per_query, f"hit_at_{top_k}"),
            f"all_found_at_{top_k}": _mean(per_query, f"all_found_at_{top_k}"),
            f"doc_mrr_at_{top_k}": _mean(per_query, f"doc_mrr_at_{top_k}"),
            f"chunk_hit_at_{top_k}": _mean(per_query, f"chunk_hit_at_{top_k}"),
            f"chunk_mrr_at_{top_k}": _mean(per_query, f"chunk_mrr_at_{top_k}"),
        },
        "by_query_type": type_breakdown,
        "unanswerable_eval": unanswerable_eval,
        "per_query": per_query,
    }


def render_markdown_summary(payload: dict[str, Any]) -> str:
    k = payload["config"]["top_k"]
    lines = [
        "# AlgoLens RAG Retrieval Evaluation Summary",
        "",
        f"- **Dataset:** `{payload['dataset_path']}` ({payload['num_answerable_queries']} answerable + {payload['num_unanswerable_queries']} unanswerable = {payload['num_queries']} total)",
        f"- **Corpus:** `{payload['corpus_dir']}` ({payload['num_documents']} docs -> {payload['num_chunks']} chunks via `RecursiveCharacterTextSplitter({payload['config']['chunk_size']}, {payload['config']['chunk_overlap']})`)",
        f"- **Formats:** {', '.join(f'`{ext}` ({cnt})' for ext, cnt in sorted(payload['corpus_formats'].items()))}",
        f"- **Top-K / Fetch-K:** `top_k={k}`, `fetch_k={payload['fetch_k']}` (document-level metrics deduplicate chunk hits by filename before cutoff)",
        f"- **Unanswerable separation:** All `{payload['num_unanswerable_queries']}` unanswerable queries are **excluded** from Recall@k / Hit@k / MRR@k denominators.",
        "",
        "## Overall Retrieval Comparison (Answerable Queries Only)",
        "",
        f"| Retriever | Status | Recall@1 | Recall@{k} | Hit@{k} | Doc MRR@{k} | Chunk MRR@{k} | Index (ms) | Query p50 (ms) | Query p95 (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for res in payload["results"]:
        m = res["metrics"]
        status = "prod" if res["is_production_path"] else ("baseline" if res["retriever"] == "bm25-lexical" else "research*")
        lines.append(
            f"| `{res['retriever']}` | {status} | {m['recall_at_1']:.4f} | {m[f'recall_at_{k}']:.4f} | "
            f"{m[f'hit_at_{k}']:.4f} | {m[f'doc_mrr_at_{k}']:.4f} | {m[f'chunk_mrr_at_{k}']:.4f} | "
            f"{res['index_ms']:.1f} | {res['query_latency_p50_ms']:.2f} | {res['query_latency_p95_ms']:.2f} |"
        )
    lines.append("")
    lines.append(
        "> *`hybrid-rrf` (`rrf_k=60`, fusing `onnx-minilm-l6-v2` + `bm25-lexical`) is an **offline research candidate only** and is NOT wired into AlgoLens production `RAGService`. "
        "Timing uses `time.perf_counter()` over a single pass of answerable queries after 2 unmeasured warmup queries.*"
    )

    lines.extend(["", "## Per-Category Breakdown", ""])
    lines.append(f"| Retriever | Category | Count | Recall@1 | Recall@{k} | Hit@{k} | AllFound@{k} | Doc MRR@{k} |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for res in payload["results"]:
        for qtype, stats in res["by_query_type"].items():
            lines.append(
                f"| `{res['retriever']}` | `{qtype}` | {stats['count']} | "
                f"{stats['recall_at_1']:.4f} | {stats[f'recall_at_{k}']:.4f} | "
                f"{stats[f'hit_at_{k}']:.4f} | {stats[f'all_found_at_{k}']:.4f} | {stats[f'doc_mrr_at_{k}']:.4f} |"
            )

    lines.extend(["", "## Unanswerable Queries (Evaluated Separately)", ""])
    lines.append("| Retriever | Score Scale | Ans p50/max | Unans p50/max | Reject @0.05 (or 0.0) | False-Reject @0.05 | AUROC |")
    lines.append("| --- | --- | --- | --- | ---: | ---: | ---: |")
    for res in payload["results"]:
        ue = res["unanswerable_eval"]
        if not ue["count"]:
            continue
        ad = ue["answerable_max_score_dist"]
        ud = ue["unanswerable_max_score_dist"]
        if "prod_threshold_0.05_rejection_rate" in ue:
            rej = f"{ue['prod_threshold_0.05_rejection_rate']:.2%}"
            frej = f"{ue['prod_threshold_0.05_false_reject_rate']:.2%}"
        elif "zero_score_rejection_rate" in ue:
            rej = f"{ue['zero_score_rejection_rate']:.2%} (score==0)"
            frej = "n/a"
        else:
            rej = "n/a (rank)"
            frej = "n/a"
        auroc_str = f"{ue['auroc_answerable_vs_unanswerable']:.4f}" if ue["auroc_answerable_vs_unanswerable"] is not None else "n/a"
        lines.append(
            f"| `{res['retriever']}` | {ue['score_scale']} | {ad['p50']:.3f}/{ad['max']:.3f} | "
            f"{ud['p50']:.3f}/{ud['max']:.3f} | {rej} | {frej} | {auroc_str} |"
        )

    lines.extend(
        [
            "",
            "## Cosine Threshold Sensitivity (`onnx-minilm-l6-v2` & `lexical-hash-384`)",
            "",
            "| Retriever | Threshold | Unanswerable Reject Rate | Answerable False-Reject Rate |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for res in payload["results"]:
        for row in res["unanswerable_eval"].get("threshold_sweep", []):
            lines.append(
                f"| `{res['retriever']}` | {row['threshold']:.2f} | "
                f"{row['unanswerable_rejection_rate']:.2%} | {row['answerable_false_reject_rate']:.2%} |"
            )

    lines.extend(
        [
            "",
            "## Mode-Aware Cosine Threshold Calibration (Dev vs Frozen Holdout)",
            "",
        ]
    )
    tc = payload.get("threshold_calibration")
    if tc:
        lines.append(
            f"- **Dev (in-sample calibration):** `{tc['dev_path']}` ({tc['dev_counts']['answerable']} ans + {tc['dev_counts']['unanswerable']} unans)"
        )
        lines.append(
            f"- **Holdout (out-of-sample, frozen before tuning):** `{tc['holdout_path']}` ({tc['holdout_counts']['answerable']} ans + {tc['holdout_counts']['unanswerable']} unans)"
        )
        lines.append(
            "- **Selection rule (dev ONLY):** minimize `FAR` subject to `FRR <= max_frr` (tie-break: lowest threshold for safety margin)."
        )
        lines.append("")
        lines.append(
            "| Retriever | Policy | Threshold | Split | FRR (ans < t) | FRR 95% CI | FAR (unans >= t) | FAR 95% CI | Reject Rate |"
        )
        lines.append("| --- | --- | ---: | --- | ---: | --- | ---: | --- | ---: |")
        for ret_name, entry in tc["retrievers"].items():
            for policy_key, policy_label in (
                ("baseline_0.05", "baseline"),
                ("selected_max_frr_0.00", "prod (`max_frr=0`)"),
                ("sensitivity_max_frr_0.05", "sens (`max_frr=0.05`)"),
            ):
                p = entry[policy_key]
                for split_key, split_label in (("dev_in_sample", "dev (in-sample)"), ("holdout", "**holdout (OOS)**")):
                    s = p[split_key]
                    lines.append(
                        f"| `{ret_name}` | {policy_label} | {s['threshold']:.2f} | {split_label} | "
                        f"{s['frr']:.2%} ({s['false_reject_count']}/{s['n_answerable']}) | "
                        f"[{s['frr_wilson_95ci'][0]:.2f}, {s['frr_wilson_95ci'][1]:.2f}] | "
                        f"{s['far']:.2%} ({s['false_accept_count']}/{s['n_unanswerable']}) | "
                        f"[{s['far_wilson_95ci'][0]:.2f}, {s['far_wilson_95ci'][1]:.2f}] | "
                        f"{s['unanswerable_rejection_rate']:.2%} |"
                    )
        lines.append("")
        lines.append(
            "> **Sample-size & near-miss caveat:** Holdout contains 16 answerable and 16 unanswerable queries (8 off-domain + 8 in-domain near-misses); Wilson 95% CIs are wide. "
            "Short-circuit gating cleanly blocks low-score **off-domain** misses, while high-similarity **in-domain near-misses** (e.g., Raft, Paxos, Bloom filter/HyperLogLog formulas) still require the LangGraph LLM relevance grader."
        )
    else:
        lines.append("_No holdout threshold calibration file configured for this run._")

    lines.extend(
        [
            "",
            "## Why BM25 Can Beat Dense MiniLM Here (and Retrieval vs Faithfulness)",
            "",
            "- On a compact 22-doc technical corpus with distinctive jargon (`bisect_left`, `heapq.heapify`, `MAX_STEPS`, `diag1`, `DisjointSetUnion`, `SSTables`), exact-term weighting (BM25 IDF) cleanly separates docs without compressing nuanced technical tokens into a general-purpose 384-dim sentence vector.",
            "- Dense `all-MiniLM-L6-v2` excels when queries use synonyms/paraphrases with zero lexical overlap, and provides calibrated cosine similarity scores in `[0, 1]` that support threshold gating (unlike unbounded BM25 or rank-based RRF).",
            "- **Retrieval metrics != answer faithfulness.** High Recall@5 only means the relevant document appeared in top-5; live Groq LLM grading, citation accuracy, and hallucination resistance are NOT measured here (see `evaluate_answers.py` for offline deterministic citation/fallback checks).",
            "",
            "## Limitations",
            "",
            "- Corpus contains 22 curated DSA/architecture/system-design docs across 6 formats (56 chunks); larger noisy production corpora typically widen the semantic gap.",
            "- `multi_doc` Recall@1 is mathematically bounded by `1 / len(relevant_docs)` (e.g., `0.50` for 2-doc questions).",
            "- Live HuggingFace Inference Router and live Groq API were NOT called offline (`onnx-minilm-l6-v2` uses the cached local ONNX `all-MiniLM-L6-v2` runtime).",
        ]
    )
    return "\n".join(lines) + "\n"


def run_evaluation(
    config_path: Path = DEFAULT_CONFIG,
    dataset_path: Path = DEFAULT_DATASET,
    corpus_dir: Path | None = None,
    out_dir: Path = DEFAULT_RESULTS_DIR,
    retrievers: list[str] | None = None,
    top_k_override: int | None = None,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    corpus_path = corpus_dir or (config_path.parent / config["corpus_dir"])
    top_k = top_k_override or int(config.get("top_k", 5))
    selected = retrievers or list(config["retrievers"])
    warmup_queries = int(config.get("warmup_queries", 2))
    rrf_cfg = config.get("hybrid_rrf", {})
    rrf_k = int(rrf_cfg.get("rrf_k", 60))
    cand_k = int(rrf_cfg.get("candidate_k", 25))
    cosine_thresholds = config.get("threshold_sweep_cosine", [0.05, 0.15, 0.25, 0.35, 0.50])

    chunks = load_and_chunk_corpus(corpus_path)
    valid_docs = {c["filename"] for c in chunks}
    validate_dataset(dataset, valid_docs)

    fetch_k = min(len(chunks), max(top_k * 4, int(config.get("fetch_k_min", 20))))
    corpus_formats: dict[str, int] = dict(
        Counter(Path(doc).suffix.lower() or "text" for doc in valid_docs)
    )

    bm25_instance: BM25Retriever | None = None
    bm25_idx_ms = 0.0
    minilm_fn: Callable[[str, int], list[dict[str, Any]]] | None = None
    minilm_idx_ms = 0.0
    lex_fn: Callable[[str, int], list[dict[str, Any]]] | None = None
    lex_idx_ms = 0.0

    def _get_bm25() -> tuple[BM25Retriever, float]:
        nonlocal bm25_instance, bm25_idx_ms
        if bm25_instance is None:
            t0 = time.perf_counter()
            bm25_instance = BM25Retriever(
                chunks,
                k1=float(config["bm25"]["k1"]),
                b=float(config["bm25"]["b"]),
            )
            bm25_idx_ms = (time.perf_counter() - t0) * 1000.0
        return bm25_instance, bm25_idx_ms

    def _get_minilm() -> tuple[Callable[[str, int], list[dict[str, Any]]], float]:
        nonlocal minilm_fn, minilm_idx_ms
        if minilm_fn is None:
            minilm_fn, minilm_idx_ms = build_chroma_retriever(chunks, "onnx-minilm-l6-v2")
        return minilm_fn, minilm_idx_ms

    def _get_lex() -> tuple[Callable[[str, int], list[dict[str, Any]]], float]:
        nonlocal lex_fn, lex_idx_ms
        if lex_fn is None:
            lex_fn, lex_idx_ms = build_chroma_retriever(chunks, "lexical-hash-384")
        return lex_fn, lex_idx_ms

    results: list[dict[str, Any]] = []
    for name in selected:
        if name == "bm25-lexical":
            bm25, idx_ms = _get_bm25()
            results.append(
                evaluate_retriever(
                    name,
                    lambda q, fk, _b=bm25: _b.retrieve(q, top_k=fk),
                    dataset,
                    top_k,
                    idx_ms,
                    valid_docs,
                    fetch_k,
                    warmup_queries=warmup_queries,
                    cosine_thresholds=cosine_thresholds,
                    rrf_k=rrf_k,
                )
            )
        elif name == "onnx-minilm-l6-v2":
            fn, idx_ms = _get_minilm()
            results.append(
                evaluate_retriever(
                    name,
                    fn,
                    dataset,
                    top_k,
                    idx_ms,
                    valid_docs,
                    fetch_k,
                    warmup_queries=warmup_queries,
                    cosine_thresholds=cosine_thresholds,
                    rrf_k=rrf_k,
                )
            )
        elif name == "lexical-hash-384":
            fn, idx_ms = _get_lex()
            results.append(
                evaluate_retriever(
                    name,
                    fn,
                    dataset,
                    top_k,
                    idx_ms,
                    valid_docs,
                    fetch_k,
                    warmup_queries=warmup_queries,
                    cosine_thresholds=cosine_thresholds,
                    rrf_k=rrf_k,
                )
            )
        elif name == "hybrid-rrf":
            d_fn, d_ms = _get_minilm()
            bm25, b_ms = _get_bm25()
            hybrid = HybridRRFRetriever(d_fn, bm25, rrf_k=rrf_k, candidate_k=cand_k)
            results.append(
                evaluate_retriever(
                    name,
                    lambda q, fk, _h=hybrid: _h.retrieve(q, top_k=fk),
                    dataset,
                    top_k,
                    d_ms + b_ms,
                    valid_docs,
                    fetch_k,
                    warmup_queries=warmup_queries,
                    cosine_thresholds=cosine_thresholds,
                    rrf_k=rrf_k,
                )
            )
        else:
            raise ValueError(f"Unknown retriever: {name}")

    num_answerable = sum(1 for r in dataset if r.get("answerable", r.get("query_type") != "unanswerable"))
    num_unanswerable = len(dataset) - num_answerable

    # Disjoint dev-vs-holdout threshold calibration (cosine retrievers only)
    threshold_calibration: dict[str, Any] | None = None
    holdout_rel = config.get("threshold_holdout_path")
    holdout_file = (config_path.parent / holdout_rel) if holdout_rel else None
    if holdout_file and holdout_file.exists():
        holdout_rows = json.loads(holdout_file.read_text(encoding="utf-8"))
        validate_dataset(holdout_rows, valid_docs)
        validate_disjoint_splits(dataset, holdout_rows)

        sel_cfg = config.get("threshold_selection_rule", {})
        grid_min = float(sel_cfg.get("grid_min", 0.05))
        grid_max = float(sel_cfg.get("grid_max", 0.90))
        grid_step = float(sel_cfg.get("grid_step", 0.01))
        baseline_t = float(config.get("baseline_cosine_threshold", PRODUCTION_COSINE_THRESHOLD))
        dev_by_ret = {r["retriever"]: r for r in results}

        cal_retrievers: dict[str, Any] = {}
        for mode_name in ("onnx-minilm-l6-v2", "lexical-hash-384"):
            if mode_name not in dev_by_ret:
                continue
            dev_res = dev_by_ret[mode_name]
            dev_ans = [q["max_score"] for q in dev_res["per_query"]]
            dev_unans = [u["max_score"] for u in dev_res["unanswerable_eval"]["per_query"]]

            # Score frozen holdout using the SAME retriever instance/space
            if mode_name == "onnx-minilm-l6-v2":
                h_fn, _ = _get_minilm()
            else:
                h_fn, _ = _get_lex()

            h_ans_records: list[dict[str, Any]] = []
            h_unans_records: list[dict[str, Any]] = []
            for hrow in holdout_rows:
                hits = h_fn(str(hrow["question"]), fetch_k)
                _validate_hits(hits, mode_name, hrow["id"], valid_docs, rrf_k)
                ms = round(max((h["score"] for h in hits[:top_k]), default=0.0), 6)
                rec = {
                    "id": hrow["id"],
                    "query_type": hrow["query_type"],
                    "question": hrow["question"],
                    "max_score": ms,
                    "top_doc": hits[0]["filename"] if hits else None,
                }
                if hrow.get("answerable", hrow["query_type"] != "unanswerable"):
                    h_ans_records.append(rec)
                else:
                    h_unans_records.append(rec)

            h_ans = [x["max_score"] for x in h_ans_records]
            h_unans = [x["max_score"] for x in h_unans_records]

            sel_00 = select_cosine_threshold(dev_ans, dev_unans, max_frr=0.0, grid_min=grid_min, grid_max=grid_max, grid_step=grid_step)
            sel_05 = select_cosine_threshold(dev_ans, dev_unans, max_frr=0.05, grid_min=grid_min, grid_max=grid_max, grid_step=grid_step)

            cal_retrievers[mode_name] = {
                "prod_configured_threshold": config.get("mode_cosine_thresholds", {}).get(mode_name, sel_00["threshold"]),
                "holdout_auroc": compute_auroc(h_ans, h_unans),
                "holdout_ans_score_dist": _score_summary(h_ans),
                "holdout_unans_score_dist": _score_summary(h_unans),
                "baseline_0.05": {
                    "dev_in_sample": compute_frr_far(dev_ans, dev_unans, baseline_t),
                    "holdout": compute_frr_far(h_ans, h_unans, baseline_t),
                },
                "selected_max_frr_0.00": {
                    "dev_in_sample": sel_00,
                    "holdout": compute_frr_far(h_ans, h_unans, sel_00["threshold"]),
                },
                "sensitivity_max_frr_0.05": {
                    "dev_in_sample": sel_05,
                    "holdout": compute_frr_far(h_ans, h_unans, sel_05["threshold"]),
                },
                "holdout_per_query": {
                    "answerable": h_ans_records,
                    "unanswerable": h_unans_records,
                },
            }

        h_n_ans = sum(1 for r in holdout_rows if r.get("answerable", r.get("query_type") != "unanswerable"))
        threshold_calibration = {
            "dev_path": str(dataset_path.relative_to(REPO_ROOT)) if dataset_path.is_relative_to(REPO_ROOT) else str(dataset_path),
            "holdout_path": str(holdout_file.relative_to(REPO_ROOT)) if holdout_file.is_relative_to(REPO_ROOT) else str(holdout_file),
            "dev_counts": {"answerable": num_answerable, "unanswerable": num_unanswerable},
            "holdout_counts": {"answerable": h_n_ans, "unanswerable": len(holdout_rows) - h_n_ans},
            "selection_rule": sel_cfg,
            "retrievers": cal_retrievers,
        }

    payload = {
        "dataset_name": config.get("dataset_name"),
        "dataset_path": str(dataset_path.relative_to(REPO_ROOT)) if dataset_path.is_relative_to(REPO_ROOT) else str(dataset_path),
        "corpus_dir": str(corpus_path.relative_to(REPO_ROOT)) if corpus_path.is_relative_to(REPO_ROOT) else str(corpus_path),
        "config": {**config, "top_k": top_k},
        "corpus_formats": corpus_formats,
        "fetch_k": fetch_k,
        "num_documents": len(valid_docs),
        "num_chunks": len(chunks),
        "num_queries": len(dataset),
        "num_answerable_queries": num_answerable,
        "num_unanswerable_queries": num_unanswerable,
        "results": results,
        "threshold_calibration": threshold_calibration,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rag_eval_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    (out_dir / "rag_eval_summary.md").write_text(
        render_markdown_summary(payload), encoding="utf-8"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AlgoLens RAG retrieval.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument(
        "--retrievers",
        nargs="+",
        default=None,
        help="Subset of retrievers: onnx-minilm-l6-v2 lexical-hash-384 bm25-lexical hybrid-rrf",
    )
    args = parser.parse_args()

    payload = run_evaluation(
        config_path=args.config.resolve(),
        dataset_path=args.dataset.resolve(),
        corpus_dir=args.corpus.resolve() if args.corpus else None,
        out_dir=args.out_dir.resolve(),
        retrievers=args.retrievers,
        top_k_override=args.top_k,
    )
    print(render_markdown_summary(payload))


if __name__ == "__main__":
    main()
