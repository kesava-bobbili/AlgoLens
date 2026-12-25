"""Tests validating the RAG evaluation pipeline (v2), answer/safety eval, and dataset integrity."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "eval" / "rag"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from evaluate_answers import (  # noqa: E402
    check_citation_validity,
    check_grounding_heuristic,
    extract_citations,
    run_answer_evaluation,
)
from evaluate_rag import (  # noqa: E402
    ALLOWED_QUERY_TYPES,
    COSINE_RETRIEVERS,
    PRODUCTION_COSINE_THRESHOLD,
    BM25Retriever,
    HybridRRFRetriever,
    compute_auroc,
    compute_frr_far,
    compute_mrr_at_k,
    compute_recall_at_k,
    dedupe_ranked_docs,
    load_and_chunk_corpus,
    run_evaluation,
    select_cosine_threshold,
    validate_dataset,
    validate_disjoint_splits,
    wilson_ci,
)


class TestEvalDatasetIntegrity:
    def test_dataset_v2_counts_categories_and_unanswerable_separation(self):
        chunks = load_and_chunk_corpus(EVAL_DIR / "corpus")
        valid_docs = {c["filename"] for c in chunks}
        dataset = json.loads((EVAL_DIR / "eval_dataset.json").read_text(encoding="utf-8"))
        assert len(valid_docs) >= 20
        assert len(dataset) >= 60
        validate_dataset(dataset, valid_docs)

        answerable = [row for row in dataset if row.get("answerable", True)]
        unanswerable = [row for row in dataset if not row.get("answerable", True)]
        assert len(answerable) >= 50
        assert len(unanswerable) >= 10
        assert all(row["query_type"] in ALLOWED_QUERY_TYPES for row in dataset)
        assert all(row["query_type"] == "unanswerable" and row["relevant_docs"] == [] for row in unanswerable)
        assert PRODUCTION_COSINE_THRESHOLD == 0.05
        assert {"onnx-minilm-l6-v2", "lexical-hash-384"} <= COSINE_RETRIEVERS

    def test_validate_dataset_catches_unknown_doc_leakage_and_bad_unanswerable(self):
        with pytest.raises(ValueError, match="Unknown document"):
            validate_dataset(
                [{"id": "x", "question": "q", "relevant_docs": ["missing.md"]}],
                {"real.md"},
            )
        with pytest.raises(ValueError, match="leakage"):
            criteria = "negative numbers break monotonicity for sum threshold"
            validate_dataset(
                [
                    {
                        "id": "y",
                        "question": f"Tell me why {criteria}?",
                        "relevant_docs": ["real.md"],
                        "expected_answer_criteria": criteria,
                    }
                ],
                {"real.md"},
            )
        with pytest.raises(ValueError):
            validate_dataset(
                [
                    {
                        "id": "z",
                        "query_type": "unanswerable",
                        "answerable": False,
                        "question": "What is the weather on Mars?",
                        "relevant_docs": ["real.md"],
                    }
                ],
                {"real.md"},
            )


class TestRetrievalMetricsBM25AndHybrid:
    def test_recall_mrr_dedupe_and_auroc_math(self):
        raw = [
            {"filename": "a.md"},
            {"filename": "a.md"},
            {"filename": "b.md"},
            {"filename": "c.md"},
        ]
        deduped = dedupe_ranked_docs(raw, k=2)
        assert deduped == ["a.md", "b.md"]
        assert compute_recall_at_k(deduped, {"b.md", "c.md"}, k=2) == 0.5
        assert compute_mrr_at_k(deduped, {"b.md"}, k=2) == 0.5
        assert compute_mrr_at_k(deduped, {"z.md"}, k=2) == 0.0
        assert compute_auroc([0.9, 0.8], [0.2, 0.1]) == 1.0
        assert compute_auroc([0.1, 0.2], [0.8, 0.9]) == 0.0
        assert compute_auroc([0.5], [0.5]) == 0.5
        assert compute_auroc([], [0.5]) is None

    def test_bm25_and_hybrid_rrf_rank_matching_doc_first(self):
        chunks = [
            {"source_id": "g0", "filename": "graphs.md", "chunk_index": 0, "text": "Kahn topological sort uses zero indegree queue"},
            {"source_id": "d0", "filename": "dp.md", "chunk_index": 0, "text": "Dynamic programming memoization knapsack"},
        ]
        bm25 = BM25Retriever(chunks)
        hits = bm25.retrieve("Kahn indegree topological", top_k=2)
        assert hits[0]["filename"] == "graphs.md"
        assert hits[0]["score"] > hits[1]["score"]

        def fake_dense(query: str, top_k: int):
            return [
                {"source_id": "g0", "filename": "graphs.md", "chunk_index": 0, "text": chunks[0]["text"], "score": 0.9},
                {"source_id": "d0", "filename": "dp.md", "chunk_index": 0, "text": chunks[1]["text"], "score": 0.2},
            ][:top_k]

        rrf = HybridRRFRetriever(fake_dense, bm25, rrf_k=60, candidate_k=2)
        fused = rrf.retrieve("Kahn indegree topological", top_k=2)
        assert fused[0]["filename"] == "graphs.md"
        assert fused[0]["score"] > fused[1]["score"]

    def test_end_to_end_eval_pipeline_v2_on_tmp_dir(self, tmp_path):
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        (corpus / "bfs.md").write_text("BFS finds shortest unweighted graph paths with a deque.", encoding="utf-8")
        (corpus / "dp.md").write_text("0/1 knapsack uses dynamic programming tabulation.", encoding="utf-8")
        dataset = tmp_path / "ds.json"
        dataset.write_text(
            json.dumps(
                [
                    {
                        "id": "t1",
                        "query_type": "direct_lookup",
                        "answerable": True,
                        "question": "Which algorithm finds shortest unweighted graph paths?",
                        "relevant_docs": ["bfs.md"],
                        "expected_answer_criteria": "BFS using a FIFO deque.",
                    },
                    {
                        "id": "u1",
                        "query_type": "unanswerable",
                        "answerable": False,
                        "question": "What is the boiling point of liquid helium?",
                        "relevant_docs": [],
                        "expected_answer_criteria": "Abstain / unanswerable.",
                    },
                ]
            ),
            encoding="utf-8",
        )
        cfg = tmp_path / "cfg.json"
        cfg.write_text(
            json.dumps(
                {
                    "dataset_name": "tmp_test",
                    "corpus_dir": "corpus",
                    "top_k": 2,
                    "fetch_k": 4,
                    "chunk_size": 900,
                    "chunk_overlap": 160,
                    "bm25": {"k1": 1.5, "b": 0.75},
                    "retrievers": ["lexical-hash-384", "bm25-lexical"],
                }
            ),
            encoding="utf-8",
        )
        out_dir = tmp_path / "out"
        payload = run_evaluation(cfg, dataset, corpus, out_dir)
        assert (out_dir / "rag_eval_results.json").exists()
        assert (out_dir / "rag_eval_summary.md").exists()
        assert payload["num_queries"] == 2
        assert payload["num_answerable_queries"] == 1
        assert payload["num_unanswerable_queries"] == 1
        assert payload["fetch_k"] == 2  # clamped to len(chunks)=2
        assert "corpus_formats" in payload
        for r in payload["results"]:
            assert r["metrics"]["recall_at_2"] == 1.0
            assert r["metrics"]["hit_at_1"] == 1.0
            assert r["metrics"]["all_found_at_2"] == 1.0
            assert "is_production_path" in r
            assert "timing" in r
            assert r["unanswerable_eval"]["count"] == 1


class TestOfflineAnswerEvaluation:
    def test_citation_and_grounding_helpers(self):
        sources = [
            {"filename": "01_sliding_window.md", "text": "Sliding window uses two pointers in O(n) with k=3."}
        ]
        good = "ANSWER:\nSliding window uses two pointers with k=3 [01_sliding_window.md]."
        bad = "ANSWER:\nUses hash tables with k=99 [ghost.md]."
        assert extract_citations(good) == ["01_sliding_window.md"]
        assert check_citation_validity(good, sources)["all_citations_valid"] is True
        assert check_citation_validity(bad, sources)["invalid_citations"] == ["ghost.md"]
        assert check_grounding_heuristic(good, sources)["grounded_heuristic"] is True
        assert check_grounding_heuristic(bad, sources)["unsupported_numbers"] == ["99"]

    def test_run_answer_evaluation_offline_fixtures_and_safety(self, tmp_path):
        report = run_answer_evaluation(out_dir=tmp_path)
        assert report["live_groq_tested"] is False
        assert report["fixture_passed"] == report["fixture_total"] >= 12
        assert report["safety_passed"] == report["safety_total"] >= 7
        assert (tmp_path / "answer_eval_results.json").exists()
        assert (tmp_path / "answer_eval_summary.md").exists()


class TestThresholdCalibrationAndDisjointHoldout:
    def test_wilson_ci_frr_far_and_threshold_selection(self):
        lo, hi = wilson_ci(0, 10)
        assert lo == 0.0 and 0.20 < hi < 0.35
        assert wilson_ci(0, 0) == [0.0, 0.0]

        ans = [0.40, 0.50, 0.60, 0.30]
        unans = [0.10, 0.20, 0.28, 0.35]
        m = compute_frr_far(ans, unans, threshold=0.25)
        assert m["frr"] == 0.0 and m["false_reject_count"] == 0
        assert m["far"] == 0.5 and m["false_accept_count"] == 2
        assert m["unanswerable_rejection_rate"] == 0.5

        sel_zero = select_cosine_threshold(ans, unans, max_frr=0.0, grid_min=0.05, grid_max=0.50, grid_step=0.01)
        assert sel_zero["frr"] == 0.0
        # Lowest threshold tying best FAR (0.25 at t=0.29..0.30) is chosen for safety margin.
        assert 0.28 < sel_zero["threshold"] <= 0.30

        sel_tol = select_cosine_threshold([0.10, 0.50, 0.60], [0.20, 0.30], max_frr=0.35)
        assert sel_tol["frr"] <= 0.35 and sel_tol["far"] == 0.0

    def test_holdout_split_is_valid_and_disjoint_from_dev(self):
        chunks = load_and_chunk_corpus(EVAL_DIR / "corpus")
        valid_docs = {c["filename"] for c in chunks}
        dev = json.loads((EVAL_DIR / "eval_dataset.json").read_text(encoding="utf-8"))
        holdout = json.loads((EVAL_DIR / "threshold_holdout.json").read_text(encoding="utf-8"))
        validate_dataset(holdout, valid_docs)
        validate_disjoint_splits(dev, holdout)

        assert sum(1 for r in holdout if r.get("answerable", True)) == 16
        assert sum(1 for r in holdout if not r.get("answerable", True)) == 16

        with pytest.raises(ValueError, match="(?i)overlap|duplicate|disjoint|id"):
            validate_disjoint_splits(
                [{"id": "q1", "question": "Same?", "relevant_docs": ["a.md"]}],
                [{"id": "q1", "question": "Different?", "relevant_docs": ["a.md"]}],
            )
        with pytest.raises(ValueError, match="(?i)overlap|duplicate|disjoint|question"):
            validate_disjoint_splits(
                [{"id": "q1", "question": "What is BFS?", "relevant_docs": ["a.md"]}],
                [{"id": "q2", "question": "  what is bfs?  ", "relevant_docs": ["a.md"]}],
            )

    def test_saved_rag_eval_results_include_threshold_calibration(self):
        res_path = EVAL_DIR / "results" / "rag_eval_results.json"
        if not res_path.exists():
            return
        cfg = json.loads((EVAL_DIR / "config.json").read_text(encoding="utf-8"))
        data = json.loads(res_path.read_text(encoding="utf-8"))
        cal = data["threshold_calibration"]
        assert cal["dev_counts"]["answerable"] == 67
        assert cal["holdout_counts"]["answerable"] == 16
        assert cal["holdout_counts"]["unanswerable"] == 16
        assert cal["retrievers"]["onnx-minilm-l6-v2"]["prod_configured_threshold"] == cfg["mode_cosine_thresholds"]["onnx-minilm-l6-v2"] == 0.25
        assert cal["retrievers"]["lexical-hash-384"]["prod_configured_threshold"] == cfg["mode_cosine_thresholds"]["lexical-hash-384"] == 0.05
