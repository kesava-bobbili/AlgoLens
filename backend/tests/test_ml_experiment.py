"""Tests for the modular ML experiment helpers (v2) and saved artifact integrity."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "ml_experiments" / "leetcode_pattern_clf"
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from train_and_eval import (  # noqa: E402
    base_problem_slug,
    compute_class_weights,
    compute_multilabel_stats,
    load_jsonl,
    map_all_labels,
    map_primary_label,
    normalize_text_for_dedup,
    paired_bootstrap_ci,
    paired_bootstrap_diff_ci,
)


def test_load_jsonl_handles_unicode_line_separators(tmp_path):
    p = tmp_path / "sample.jsonl"
    p.write_text('{"id": 1, "text": "hello\u2028world"}\n{"id": 2, "text": "ok"}\n', encoding="utf-8")
    rows = load_jsonl(p)
    assert len(rows) == 2
    assert rows[0]["text"] == "hello\u2028world"


def test_map_primary_and_all_labels_respect_priority_and_unmapped():
    cfg = json.loads((EXP_DIR / "config.json").read_text(encoding="utf-8"))
    tmap = cfg["tag_priority_map"]
    assert map_primary_label(["Array", "Dynamic Programming", "Hash Table"], tmap) == "Dynamic Programming"
    assert map_primary_label(["Breadth-First Search", "Array"], tmap) == "Graph / BFS / DFS"
    assert map_primary_label(["Math", "Bit Manipulation"], tmap) is None
    assert map_all_labels(["Array", "Dynamic Programming", "Hash Table"], tmap) == [
        "Dynamic Programming",
        "Hashing",
    ]
    assert map_all_labels([], tmap) == []


def test_normalize_text_and_base_problem_slug():
    assert normalize_text_for_dedup("  Given   an\nArray ") == "given an array"
    assert base_problem_slug("paint-house-ii") == "paint-house"
    assert base_problem_slug("best-time-to-buy-and-sell-stock-iv") == "best-time-to-buy-and-sell-stock"


def test_compute_class_weights_schemes():
    labels = ["a", "a", "a", "a", "b"]
    classes = ["a", "b"]
    assert compute_class_weights(labels, classes, "unweighted") == [1.0, 1.0]
    w_sqrt = compute_class_weights(labels, classes, "sqrt_inverse")
    w_inv = compute_class_weights(labels, classes, "inverse_freq")
    assert w_inv[1] > w_sqrt[1] > 1.0 > w_sqrt[0] > w_inv[0]
    assert math.isclose(w_inv[0], 5 / (2 * 4), rel_tol=1e-6)
    assert math.isclose(w_inv[1], 5 / (2 * 1), rel_tol=1e-6)


def test_compute_multilabel_stats_and_paired_bootstrap():
    cfg = json.loads((EXP_DIR / "config.json").read_text(encoding="utf-8"))
    stats = compute_multilabel_stats(
        [
            {"tags": ["Dynamic Programming", "Hash Table"]},
            {"tags": ["Dynamic Programming"]},
            {"tags": ["Math"]},
        ],
        cfg["tag_priority_map"],
    )
    assert stats["matched_rows"] == 2
    assert stats["multi_label_rows_ge_2"] == 1
    assert stats["per_class_multi_label_support"]["Hashing"] == 1
    assert stats["per_class_primary_support"]["Hashing"] == 0

    y_true = ["a", "a", "b", "b", "c", "c"]
    preds_good = ["a", "a", "b", "b", "c", "c"]
    preds_bad = ["b", "b", "c", "c", "a", "a"]
    ci = paired_bootstrap_ci(y_true, preds_good, ["a", "b", "c"], n_resamples=50, seed=42)
    assert ci["point"] == 1.0
    assert ci["ci_low"] <= ci["point"] <= ci["ci_high"]

    diff = paired_bootstrap_diff_ci(y_true, preds_good, preds_bad, ["a", "b", "c"], n_resamples=50, seed=42)
    assert diff["diff"] == 1.0
    assert diff["ci_low"] > 0.0
    assert diff["ci_low"] <= diff["diff"] <= diff["ci_high"]
    assert diff["statistically_significant_95"] is True


def test_saved_metrics_v2_schema_and_consistency():
    metrics_path = EXP_DIR / "results" / "metrics.json"
    if not metrics_path.exists():
        return
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    classes = data["config"]["classes"]
    assert len(classes) == 6
    assert data["split_stats"]["train_size"] > 0
    assert data["split_stats"]["val_size"] > 0
    test_size = data["split_stats"]["test_size"]
    assert test_size > 0
    for key in (
        "environment",
        "data_checksums_sha256",
        "near_duplicate_audit",
        "token_truncation_audit",
        "selection_criterion",
        "selected_best_model",
        "pairwise_bootstrap_comparisons",
        "multilabel_10class",
    ):
        assert key in data

    # Verify strict val-only selection matches the highest val macro-F1.
    best_by_val = max(data["models"], key=lambda m: m["val_metrics"]["macro_f1"])
    assert data["selected_best_model"] == best_by_val["model"]
    assert [m["model"] for m in data["models"] if m.get("selected_by_val")] == [best_by_val["model"]]

    for m in data["models"]:
        tm = m["test_metrics"]
        assert 0.0 <= tm["macro_f1"] <= 1.0
        assert len(tm["confusion_matrix"]) == len(classes)
        assert all(len(row) == len(classes) for row in tm["confusion_matrix"])
        cm_total = sum(sum(row) for row in tm["confusion_matrix"])
        assert cm_total + tm.get("out_of_set_count", 0) == test_size
        ci = m["test_macro_f1_bootstrap_ci"]
        assert ci["ci_low"] <= ci["point"] <= ci["ci_high"]
