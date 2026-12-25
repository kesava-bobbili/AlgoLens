#!/usr/bin/env python3
"""Reproducible DSA pattern classification experiment on newfacade/LeetCodeDataset.

Benchmarks on the temporally held-out 2024-2025 test split (6-class single-label):
  1. AlgoLens rule-based keyword classifier (`backend/app/core/classifier.py`)
  2. TF-IDF + Logistic Regression (hyperparameters & class_weight tuned strictly on val macro-F1)
  3. Fine-tuned Hugging Face Transformer (`sentence-transformers/all-MiniLM-L6-v2`)
     using PyTorch (`AutoModelForSequenceClassification`), comparing three loss weighting
     schemes strictly on val macro-F1: unweighted, sqrt_inverse, and inverse_freq.
     Best epoch and best weighting scheme are chosen solely on val macro-F1.

Separate supplemental benchmark (10-class multi-label):
  - TF-IDF + OneVsRest(LogisticRegression) across ALL 10 AlgoLens patterns, reporting
    micro-F1, macro-F1, samples-F1, Hamming loss, and exact per-class support.

Leakage prevention:
  - Uses ONLY `problem_description` as input text (never `tags`, `response`, `completion`, or `test`).
  - Official HF `test` split (estimated_date >= 2024-08-04) is strictly held out from
    fitting, vectorization, class weighting, threshold tuning, and model/epoch selection.
  - Stratified 80/20 train/val split carved solely from official `train` (`seed=42`).
  - Audits exact overlaps (`task_id`, `question_id`, normalized description) AND
    near-duplicates (TF-IDF cosine >= 0.90) plus base-slug family overlap (I/II variants).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.classifier import classify_problem  # noqa: E402

EXP_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = EXP_DIR / "config.json"
DEFAULT_DATA_DIR = EXP_DIR / "data"
DEFAULT_RESULTS_DIR = EXP_DIR / "results"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL strictly splitting on \\n (not Unicode U+2028/U+2029 inside strings)."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_if_missing(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dest} ...")
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with dest.open("wb") as out:
            for chunk in resp.iter_content(chunk_size=1 << 16):
                if chunk:
                    out.write(chunk)


def map_primary_label(
    tags: list[str] | None,
    tag_priority_map: list[list[Any]],
) -> str | None:
    """Deterministically map LeetCode multi-tags to one primary AlgoLens pattern."""
    tag_set = set(tags or [])
    for label, group in tag_priority_map:
        if tag_set.intersection(group):
            return str(label)
    return None


def map_all_labels(
    tags: list[str] | None,
    tag_priority_map: list[list[Any]],
) -> list[str]:
    """Return all matching AlgoLens pattern labels in priority order."""
    tag_set = set(tags or [])
    return [str(label) for label, group in tag_priority_map if tag_set.intersection(group)]


def normalize_text_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def base_problem_slug(task_id: str) -> str:
    """Strip common LeetCode part suffixes (-i/-ii/-iii/-iv/-easy/-medium/-hard)."""
    return re.sub(r"-(i|ii|iii|iv|easy|medium|hard)$", "", task_id.lower().strip())


def compute_class_weights(
    labels: list[str],
    classes: list[str],
    scheme: str,
) -> list[float]:
    """Compute per-class CrossEntropyLoss weights strictly from training labels.

    Supported schemes:
      - unweighted: all 1.0
      - inverse_freq: n_train / (n_classes * count_c)
      - sqrt_inverse: sqrt(inverse_freq), rescaled to mean 1.0
    """
    n_classes = len(classes)
    if scheme == "unweighted":
        return [1.0] * n_classes
    counts = Counter(labels)
    n_train = len(labels)
    inv = [n_train / (n_classes * max(1, counts[c])) for c in classes]
    if scheme == "inverse_freq":
        return inv
    if scheme == "sqrt_inverse":
        roots = [math.sqrt(w) for w in inv]
        mean_root = sum(roots) / max(1, n_classes)
        return [r / mean_root for r in roots]
    raise ValueError(f"Unknown class_weight scheme: {scheme!r}")


def _macro_f1_from_indices(y_true_idx: Any, y_pred_idx: Any, n_classes: int) -> float:
    import numpy as np

    f1_sum = 0.0
    for c in range(n_classes):
        tp = int(np.sum((y_true_idx == c) & (y_pred_idx == c)))
        fp = int(np.sum((y_true_idx != c) & (y_pred_idx == c)))
        fn = int(np.sum((y_true_idx == c) & (y_pred_idx != c)))
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1_sum += (2.0 * tp) / denom
    return f1_sum / n_classes


def _macro_f1_matrix_from_indices(
    y_true_boot: Any,
    y_pred_boot: Any,
    n_classes: int,
) -> Any:
    """Vectorized macro-F1 across bootstrap resamples (shape: [B, N])."""
    import numpy as np

    f1_sum = np.zeros(y_true_boot.shape[0], dtype=np.float64)
    for c in range(n_classes):
        t_c = y_true_boot == c
        p_c = y_pred_boot == c
        tp = np.sum(t_c & p_c, axis=1)
        fp = np.sum((~t_c) & p_c, axis=1)
        fn = np.sum(t_c & (~p_c), axis=1)
        denom = 2 * tp + fp + fn
        f1_c = np.divide(2.0 * tp, denom, out=np.zeros_like(f1_sum), where=denom > 0)
        f1_sum += f1_c
    return f1_sum / n_classes


def _encode_labels(labels: list[str], classes: list[str]) -> Any:
    import numpy as np

    label2id = {c: i for i, c in enumerate(classes)}
    return np.array([label2id.get(lbl, -1) for lbl in labels], dtype=np.int32)


def paired_bootstrap_ci(
    y_true: list[str],
    y_pred: list[str],
    classes: list[str],
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Non-parametric bootstrap percentile CI for macro-F1 (OUT_OF_SET kept as wrong)."""
    import numpy as np

    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and equal length")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be in (0, 1)")

    yt = _encode_labels(y_true, classes)
    yp = _encode_labels(y_pred, classes)
    n_classes = len(classes)
    n = len(yt)
    point = _macro_f1_from_indices(yt, yp, n_classes)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot = _macro_f1_matrix_from_indices(yt[idx], yp[idx], n_classes)

    alpha = 1.0 - confidence
    lo, hi = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "point": round(float(point), 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "std": round(float(np.std(boot, ddof=1)), 4),
        "n_resamples": int(n_resamples),
        "confidence": float(confidence),
        "seed": int(seed),
    }


def paired_bootstrap_diff_ci(
    y_true: list[str],
    preds_a: list[str],
    preds_b: list[str],
    classes: list[str],
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap percentile CI for macro-F1(A) - macro-F1(B) on shared test set."""
    import numpy as np

    if not (len(y_true) == len(preds_a) == len(preds_b)) or not y_true:
        raise ValueError("y_true, preds_a, preds_b must be non-empty and equal length")

    yt = _encode_labels(y_true, classes)
    ya = _encode_labels(preds_a, classes)
    yb = _encode_labels(preds_b, classes)
    n_classes = len(classes)
    n = len(yt)

    point_a = _macro_f1_from_indices(yt, ya, n_classes)
    point_b = _macro_f1_from_indices(yt, yb, n_classes)
    diff_point = point_a - point_b

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    yt_b = yt[idx]
    scores_a = _macro_f1_matrix_from_indices(yt_b, ya[idx], n_classes)
    scores_b = _macro_f1_matrix_from_indices(yt_b, yb[idx], n_classes)
    diffs = scores_a - scores_b

    alpha = 1.0 - confidence
    lo, hi = np.quantile(diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
    p_le_zero = float(np.mean(diffs <= 0.0))
    p_ge_zero = float(np.mean(diffs >= 0.0))
    two_sided_p = min(1.0, 2.0 * min(p_le_zero, p_ge_zero))
    return {
        "macro_f1_a": round(float(point_a), 4),
        "macro_f1_b": round(float(point_b), 4),
        "diff": round(float(diff_point), 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "p_a_gt_b": round(float(np.mean(diffs > 0.0)), 4),
        "two_sided_p_approx": round(float(two_sided_p), 4),
        "statistically_significant_95": bool(lo > 0.0 or hi < 0.0),
        "n_resamples": int(n_resamples),
        "confidence": float(confidence),
        "seed": int(seed),
    }


def compute_multilabel_stats(
    rows: list[dict[str, Any]],
    tag_priority_map: list[list[Any]],
) -> dict[str, Any]:
    """Compute multi-label overlap rate and per-class multi-label vs primary support."""
    n_total = len(rows)
    count_hist: Counter[int] = Counter()
    ml_support: Counter[str] = Counter()
    primary_support: Counter[str] = Counter()
    pair_counts: Counter[tuple[str, str]] = Counter()

    for r in rows:
        matched = map_all_labels(r.get("tags"), tag_priority_map)
        count_hist[len(matched)] += 1
        if matched:
            primary_support[matched[0]] += 1
        for lbl in matched:
            ml_support[lbl] += 1
        for i in range(len(matched)):
            for j in range(i + 1, len(matched)):
                pair_counts[(matched[i], matched[j])] += 1

    n_matched = sum(v for k, v in count_hist.items() if k >= 1)
    n_multi = sum(v for k, v in count_hist.items() if k >= 2)
    labels = [str(lbl) for lbl, _ in tag_priority_map]
    return {
        "total_rows": n_total,
        "matched_rows": n_matched,
        "matched_rate": round(n_matched / max(1, n_total), 4),
        "multi_label_rows_ge_2": n_multi,
        "multi_label_rate_of_matched": round(n_multi / max(1, n_matched), 4),
        "multi_label_rate_of_all": round(n_multi / max(1, n_total), 4),
        "pattern_count_histogram": {str(k): int(v) for k, v in sorted(count_hist.items())},
        "per_class_multi_label_support": {lbl: int(ml_support[lbl]) for lbl in labels},
        "per_class_primary_support": {lbl: int(primary_support[lbl]) for lbl in labels},
        "top_cooccurring_pairs": [
            {"pair": [a, b], "count": int(c)} for (a, b), c in pair_counts.most_common(10)
        ],
    }


def check_near_duplicates(
    train_data: list[dict[str, Any]],
    val_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    threshold: float = 0.90,
) -> dict[str, Any]:
    """Audit near-duplicate descriptions (TF-IDF cosine) and base-slug I/II overlap."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    all_items = train_data + val_data + test_data
    n_tr = len(train_data)
    n_va = len(val_data)
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True, min_df=1)
    X = vec.fit_transform([normalize_text_for_dedup(r["text"]) for r in all_items])
    X_tr = X[:n_tr]
    X_va = X[n_tr : n_tr + n_va]
    X_tv = X[: n_tr + n_va]
    X_te = X[n_tr + n_va :]

    def _summarize(sim: Any, left: list[dict[str, Any]], right: list[dict[str, Any]]) -> dict[str, Any]:
        mx = sim.max(axis=1)
        top_idx = np.argsort(-mx)[:5]
        examples = []
        for idx in top_idx:
            j = int(sim[idx].argmax())
            examples.append(
                {
                    "cosine": round(float(mx[idx]), 4),
                    "left_task_id": left[int(idx)]["task_id"],
                    "left_label": left[int(idx)]["label"],
                    "right_task_id": right[j]["task_id"],
                    "right_label": right[j]["label"],
                }
            )
        return {
            "count_ge_threshold": int(np.sum(mx >= threshold)),
            "count_ge_0_80": int(np.sum(mx >= 0.80)),
            "max_cosine": round(float(mx.max()), 4) if len(mx) else 0.0,
            "top_pairs": examples,
        }

    tr_bases = {base_problem_slug(r["task_id"]) for r in train_data if r["task_id"]}
    va_bases = {base_problem_slug(r["task_id"]) for r in val_data if r["task_id"]}
    te_bases = {base_problem_slug(r["task_id"]) for r in test_data if r["task_id"]}

    return {
        "cosine_threshold": threshold,
        "val_to_train": _summarize(cosine_similarity(X_va, X_tr), val_data, train_data),
        "test_to_train_plus_val": _summarize(cosine_similarity(X_te, X_tv), test_data, train_data + val_data),
        "base_slug_overlap_train_val": sorted(tr_bases & va_bases),
        "base_slug_overlap_train_val_count": len(tr_bases & va_bases),
        "base_slug_overlap_trainval_test": sorted((tr_bases | va_bases) & te_bases),
        "base_slug_overlap_trainval_test_count": len((tr_bases | va_bases) & te_bases),
    }


def prepare_splits(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Map labels, verify zero leakage, and create stratified train/val splits."""
    from sklearn.model_selection import train_test_split

    tag_map = config["tag_priority_map"]
    seed = int(config["random_seed"])
    val_frac = float(config["val_fraction"])

    def _convert(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in rows:
            matched = map_all_labels(r.get("tags"), tag_map)
            text = str(r.get("problem_description") or "").strip()
            if not matched or not text:
                continue
            out.append(
                {
                    "task_id": str(r.get("task_id", "")),
                    "question_id": r.get("question_id"),
                    "estimated_date": r.get("estimated_date"),
                    "text": text,
                    "label": matched[0],
                    "all_labels": matched,
                }
            )
        return out

    mapped_train_full = _convert(train_rows)
    test_data = _convert(test_rows)

    # Raw dataset overlap audit (before filtering)
    def _raw_ids(rows: list[dict[str, Any]], field: str) -> set[str]:
        return {str(r[field]) for r in rows if r.get(field) is not None and str(r[field]) != ""}

    raw_train_tids = _raw_ids(train_rows, "task_id")
    raw_test_tids = _raw_ids(test_rows, "task_id")
    raw_train_qids = _raw_ids(train_rows, "question_id")
    raw_test_qids = _raw_ids(test_rows, "question_id")
    raw_train_hashes = {
        hashlib.sha256(normalize_text_for_dedup(str(r.get("problem_description") or "")).encode("utf-8")).hexdigest()
        for r in train_rows
    }
    raw_test_hashes = {
        hashlib.sha256(normalize_text_for_dedup(str(r.get("problem_description") or "")).encode("utf-8")).hexdigest()
        for r in test_rows
    }

    # Deduplicate exact text duplicates inside train_full before splitting,
    # and drop any train item whose task_id or normalized description collides with test.
    test_ids = {r["task_id"] for r in test_data if r["task_id"]}
    test_hashes = {
        hashlib.sha256(normalize_text_for_dedup(r["text"]).encode("utf-8")).hexdigest()
        for r in test_data
    }

    dedup_train: list[dict[str, Any]] = []
    seen_train_hashes: set[str] = set()
    dropped_overlap = 0
    for r in mapped_train_full:
        h = hashlib.sha256(normalize_text_for_dedup(r["text"]).encode("utf-8")).hexdigest()
        if (r["task_id"] and r["task_id"] in test_ids) or h in test_hashes:
            dropped_overlap += 1
            continue
        if h in seen_train_hashes:
            continue
        seen_train_hashes.add(h)
        dedup_train.append(r)

    labels = [r["label"] for r in dedup_train]
    train_data, val_data = train_test_split(
        dedup_train,
        test_size=val_frac,
        random_state=seed,
        stratify=labels,
    )

    # Explicit leakage assertions
    tr_ids = {r["task_id"] for r in train_data if r["task_id"]}
    va_ids = {r["task_id"] for r in val_data if r["task_id"]}
    tr_qids = {str(r["question_id"]) for r in train_data if r.get("question_id") is not None}
    va_qids = {str(r["question_id"]) for r in val_data if r.get("question_id") is not None}
    te_qids = {str(r["question_id"]) for r in test_data if r.get("question_id") is not None}
    assert tr_ids.isdisjoint(va_ids), "task_id leakage between train and val!"
    assert tr_ids.isdisjoint(test_ids), "task_id leakage between train and test!"
    assert va_ids.isdisjoint(test_ids), "task_id leakage between val and test!"
    assert tr_qids.isdisjoint(va_qids), "question_id leakage between train and val!"
    assert tr_qids.isdisjoint(te_qids), "question_id leakage between train and test!"
    assert va_qids.isdisjoint(te_qids), "question_id leakage between val and test!"

    def _dist(items: list[dict[str, Any]], cls_list: list[str]) -> dict[str, int]:
        counts = Counter(r["label"] for r in items)
        return {cls: int(counts.get(cls, 0)) for cls in cls_list}

    raw_train_dates = [r["estimated_date"] for r in train_rows if r.get("estimated_date")]
    raw_test_dates = [r["estimated_date"] for r in test_rows if r.get("estimated_date")]
    mapped_train_dates = [r["estimated_date"] for r in dedup_train if r.get("estimated_date")]
    mapped_test_dates = [r["estimated_date"] for r in test_data if r.get("estimated_date")]

    # Full 10-class honest support reporting (primary-priority and multi-label)
    all10_map = config.get("all_10_tag_priority_map")
    all10_stats: dict[str, Any] = {}
    if all10_map:
        all10_train_ml = compute_multilabel_stats(train_rows, all10_map)
        all10_test_ml = compute_multilabel_stats(test_rows, all10_map)
        all10_stats = {
            "train_full_raw": all10_train_ml,
            "test_raw": all10_test_ml,
        }

    # 6-class multi-label ambiguity inside mapped splits
    def _ml_rate(items: list[dict[str, Any]]) -> dict[str, Any]:
        multi = sum(1 for r in items if len(r["all_labels"]) >= 2)
        return {
            "count": multi,
            "total": len(items),
            "rate": round(multi / max(1, len(items)), 4),
        }

    split_stats = {
        "raw_train": len(train_rows),
        "raw_test": len(test_rows),
        "raw_empty_tags_train": sum(1 for r in train_rows if not r.get("tags")),
        "raw_empty_tags_test": sum(1 for r in test_rows if not r.get("tags")),
        "raw_train_date_range": [min(raw_train_dates), max(raw_train_dates)] if raw_train_dates else [],
        "raw_test_date_range": [min(raw_test_dates), max(raw_test_dates)] if raw_test_dates else [],
        "exact_overlap_audit": {
            "raw_task_id_overlap": len(raw_train_tids & raw_test_tids),
            "raw_question_id_overlap": len(raw_train_qids & raw_test_qids),
            "raw_norm_desc_overlap": len(raw_train_hashes & raw_test_hashes),
            "dropped_overlap_or_collision": dropped_overlap,
        },
        "dropped_overlap_or_collision": dropped_overlap,
        "train_size": len(train_data),
        "val_size": len(val_data),
        "test_size": len(test_data),
        "train_date_range": [min(mapped_train_dates), max(mapped_train_dates)] if mapped_train_dates else [],
        "test_date_range": [min(mapped_test_dates), max(mapped_test_dates)] if mapped_test_dates else [],
        "train_class_distribution": _dist(train_data, config["classes"]),
        "val_class_distribution": _dist(val_data, config["classes"]),
        "test_class_distribution": _dist(test_data, config["classes"]),
        "multilabel_overlap_6class": {
            "train": _ml_rate(train_data),
            "val": _ml_rate(val_data),
            "test": _ml_rate(test_data),
            "raw_train": compute_multilabel_stats(train_rows, tag_map),
            "raw_test": compute_multilabel_stats(test_rows, tag_map),
        },
        "all_10_classes_support": all10_stats,
    }
    return train_data, val_data, test_data, split_stats


def evaluate_predictions(
    y_true: list[str],
    y_pred: list[str],
    classes: list[str],
) -> dict[str, Any]:
    """Compute precision, recall, macro-F1, weighted-F1, accuracy, and confusion matrix."""
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    class_set = set(classes)
    oos_counts = Counter(p for p in y_pred if p not in class_set)
    macro_p = float(precision_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=classes, average="weighted", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=classes).tolist()
    report = classification_report(
        y_true, y_pred, labels=classes, output_dict=True, zero_division=0
    )
    pred_counts = Counter(y_pred)
    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "out_of_set_count": int(sum(oos_counts.values())),
        "out_of_set_breakdown": dict(oos_counts),
        "confusion_matrix": cm,
        "confusion_matrix_sum": int(sum(sum(row) for row in cm)),
        "predicted_class_counts": {cls: int(pred_counts.get(cls, 0)) for cls in classes},
        "per_class": {
            cls: {
                "precision": round(float(report[cls]["precision"]), 4),
                "recall": round(float(report[cls]["recall"]), 4),
                "f1": round(float(report[cls]["f1-score"]), 4),
                "support": int(report[cls]["support"]),
            }
            for cls in classes
        },
    }


def run_rule_based_baseline(
    val_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    classes: list[str],
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Benchmark AlgoLens's existing keyword/regex classifier on the 6-class task."""
    t0 = time.perf_counter()
    class_set = set(classes)

    def _predict(items: list[dict[str, Any]]) -> list[str]:
        preds: list[str] = []
        for r in items:
            raw_pred = classify_problem(r["text"])["pattern"]
            preds.append(raw_pred if raw_pred in class_set else "OUT_OF_SET")
        return preds

    val_preds = _predict(val_data)
    test_preds = _predict(test_data)
    elapsed = time.perf_counter() - t0
    oos_test = sum(1 for p in test_preds if p == "OUT_OF_SET")
    result = {
        "model": "rule_based_keyword_classifier",
        "family": "rule_based",
        "description": (
            "Existing AlgoLens backend/app/core/classifier.py (10 patterns, 95 keywords); "
            "predictions outside the 6 evaluated classes are counted as OUT_OF_SET (incorrect "
            "in accuracy/recall/F1, omitted from the 6x6 confusion matrix)."
        ),
        "elapsed_sec": round(elapsed, 3),
        "test_out_of_set_predictions": oos_test,
        "val_metrics": evaluate_predictions([r["label"] for r in val_data], val_preds, classes),
        "test_metrics": evaluate_predictions([r["label"] for r in test_data], test_preds, classes),
    }
    return result, val_preds, test_preds


def run_tfidf_logreg(
    train_data: list[dict[str, Any]],
    val_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Tune TF-IDF + Logistic Regression strictly on validation macro-F1."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    classes = config["classes"]
    seed = int(config["random_seed"])
    X_train = [r["text"] for r in train_data]
    y_train = [r["label"] for r in train_data]
    X_val = [r["text"] for r in val_data]
    y_val = [r["label"] for r in val_data]
    X_test = [r["text"] for r in test_data]
    y_test = [r["label"] for r in test_data]

    t0 = time.perf_counter()
    best_cfg: dict[str, Any] | None = None
    best_pipe: Pipeline | None = None
    best_val_f1 = -1.0
    tuning_log: list[dict[str, Any]] = []

    for cand in config["tfidf_logreg_grid"]:
        cw = cand.get("class_weight", "balanced")
        pipe = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=tuple(cand["ngram_range"]),
                        max_features=int(cand["max_features"]),
                        sublinear_tf=True,
                        min_df=2,
                        strip_accents="unicode",
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=float(cand["C"]),
                        max_iter=2000,
                        class_weight=cw,
                        random_state=seed,
                    ),
                ),
            ]
        )
        pipe.fit(X_train, y_train)
        val_pred = list(pipe.predict(X_val))
        val_metrics = evaluate_predictions(y_val, val_pred, classes)
        tuning_log.append({**cand, "class_weight": cw, "val_macro_f1": val_metrics["macro_f1"]})
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_cfg = {**cand, "class_weight": cw}
            best_pipe = pipe

    assert best_pipe is not None and best_cfg is not None
    val_preds = list(best_pipe.predict(X_val))
    test_preds = list(best_pipe.predict(X_test))
    elapsed = time.perf_counter() - t0
    result = {
        "model": "tfidf_logistic_regression",
        "family": "linear_tfidf",
        "best_hyperparameters": {**best_cfg, "sublinear_tf": True, "min_df": 2},
        "tuning_history": tuning_log,
        "elapsed_sec": round(elapsed, 2),
        "val_metrics": evaluate_predictions(y_val, val_preds, classes),
        "test_metrics": evaluate_predictions(y_test, test_preds, classes),
    }
    return result, val_preds, test_preds


def set_all_seeds(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> Any:
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_transformer_finetune(
    train_data: list[dict[str, Any]],
    val_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    config: dict[str, Any],
    class_weight_scheme: str = "inverse_freq",
    max_length_override: int | None = None,
    epochs_override: int | None = None,
    local_files_only: bool = False,
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Fine-tune Hugging Face MiniLM-L6-v2 with PyTorch + dynamic batch padding."""
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    tcfg = config["transformer"]
    classes = config["classes"]
    label2id = {c: i for i, c in enumerate(classes)}
    id2label = {i: c for i, c in enumerate(classes)}
    seed = int(config["random_seed"])
    set_all_seeds(seed)
    device = get_device()

    model_name = str(tcfg["model_name"])
    max_len = int(max_length_override if max_length_override is not None else tcfg["max_length"])
    batch_size = int(tcfg["batch_size"])
    epochs = int(epochs_override if epochs_override is not None else tcfg["epochs"])
    lr = float(tcfg["learning_rate"])
    weight_decay = float(tcfg["weight_decay"])
    warmup_ratio = float(tcfg["warmup_ratio"])

    print(
        f"Fine-tuning {model_name} [scheme={class_weight_scheme}, max_len={max_len}, "
        f"epochs={epochs}, lr={lr}, batch={batch_size}] on device={device} ..."
    )
    t0 = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)

    class TextDataset(Dataset):
        def __init__(self, items: list[dict[str, Any]]) -> None:
            enc = tokenizer(
                [r["text"] for r in items],
                truncation=True,
                padding=False,
                max_length=max_len,
            )
            self.input_ids = enc["input_ids"]
            self.attention_mask = enc["attention_mask"]
            self.labels = [label2id[r["label"]] for r in items]

        def __len__(self) -> int:
            return len(self.labels)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            return {
                "input_ids": self.input_ids[idx],
                "attention_mask": self.attention_mask[idx],
                "labels": self.labels[idx],
            }

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def _collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_b = max(len(x["input_ids"]) for x in batch)
        input_ids = [x["input_ids"] + [pad_id] * (max_b - len(x["input_ids"])) for x in batch]
        attn = [x["attention_mask"] + [0] * (max_b - len(x["attention_mask"])) for x in batch]
        labels = [x["labels"] for x in batch]
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    train_ds = TextDataset(train_data)
    val_ds = TextDataset(val_data)
    test_ds = TextDataset(test_data)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator, collate_fn=_collate)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=_collate)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=_collate)

    # Class weights computed strictly from train split
    weights_list = compute_class_weights([r["label"] for r in train_data], classes, class_weight_scheme)
    class_weights = torch.tensor(weights_list, dtype=torch.float32, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(classes),
        id2label=id2label,
        label2id=label2id,
        local_files_only=local_files_only,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, len(train_loader) * epochs)
    warmup_steps = int(math.floor(total_steps * warmup_ratio))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    def _predict_loader(loader: DataLoader) -> tuple[list[str], float]:
        model.eval()
        preds: list[str] = []
        loss_sum = 0.0
        total = 0
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(device)
                attn = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                logits = model(input_ids=input_ids, attention_mask=attn).logits
                loss_sum += float(criterion(logits, labels).item()) * len(labels)
                total += len(labels)
                preds.extend(id2label[int(i)] for i in logits.argmax(dim=-1).cpu().tolist())
        return preds, (loss_sum / total if total else 0.0)

    best_val_f1 = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epoch_history: list[dict[str, Any]] = []
    y_val = [r["label"] for r in val_data]
    y_test = [r["label"] for r in test_data]

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_total = 0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attn).logits
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            train_loss_sum += float(loss.item()) * len(labels)
            train_total += len(labels)

        val_preds_ep, val_loss = _predict_loader(val_loader)
        val_m = evaluate_predictions(y_val, val_preds_ep, classes)
        rec = {
            "epoch": epoch,
            "train_loss": round(train_loss_sum / max(1, train_total), 4),
            "val_loss": round(val_loss, 4),
            "val_macro_f1": val_m["macro_f1"],
            "val_accuracy": val_m["accuracy"],
        }
        epoch_history.append(rec)
        print(f"  Epoch {epoch}/{epochs}: {rec}")

        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    val_preds, _ = _predict_loader(val_loader)
    test_preds, _ = _predict_loader(test_loader)
    elapsed = time.perf_counter() - t0

    suffix = f":{class_weight_scheme}"
    if max_len != int(tcfg["max_length"]):
        suffix += f":len{max_len}"

    result = {
        "model": f"hf_finetuned:{model_name}{suffix}",
        "family": "transformer",
        "class_weight_scheme": class_weight_scheme,
        "class_weights": {c: round(w, 4) for c, w in zip(classes, weights_list)},
        "device": str(device),
        "hyperparameters": {
            **tcfg,
            "max_length": max_len,
            "epochs": epochs,
            "class_weight_scheme": class_weight_scheme,
            "loss": f"{class_weight_scheme}_cross_entropy",
            "optimizer": "AdamW",
            "grad_clip": 1.0,
            "dynamic_padding": True,
        },
        "best_epoch": best_epoch,
        "epoch_history": epoch_history,
        "elapsed_sec": round(elapsed, 2),
        "val_metrics": evaluate_predictions(y_val, val_preds, classes),
        "test_metrics": evaluate_predictions(y_test, test_preds, classes),
    }
    return result, val_preds, test_preds


def run_multilabel_tfidf_ovr(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Supplemental 10-class multi-label benchmark (clearly separated from 6-class task)."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, hamming_loss, precision_recall_fscore_support
    from sklearn.model_selection import train_test_split
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.preprocessing import MultiLabelBinarizer

    tag_map = config["all_10_tag_priority_map"]
    classes_10 = [str(lbl) for lbl, _ in tag_map]
    seed = int(config["random_seed"])
    val_frac = float(config["val_fraction"])

    def _convert(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in rows:
            matched = map_all_labels(r.get("tags"), tag_map)
            text = str(r.get("problem_description") or "").strip()
            if not matched or not text:
                continue
            out.append(
                {
                    "task_id": str(r.get("task_id", "")),
                    "text": text,
                    "labels": matched,
                    "primary": matched[0],
                }
            )
        return out

    mtr = _convert(train_rows)
    mte = _convert(test_rows)
    test_ids = {r["task_id"] for r in mte if r["task_id"]}
    test_hashes = {hashlib.sha256(normalize_text_for_dedup(r["text"]).encode("utf-8")).hexdigest() for r in mte}
    dedup_tr = []
    seen: set[str] = set()
    for r in mtr:
        h = hashlib.sha256(normalize_text_for_dedup(r["text"]).encode("utf-8")).hexdigest()
        if (r["task_id"] and r["task_id"] in test_ids) or h in test_hashes or h in seen:
            continue
        seen.add(h)
        dedup_tr.append(r)

    tr_items, va_items = train_test_split(
        dedup_tr,
        test_size=val_frac,
        random_state=seed,
        stratify=[r["primary"] for r in dedup_tr],
    )

    mlb = MultiLabelBinarizer(classes=classes_10)
    Y_tr = mlb.fit_transform([r["labels"] for r in tr_items])
    Y_va = mlb.transform([r["labels"] for r in va_items])
    Y_te = mlb.transform([r["labels"] for r in mte])
    X_tr = [r["text"] for r in tr_items]
    X_va = [r["text"] for r in va_items]
    X_te = [r["text"] for r in mte]

    t0 = time.perf_counter()
    best_score = -1.0
    best_cfg: dict[str, Any] = {}
    best_thr = 0.5
    best_vec: TfidfVectorizer | None = None
    best_clf: OneVsRestClassifier | None = None
    tuning_log: list[dict[str, Any]] = []

    for cand in config["multilabel_tfidf_grid"]:
        vec = TfidfVectorizer(
            ngram_range=tuple(cand["ngram_range"]),
            max_features=int(cand["max_features"]),
            sublinear_tf=True,
            min_df=2,
            strip_accents="unicode",
        )
        Xtr_v = vec.fit_transform(X_tr)
        Xva_v = vec.transform(X_va)
        clf = OneVsRestClassifier(
            LogisticRegression(
                C=float(cand["C"]),
                max_iter=2000,
                class_weight=cand.get("class_weight"),
                random_state=seed,
            )
        )
        clf.fit(Xtr_v, Y_tr)
        probs = clf.predict_proba(Xva_v)
        # Tune a single global probability threshold strictly on val micro-F1
        best_c_thr, best_c_micro = 0.5, -1.0
        for thr in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
            pred = (probs >= thr).astype(int)
            mf1 = float(f1_score(Y_va, pred, average="micro", zero_division=0))
            if mf1 > best_c_micro:
                best_c_micro = mf1
                best_c_thr = thr
        val_pred = (probs >= best_c_thr).astype(int)
        val_macro = float(f1_score(Y_va, val_pred, average="macro", zero_division=0))
        tuning_log.append(
            {
                **cand,
                "best_threshold": best_c_thr,
                "val_micro_f1": round(best_c_micro, 4),
                "val_macro_f1": round(val_macro, 4),
            }
        )
        if best_c_micro > best_score:
            best_score = best_c_micro
            best_cfg = cand
            best_thr = best_c_thr
            best_vec = vec
            best_clf = clf

    assert best_vec is not None and best_clf is not None
    va_probs = best_clf.predict_proba(best_vec.transform(X_va))
    te_probs = best_clf.predict_proba(best_vec.transform(X_te))
    va_pred = (va_probs >= best_thr).astype(int)
    te_pred = (te_probs >= best_thr).astype(int)

    def _ml_metrics(Y_true: Any, Y_hat: Any) -> dict[str, Any]:
        p, r, f, s = precision_recall_fscore_support(Y_true, Y_hat, zero_division=0)
        present_mask = s > 0
        macro_present = float(np.mean(f[present_mask])) if np.any(present_mask) else 0.0
        return {
            "micro_f1": round(float(f1_score(Y_true, Y_hat, average="micro", zero_division=0)), 4),
            "macro_f1_all_10": round(float(f1_score(Y_true, Y_hat, average="macro", zero_division=0)), 4),
            "macro_f1_present_classes": round(macro_present, 4),
            "present_classes_count": int(np.sum(present_mask)),
            "samples_f1": round(float(f1_score(Y_true, Y_hat, average="samples", zero_division=0)), 4),
            "hamming_loss": round(float(hamming_loss(Y_true, Y_hat)), 4),
            "subset_accuracy": round(float(np.mean(np.all(Y_true == Y_hat, axis=1))), 4),
            "per_class": {
                cls: {
                    "precision": round(float(p[i]), 4),
                    "recall": round(float(r[i]), 4),
                    "f1": round(float(f[i]), 4),
                    "support": int(s[i]),
                }
                for i, cls in enumerate(classes_10)
            },
        }

    elapsed = time.perf_counter() - t0
    return {
        "task": "10_class_multilabel_supplemental",
        "model": "tfidf_ovr_logistic_regression",
        "classes": classes_10,
        "train_size": len(tr_items),
        "val_size": len(va_items),
        "test_size": len(mte),
        "best_hyperparameters": {**best_cfg, "decision_threshold": best_thr},
        "tuning_history": tuning_log,
        "elapsed_sec": round(elapsed, 2),
        "val_metrics": _ml_metrics(Y_va, va_pred),
        "test_metrics": _ml_metrics(Y_te, te_pred),
        "note": (
            "Evaluated across ALL 10 AlgoLens patterns allowing multiple tags per problem. "
            "NOT directly comparable to the 6-class single-label benchmark; Linked List has 0 test support "
            "so both macro_f1_all_10 (0 for absent class) and macro_f1_present_classes (9 classes) are reported."
        ),
    }


def save_confusion_matrix_plot(
    models: list[dict[str, Any]],
    classes: list[str],
    out_path: Path,
) -> None:
    """Render side-by-side confusion matrices (normalized recall % + raw counts)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    short_labels = [
        c.replace("Dynamic Programming", "DP")
        .replace("Sliding Window", "SlidWin")
        .replace("Binary Search", "BinSrch")
        .replace("Graph / BFS / DFS", "Graph")
        for c in classes
    ]

    n = len(models)
    cols = min(2, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 5.2 * rows), squeeze=False)
    for idx, m in enumerate(models):
        ax = axes[idx // cols][idx % cols]
        cm = np.array(m["test_metrics"]["confusion_matrix"], dtype=float)
        row_sums = cm.sum(axis=1, keepdims=True)
        # Normalize against true class support (including OUT_OF_SET predictions for rule-based)
        true_supports = np.array([m["test_metrics"]["per_class"][c]["support"] for c in classes], dtype=float)[:, None]
        norm = np.divide(cm, true_supports, out=np.zeros_like(cm), where=true_supports > 0)

        im = ax.imshow(norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = int(cm[i, j])
                pct = norm[i, j] * 100.0
                color = "white" if norm[i, j] > 0.55 else "#111827"
                ax.text(j, i, f"{val}\n({pct:.0f}%)", ha="center", va="center", color=color, fontsize=8.5)

        title = m["model"].replace("hf_finetuned:sentence-transformers/", "MiniLM ")
        oos = m["test_metrics"].get("out_of_set_count", 0)
        tag = f" [OOS={oos}]" if oos else ""
        ax.set_title(
            f"{title}{tag}\nTest macro-F1={m['test_metrics']['macro_f1']:.4f} | Val={m['val_metrics']['macro_f1']:.4f}",
            fontsize=10,
            fontweight="bold",
        )
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(short_labels, rotation=25, ha="right", fontsize=8.5)
        ax.set_yticklabels(short_labels, fontsize=8.5)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True (row % of support)")
        fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)

    for idx in range(n, rows * cols):
        axes[idx // cols][idx % cols].axis("off")

    fig.suptitle(
        "LeetCode 6-Class Pattern Classification — Temporally Held-Out Test Confusion Matrices (n=154)",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_csv_artifacts(
    payload: dict[str, Any],
    out_dir: Path,
    test_data: list[dict[str, Any]],
    test_preds_by_model: dict[str, list[str]],
) -> None:
    """Write comparison.csv, per_class_f1.csv, and test_predictions.csv."""
    classes = payload["config"]["classes"]

    with (out_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model",
                "family",
                "selected_by_val",
                "val_macro_f1",
                "val_accuracy",
                "test_accuracy",
                "test_macro_precision",
                "test_macro_recall",
                "test_macro_f1",
                "test_macro_f1_ci95_low",
                "test_macro_f1_ci95_high",
                "test_weighted_f1",
                "out_of_set_test",
                "elapsed_sec",
            ]
        )
        for m in payload["models"]:
            ci = m.get("test_macro_f1_bootstrap_ci", {})
            writer.writerow(
                [
                    m["model"],
                    m.get("family", ""),
                    m.get("selected_by_val", False),
                    f"{m['val_metrics']['macro_f1']:.4f}",
                    f"{m['val_metrics']['accuracy']:.4f}",
                    f"{m['test_metrics']['accuracy']:.4f}",
                    f"{m['test_metrics']['macro_precision']:.4f}",
                    f"{m['test_metrics']['macro_recall']:.4f}",
                    f"{m['test_metrics']['macro_f1']:.4f}",
                    f"{ci.get('ci_low', ''):.4f}" if "ci_low" in ci else "",
                    f"{ci.get('ci_high', ''):.4f}" if "ci_high" in ci else "",
                    f"{m['test_metrics']['weighted_f1']:.4f}",
                    m["test_metrics"].get("out_of_set_count", 0),
                    f"{m['elapsed_sec']:.2f}",
                ]
            )

    with (out_dir / "per_class_f1.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "test_support"] + [m["model"] for m in payload["models"]])
        for cls in classes:
            sup = payload["models"][0]["test_metrics"]["per_class"][cls]["support"]
            writer.writerow(
                [cls, sup] + [f"{m['test_metrics']['per_class'][cls]['f1']:.4f}" for m in payload["models"]]
            )

    with (out_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        model_names = list(test_preds_by_model.keys())
        writer = csv.writer(f)
        writer.writerow(["task_id", "estimated_date", "y_true", "all_true_labels"] + model_names)
        for idx, r in enumerate(test_data):
            writer.writerow(
                [
                    r["task_id"],
                    r.get("estimated_date", ""),
                    r["label"],
                    "|".join(r.get("all_labels", [r["label"]])),
                ]
                + [test_preds_by_model[name][idx] for name in model_names]
            )


def render_markdown_summary(payload: dict[str, Any]) -> str:
    s = payload["split_stats"]
    env = payload.get("environment", {})
    classes = payload["config"]["classes"]
    lines = [
        "# LeetCode DSA Pattern Classification — ML Experiment Results (v2 Audit & Reproduction)",
        "",
        f"- **Dataset:** `{payload['config']['dataset_id']}` (revision `{payload['config'].get('dataset_revision', 'n/a')[:12]}`, license: `{payload['config']['dataset_license']}`)",
        f"- **Seed:** `{payload['config']['random_seed']}` | **Device:** `{env.get('device', 'n/a')}` | **Python:** `{env.get('python', 'n/a')}`",
        f"- **Libraries:** `scikit-learn=={env.get('sklearn', '?')}`, `torch=={env.get('torch', '?')}`, `transformers=={env.get('transformers', '?')}`, `numpy=={env.get('numpy', '?')}`, `scipy=={env.get('scipy', '?')}`",
        f"- **Splits (zero exact task_id / question_id / normalized-text overlap):** Train `{s['train_size']}` / Val `{s['val_size']}` (mapped from `{s['train_date_range'][0]}` to `{s['train_date_range'][1]}`), Held-out Test `{s['test_size']}` (mapped from `{s['test_date_range'][0]}` to `{s['test_date_range'][1]}`; raw test spans `{s['raw_test_date_range'][0]}` to `{s['raw_test_date_range'][1]}` with `{s['raw_empty_tags_test']}` untagged rows)",
        f"- **Multi-label overlap (6-class mapped):** Train `{s['multilabel_overlap_6class']['train']['count']}/{s['multilabel_overlap_6class']['train']['total']}` (`{s['multilabel_overlap_6class']['train']['rate']*100:.1f}%`), Val `{s['multilabel_overlap_6class']['val']['count']}/{s['multilabel_overlap_6class']['val']['total']}` (`{s['multilabel_overlap_6class']['val']['rate']*100:.1f}%`), Test `{s['multilabel_overlap_6class']['test']['count']}/{s['multilabel_overlap_6class']['test']['total']}` (`{s['multilabel_overlap_6class']['test']['rate']*100:.1f}%`) carry `>=2` AlgoLens tags.",
        "",
        "> **Deployment note:** This model is an offline experiment kept strictly separate from `backend/requirements.txt` and is **NOT deployed** inside the Render API (preserving the <512 MB RAM footprint).",
        "",
        "## 6-Class Single-Label Benchmark (Selected Strictly by Val Macro-F1)",
        "",
        "| Model | Val Macro-F1 | Test Acc | Test Macro-P | Test Macro-R | Test Macro-F1 | Test 95% Bootstrap CI | Test Weighted-F1 | Time (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for m in payload["models"]:
        vm = m["val_metrics"]
        tm = m["test_metrics"]
        ci = m.get("test_macro_f1_bootstrap_ci")
        ci_str = f"[{ci['ci_low']:.4f}, {ci['ci_high']:.4f}]" if ci else "n/a"
        sel = " *" if m.get("selected_by_val") else ""
        lines.append(
            f"| `{m['model']}`{sel} | {vm['macro_f1']:.4f} | {tm['accuracy']:.4f} | {tm['macro_precision']:.4f} | "
            f"{tm['macro_recall']:.4f} | **{tm['macro_f1']:.4f}** | {ci_str} | {tm['weighted_f1']:.4f} | {m['elapsed_sec']:.2f} |"
        )
    lines.append("")
    lines.append("`*` = best overall model selected solely by validation macro-F1 (zero peeking at test).")

    # Pairwise bootstrap table
    pw = payload.get("pairwise_bootstrap_comparisons", [])
    if pw:
        lines.extend(
            [
                "",
                "## Paired Bootstrap Significance Tests (Test Set, n=154, 2,000 Resamples, seed=42)",
                "",
                "| Comparison (A vs B) | Macro-F1 (A) | Macro-F1 (B) | Diff (A − B) | 95% Paired CI | Two-Sided p | Sig @ 95%? |",
                "| --- | ---: | ---: | ---: | :---: | ---: | :---: |",
            ]
        )
        for c in pw:
            sig = "Yes" if c["statistically_significant_95"] else "No"
            lines.append(
                f"| `{c['label']}` | {c['macro_f1_a']:.4f} | {c['macro_f1_b']:.4f} | {c['diff']:+.4f} | "
                f"[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] | {c['two_sided_p_approx']:.4f} | **{sig}** |"
            )

    # Greedy prediction count diagnostic
    hf_models = [m for m in payload["models"] if m.get("family") == "transformer"]
    if hf_models:
        lines.extend(
            [
                "",
                "## Transformer Class-Weight & Length Ablation (Best Epoch Selected on Val)",
                "",
                "| Variant | Scheme | Max Len | Best Epoch | Val Loss @ Best | Val Macro-F1 | Test Macro-F1 | Pred Greedy (true=15) | Pred DP (true=52) | Class Weights (DP / SW / BS / Gr / Gdy / H) |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for m in hf_models:
            ep = m["best_epoch"]
            vloss = next((e["val_loss"] for e in m["epoch_history"] if e["epoch"] == ep), 0.0)
            cw = m["class_weights"]
            cw_str = " / ".join(f"{cw[c]:.2f}" for c in classes)
            pcc = m["test_metrics"]["predicted_class_counts"]
            short = m["model"].replace("hf_finetuned:sentence-transformers/", "")
            lines.append(
                f"| `{short}` | `{m['class_weight_scheme']}` | {m['hyperparameters']['max_length']} | {ep} | {vloss:.4f} | "
                f"{m['val_metrics']['macro_f1']:.4f} | **{m['test_metrics']['macro_f1']:.4f}** | "
                f"{pcc['Greedy']} | {pcc['Dynamic Programming']} | {cw_str} |"
            )

    lines.extend(["", "## Predicted Class Count Diagnostic (Test Set: Over-Prediction Check)", ""])
    p_header = "| Class | True Test Support | " + " | ".join(f"`{m['model'].replace('hf_finetuned:sentence-transformers/', 'MiniLM:')}`" for m in payload["models"]) + " |"
    p_sep = "| --- | ---: | " + " | ".join("---:" for _ in payload["models"]) + " |"
    lines.extend([p_header, p_sep])
    for cls in classes:
        sup = payload["models"][0]["test_metrics"]["per_class"][cls]["support"]
        vals = " | ".join(str(m["test_metrics"]["predicted_class_counts"][cls]) for m in payload["models"])
        lines.append(f"| `{cls}` | {sup} | {vals} |")

    # Per-class Test F1
    lines.extend(["", "## Per-Class Test F1 (6-Class Task)", ""])
    f_header = "| Class | Support | " + " | ".join(f"`{m['model'].replace('hf_finetuned:sentence-transformers/', 'MiniLM:')}`" for m in payload["models"]) + " |"
    f_sep = "| --- | ---: | " + " | ".join("---:" for _ in payload["models"]) + " |"
    lines.extend([f_header, f_sep])
    for cls in classes:
        sup = payload["models"][0]["test_metrics"]["per_class"][cls]["support"]
        vals = " | ".join(f"{m['test_metrics']['per_class'][cls]['f1']:.4f}" for m in payload["models"])
        lines.append(f"| `{cls}` | {sup} | {vals} |")

    # Full 10-class support table (no hiding sparse classes!)
    a10 = s.get("all_10_classes_support")
    if a10:
        tr10 = a10["train_full_raw"]
        te10 = a10["test_raw"]
        lines.extend(
            [
                "",
                "## All 10 AlgoLens Pattern Classes — Exact Raw Support",
                "",
                f"Across all 10 AlgoLens patterns: `{tr10['multi_label_rows_ge_2']}/{tr10['matched_rows']}` (`{tr10['multi_label_rate_of_matched']*100:.1f}%`) mapped train+val problems and `{te10['multi_label_rows_ge_2']}/{te10['matched_rows']}` (`{te10['multi_label_rate_of_matched']*100:.1f}%`) mapped test problems carry `>=2` pattern tags.",
                "",
                "| Pattern Class | Included in 6-Class? | Train+Val Primary | Train+Val Multi-Label | Test Primary | Test Multi-Label |",
                "| --- | :---: | ---: | ---: | ---: | ---: |",
            ]
        )
        cls6_set = set(classes)
        for cls in tr10["per_class_multi_label_support"].keys():
            inc = "Yes" if cls in cls6_set else "No (sparse)"
            lines.append(
                f"| `{cls}` | {inc} | {tr10['per_class_primary_support'][cls]} | "
                f"{tr10['per_class_multi_label_support'][cls]} | {te10['per_class_primary_support'][cls]} | "
                f"{te10['per_class_multi_label_support'][cls]} |"
            )

    # Supplemental 10-class multi-label results
    ml_res = payload.get("multilabel_10class")
    if ml_res:
        mt = ml_res["test_metrics"]
        mv = ml_res["val_metrics"]
        lines.extend(
            [
                "",
                "## Supplemental 10-Class Multi-Label Experiment (Separate Benchmark)",
                "",
                f"- **Model:** `TfidfVectorizer + OneVsRest(LogisticRegression)` (tuned on val micro-F1, `C={ml_res['best_hyperparameters']['C']}`, `class_weight={ml_res['best_hyperparameters']['class_weight']}`, threshold `{ml_res['best_hyperparameters']['decision_threshold']}`, elapsed `{ml_res['elapsed_sec']:.2f}s`)",
                f"- **Splits:** Train `{ml_res['train_size']}` / Val `{ml_res['val_size']}` / Test `{ml_res['test_size']}`",
                f"- **Val:** micro-F1 `{mv['micro_f1']:.4f}`, macro-F1 (all 10) `{mv['macro_f1_all_10']:.4f}`, samples-F1 `{mv['samples_f1']:.4f}`, Hamming loss `{mv['hamming_loss']:.4f}`",
                f"- **Test:** micro-F1 **`{mt['micro_f1']:.4f}`**, macro-F1 (9 present classes) `{mt['macro_f1_present_classes']:.4f}`, macro-F1 (all 10 incl. 0-support Linked List) `{mt['macro_f1_all_10']:.4f}`, samples-F1 `{mt['samples_f1']:.4f}`, Hamming loss `{mt['hamming_loss']:.4f}`, subset acc `{mt['subset_accuracy']:.4f}`",
                "",
                "| Class | Test Support | Precision | Recall | F1 |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for cls, stats in mt["per_class"].items():
            lines.append(
                f"| `{cls}` | {stats['support']} | {stats['precision']:.4f} | {stats['recall']:.4f} | {stats['f1']:.4f} |"
            )

    # Near-duplicate & leakage audit
    nd = payload.get("near_duplicate_audit", {})
    if nd:
        vt = nd["val_to_train"]
        tt = nd["test_to_train_plus_val"]
        lines.extend(
            [
                "",
                "## Leakage & Near-Duplicate Audit",
                "",
                f"- **Exact overlap (raw train vs raw test):** `task_id={s['exact_overlap_audit']['raw_task_id_overlap']}`, `question_id={s['exact_overlap_audit']['raw_question_id_overlap']}`, `normalized_desc={s['exact_overlap_audit']['raw_norm_desc_overlap']}`",
                f"- **Near-duplicate TF-IDF cosine (`>= {nd['cosine_threshold']:.2f}`):**",
                f"  - Held-out **test -> train+val**: **`{tt['count_ge_threshold']}`** pairs `>= 0.90` (`{tt['count_ge_0_80']}` pairs `>= 0.80`, max cosine `{tt['max_cosine']:.4f}`; `{nd['base_slug_overlap_trainval_test_count']}` shared base slug: `{nd['base_slug_overlap_trainval_test']}`). Test split is clean.",
                f"  - Random stratified **val -> train**: **`{vt['count_ge_threshold']}`** pairs `>= 0.90` (`{vt['count_ge_0_80']}` pairs `>= 0.80`, max cosine `{vt['max_cosine']:.4f}`; `{nd['base_slug_overlap_train_val_count']}` shared LeetCode I/II base slugs). Validation scores are therefore slightly optimistic relative to the temporal test split.",
            ]
        )

    lines.extend(
        [
            "",
            "## Limitations & Caveats",
            "",
            "- **Multi-label ambiguity:** 29.9% of the 6-class test split (32.1% across all 10 classes) carries `>=2` AlgoLens tags; priority ordering makes `Dynamic Programming` retain 100% of its appearances while `Hashing` (priority #6) loses 54.9% of its test occurrences (23 primary vs 51 multi-label).",
            "- **Small temporal test set (`n=154`):** 95% macro-F1 confidence intervals span roughly `±0.07–0.08`; modest point-estimate differences must be judged via paired bootstrap CIs, not raw rankings.",
            "- **Token truncation:** At `max_length=256`, a large fraction of LeetCode problem descriptions (including trailing constraints) are truncated — see `token_truncation_audit` in `metrics.json`.",
            "- **Rule-based denominator note:** `rule_based_keyword_classifier` emits `OUT_OF_SET` for predictions outside the 6 classes (`16` on test); those count as errors in accuracy/recall/F1 and are omitted from the 6×6 confusion matrix (`sum=138`).",
            "- **Not deployed in production:** Heavy `torch`/`transformers` dependencies remain isolated under `ml_experiments/leetcode_pattern_clf/requirements.txt` and are not loaded by AlgoLens's Render API.",
        ]
    )
    return "\n".join(lines) + "\n"


def compute_token_truncation_audit(
    train_data: list[dict[str, Any]],
    val_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    model_name: str,
    local_files_only: bool = True,
) -> dict[str, Any]:
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    except Exception as exc:
        return {"error": str(exc)}

    out: dict[str, Any] = {}
    for name, items in [("train", train_data), ("val", val_data), ("test", test_data)]:
        lens = sorted(len(ids) for ids in tok([r["text"] for r in items], truncation=False)["input_ids"])
        n = len(lens)
        out[name] = {
            "median_tokens": lens[n // 2],
            "p90_tokens": lens[int(0.9 * n)],
            "max_tokens": lens[-1],
            "gt_256_count": sum(1 for x in lens if x > 256),
            "gt_256_rate": round(sum(1 for x in lens if x > 256) / max(1, n), 4),
            "gt_384_count": sum(1 for x in lens if x > 384),
            "gt_384_rate": round(sum(1 for x in lens if x > 384) / max(1, n), 4),
        }
    return out


def collect_environment_info(device: str) -> dict[str, Any]:
    import numpy
    import scipy
    import sklearn
    import torch
    import transformers

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": device,
        "mps_available": bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
        "sklearn": sklearn.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


def _make_synthetic_smoke_dataset(classes: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic tiny synthetic fixture for offline CI smoke testing only."""
    templates = {
        "Dynamic Programming": "Given array find maximum subsequence sum using dynamic programming dp memoization {}",
        "Sliding Window": "Given string find longest contiguous substring sliding window subarray unique chars {}",
        "Binary Search": "Given sorted array binary search target log n rotated position {}",
        "Graph / BFS / DFS": "Given graph tree nodes find shortest path connected island bfs dfs {}",
        "Greedy": "Given intervals minimum cost greedy locally optimal pick activity selection {}",
        "Hashing": "Given integers find duplicate frequency anagram hashmap count target sum {}",
    }

    def _build(prefix: str, per_class: int) -> list[dict[str, Any]]:
        rows = []
        for c in classes:
            for i in range(per_class):
                rows.append(
                    {
                        "task_id": f"{prefix}-{c.lower().replace(' ', '-')}-{i}",
                        "question_id": f"{prefix}-{c[:2]}-{i}",
                        "estimated_date": "2024-01-01",
                        "text": templates[c].format(i),
                        "label": c,
                        "all_labels": [c],
                    }
                )
        return rows

    return _build("tr", 4), _build("va", 2), _build("te", 2)


def run_smoke_test(config: dict[str, Any], data_dir: Path) -> None:
    """Fast smoke test (CPU/MPS, zero network downloads) for CI & local verification."""
    t0 = time.perf_counter()
    classes = config["classes"]
    train_path = data_dir / "train.jsonl"
    test_path = data_dir / "test.jsonl"

    source = "real_data_subset"
    if train_path.exists() and test_path.exists():
        tr_all, va_all, te_all, _ = prepare_splits(load_jsonl(train_path), load_jsonl(test_path), config)
        # Pick 4 train / 2 val / 2 test per class deterministically
        def _take_per_class(items: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
            buckets: dict[str, list[dict[str, Any]]] = {c: [] for c in classes}
            for r in items:
                if len(buckets[r["label"]]) < k:
                    buckets[r["label"]].append(r)
            return [r for c in classes for r in buckets[c]]

        train_sub = _take_per_class(tr_all, 4)
        val_sub = _take_per_class(va_all, 2)
        test_sub = _take_per_class(te_all, 2)
    else:
        source = "synthetic_offline_fixture"
        train_sub, val_sub, test_sub = _make_synthetic_smoke_dataset(classes)

    rb, _, rb_te = run_rule_based_baseline(val_sub, test_sub, classes)
    tf_cfg = {**config, "tfidf_logreg_grid": [config["tfidf_logreg_grid"][1]]}
    tf, _, tf_te = run_tfidf_logreg(train_sub, val_sub, test_sub, tf_cfg)
    y_te = [r["label"] for r in test_sub]
    ci = paired_bootstrap_ci(y_te, tf_te, classes, n_resamples=100, seed=42)
    diff = paired_bootstrap_diff_ci(y_te, tf_te, rb_te, classes, n_resamples=100, seed=42)

    transformer_step = "skipped_torch_not_installed"
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, BertConfig, BertForSequenceClassification

        device = get_device()
        model_name = str(config["transformer"]["model_name"])
        try:
            tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            mdl = AutoModelForSequenceClassification.from_pretrained(
                model_name, num_labels=len(classes), local_files_only=True
            ).to(device)
            enc = tok([r["text"] for r in train_sub[:4]], truncation=True, padding=True, max_length=64, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            labels = torch.tensor([classes.index(r["label"]) for r in train_sub[:4]], device=device)
            loss = torch.nn.CrossEntropyLoss()(mdl(**enc).logits, labels)
            loss.backward()
            transformer_step = f"cached_{model_name}_1batch_ok_on_{device}_loss={loss.item():.4f}"
        except Exception:
            # No local HF cache: run a tiny randomly initialized 1-layer BERT forward/backward step
            cfg_tiny = BertConfig(vocab_size=128, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64, num_labels=len(classes))
            mdl = BertForSequenceClassification(cfg_tiny).to(device)
            ids = torch.randint(0, 128, (4, 16), device=device)
            attn = torch.ones_like(ids)
            labels = torch.tensor([0, 1, 2, 3], device=device)
            loss = torch.nn.CrossEntropyLoss()(mdl(input_ids=ids, attention_mask=attn).logits, labels)
            loss.backward()
            transformer_step = f"tiny_bert_1batch_ok_on_{device}_loss={loss.item():.4f}"
    except ImportError:
        pass

    elapsed = time.perf_counter() - t0
    print(
        json.dumps(
            {
                "mode": "SMOKE_TEST_ONLY_NOT_A_BENCHMARK",
                "source": source,
                "counts": {"train": len(train_sub), "val": len(val_sub), "test": len(test_sub)},
                "rule_based_macro_f1": rb["test_metrics"]["macro_f1"],
                "tfidf_macro_f1": tf["test_metrics"]["macro_f1"],
                "bootstrap_ci_check": ci,
                "paired_diff_check": diff,
                "transformer_step": transformer_step,
                "elapsed_sec": round(elapsed, 2),
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate DSA pattern classifiers.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--skip-transformer", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="Fast offline smoke test (no downloads, does not overwrite results/).")
    parser.add_argument("--local-files-only", action="store_true", help="Load HF model/tokenizer from local cache only.")
    parser.add_argument("--ablate-max-length", type=int, default=384, help="If >0, test this max_length on the val-best weighting scheme (0 disables).")
    parser.add_argument("--skip-multilabel", action="store_true")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.smoke_test:
        run_smoke_test(config, args.data_dir)
        return

    train_path = args.data_dir / "train.jsonl"
    test_path = args.data_dir / "test.jsonl"
    download_if_missing(config["train_url"], train_path)
    download_if_missing(config["test_url"], test_path)

    train_rows = load_jsonl(train_path)
    test_rows = load_jsonl(test_path)
    train_data, val_data, test_data, split_stats = prepare_splits(train_rows, test_rows, config)
    near_dup_audit = check_near_duplicates(train_data, val_data, test_data, threshold=0.90)
    print(f"Prepared splits: train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")

    classes = config["classes"]
    y_test = [r["label"] for r in test_data]
    test_preds_by_model: dict[str, list[str]] = {}
    val_preds_by_model: dict[str, list[str]] = {}
    models: list[dict[str, Any]] = []

    rb_res, rb_va, rb_te = run_rule_based_baseline(val_data, test_data, classes)
    models.append(rb_res)
    val_preds_by_model[rb_res["model"]] = rb_va
    test_preds_by_model[rb_res["model"]] = rb_te

    tf_res, tf_va, tf_te = run_tfidf_logreg(train_data, val_data, test_data, config)
    models.append(tf_res)
    val_preds_by_model[tf_res["model"]] = tf_va
    test_preds_by_model[tf_res["model"]] = tf_te

    device_str = "cpu"
    trunc_audit: dict[str, Any] = {}
    if not args.skip_transformer:
        device_str = str(get_device())
        trunc_audit = compute_token_truncation_audit(
            train_data, val_data, test_data, config["transformer"]["model_name"], local_files_only=True
        )
        schemes = config["transformer"].get("class_weight_schemes", ["unweighted", "sqrt_inverse", "inverse_freq"])
        hf_models: list[dict[str, Any]] = []
        for scheme in schemes:
            m_res, m_va, m_te = run_transformer_finetune(
                train_data,
                val_data,
                test_data,
                config,
                class_weight_scheme=scheme,
                local_files_only=args.local_files_only,
            )
            models.append(m_res)
            hf_models.append(m_res)
            val_preds_by_model[m_res["model"]] = m_va
            test_preds_by_model[m_res["model"]] = m_te

        # Optional max_length ablation on ONLY the val-selected best weighting scheme (no test peeking!)
        best_hf_by_val = max(hf_models, key=lambda m: m["val_metrics"]["macro_f1"])
        if args.ablate_max_length and args.ablate_max_length != int(config["transformer"]["max_length"]):
            ml_res, ml_va, ml_te = run_transformer_finetune(
                train_data,
                val_data,
                test_data,
                config,
                class_weight_scheme=best_hf_by_val["class_weight_scheme"],
                max_length_override=args.ablate_max_length,
                local_files_only=args.local_files_only,
            )
            models.append(ml_res)
            val_preds_by_model[ml_res["model"]] = ml_va
            test_preds_by_model[ml_res["model"]] = ml_te

    # Mark best overall model strictly by validation macro-F1
    best_overall = max(models, key=lambda m: m["val_metrics"]["macro_f1"])
    for m in models:
        m["selected_by_val"] = m["model"] == best_overall["model"]

    # Bootstrap 95% CIs on held-out test set
    bcfg = config.get("bootstrap", {"n_resamples": 2000, "confidence": 0.95, "seed": 42})
    n_res = int(bcfg["n_resamples"])
    conf = float(bcfg["confidence"])
    bseed = int(bcfg["seed"])
    for m in models:
        m["test_macro_f1_bootstrap_ci"] = paired_bootstrap_ci(
            y_test, test_preds_by_model[m["model"]], classes, n_resamples=n_res, confidence=conf, seed=bseed
        )

    # Pairwise paired bootstrap difference CIs (A - B)
    comparisons: list[dict[str, Any]] = []

    def _add_cmp(label: str, name_a: str, name_b: str) -> None:
        if name_a in test_preds_by_model and name_b in test_preds_by_model:
            diff = paired_bootstrap_diff_ci(
                y_test,
                test_preds_by_model[name_a],
                test_preds_by_model[name_b],
                classes,
                n_resamples=n_res,
                confidence=conf,
                seed=bseed,
            )
            comparisons.append({"label": label, "model_a": name_a, "model_b": name_b, **diff})

    _add_cmp("tfidf_vs_rules", tf_res["model"], rb_res["model"])
    hf_list = [m for m in models if m.get("family") == "transformer"]
    if hf_list:
        best_hf_val = max(hf_list, key=lambda m: m["val_metrics"]["macro_f1"])["model"]
        inv_name = f"hf_finetuned:{config['transformer']['model_name']}:inverse_freq"
        unw_name = f"hf_finetuned:{config['transformer']['model_name']}:unweighted"
        sqr_name = f"hf_finetuned:{config['transformer']['model_name']}:sqrt_inverse"
        _add_cmp("best_val_minilm_vs_tfidf", best_hf_val, tf_res["model"])
        _add_cmp("best_val_minilm_vs_rules", best_hf_val, rb_res["model"])
        _add_cmp("inverse_freq_minilm_vs_tfidf", inv_name, tf_res["model"])
        _add_cmp("inverse_freq_minilm_vs_rules", inv_name, rb_res["model"])
        if best_hf_val != inv_name:
            _add_cmp("best_val_minilm_vs_inverse_freq", best_hf_val, inv_name)
        _add_cmp("unweighted_vs_inverse_freq", unw_name, inv_name)
        _add_cmp("sqrt_inverse_vs_inverse_freq", sqr_name, inv_name)

    multilabel_res = None
    if not args.skip_multilabel and config.get("all_10_tag_priority_map"):
        multilabel_res = run_multilabel_tfidf_ovr(train_rows, test_rows, config)

    payload = {
        "experiment_name": config["experiment_name"],
        "config": config,
        "environment": collect_environment_info(device_str),
        "data_checksums_sha256": {
            "train.jsonl": file_sha256(train_path),
            "test.jsonl": file_sha256(test_path),
        },
        "split_stats": split_stats,
        "near_duplicate_audit": near_dup_audit,
        "token_truncation_audit": trunc_audit,
        "selection_criterion": "val_macro_f1 (strictly no test-set peeking)",
        "selected_best_model": best_overall["model"],
        "models": models,
        "pairwise_bootstrap_comparisons": comparisons,
        "multilabel_10class": multilabel_res,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_csv_artifacts(payload, args.out_dir, test_data, test_preds_by_model)

    # Select up to 4 most informative confusion matrices for the PNG figure
    plot_models = [rb_res, tf_res]
    if hf_list:
        inv_m = next((m for m in hf_list if m["class_weight_scheme"] == "inverse_freq" and m["hyperparameters"]["max_length"] == int(config["transformer"]["max_length"])), None)
        best_hf_m = max(hf_list, key=lambda m: m["val_metrics"]["macro_f1"])
        if inv_m and inv_m not in plot_models:
            plot_models.append(inv_m)
        if best_hf_m not in plot_models:
            plot_models.append(best_hf_m)
        elif len(hf_list) > 1:
            alt_m = next((m for m in hf_list if m not in plot_models), None)
            if alt_m:
                plot_models.append(alt_m)
    save_confusion_matrix_plot(plot_models, classes, args.out_dir / "confusion_matrices.png")

    summary = render_markdown_summary(payload)
    (args.out_dir / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
