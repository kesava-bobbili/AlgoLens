# AlgoLens RAG Retrieval Evaluation Summary

- **Dataset:** `eval/rag/eval_dataset.json` (67 answerable + 10 unanswerable = 77 total)
- **Corpus:** `eval/rag/corpus` (22 docs -> 56 chunks via `RecursiveCharacterTextSplitter(900, 160)`)
- **Formats:** `.csv` (1), `.json` (1), `.md` (17), `.pdf` (1), `.py` (1), `.txt` (1)
- **Top-K / Fetch-K:** `top_k=5`, `fetch_k=20` (document-level metrics deduplicate chunk hits by filename before cutoff)
- **Unanswerable separation:** All `10` unanswerable queries are **excluded** from Recall@k / Hit@k / MRR@k denominators.

## Overall Retrieval Comparison (Answerable Queries Only)

| Retriever | Status | Recall@1 | Recall@5 | Hit@5 | Doc MRR@5 | Chunk MRR@5 | Index (ms) | Query p50 (ms) | Query p95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `onnx-minilm-l6-v2` | prod | 0.6940 | 0.9925 | 1.0000 | 0.8662 | 0.8557 | 1540.8 | 76.35 | 79.08 |
| `lexical-hash-384` | prod | 0.5672 | 0.8955 | 0.9254 | 0.7617 | 0.7537 | 38.4 | 0.77 | 0.83 |
| `bm25-lexical` | baseline | 0.7910 | 0.9776 | 0.9851 | 0.9246 | 0.9216 | 1.9 | 0.09 | 0.13 |
| `hybrid-rrf` | research* | 0.7761 | 1.0000 | 1.0000 | 0.9234 | 0.9204 | 1542.7 | 76.46 | 77.66 |

> *`hybrid-rrf` (`rrf_k=60`, fusing `onnx-minilm-l6-v2` + `bm25-lexical`) is an **offline research candidate only** and is NOT wired into AlgoLens production `RAGService`. Timing uses `time.perf_counter()` over a single pass of answerable queries after 2 unmeasured warmup queries.*

## Per-Category Breakdown

| Retriever | Category | Count | Recall@1 | Recall@5 | Hit@5 | AllFound@5 | Doc MRR@5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `onnx-minilm-l6-v2` | `ambiguous` | 6 | 0.3333 | 0.9167 | 1.0000 | 0.8333 | 0.8056 |
| `onnx-minilm-l6-v2` | `architecture` | 6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `onnx-minilm-l6-v2` | `difficult_terminology` | 8 | 0.7500 | 1.0000 | 1.0000 | 1.0000 | 0.8750 |
| `onnx-minilm-l6-v2` | `direct_lookup` | 10 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `onnx-minilm-l6-v2` | `multi_doc` | 8 | 0.4375 | 1.0000 | 1.0000 | 1.0000 | 0.9375 |
| `onnx-minilm-l6-v2` | `paraphrase` | 29 | 0.6552 | 1.0000 | 1.0000 | 1.0000 | 0.7828 |
| `lexical-hash-384` | `ambiguous` | 6 | 0.3333 | 0.7500 | 0.8333 | 0.6667 | 0.7500 |
| `lexical-hash-384` | `architecture` | 6 | 0.3333 | 1.0000 | 1.0000 | 1.0000 | 0.6111 |
| `lexical-hash-384` | `difficult_terminology` | 8 | 0.7500 | 1.0000 | 1.0000 | 1.0000 | 0.8063 |
| `lexical-hash-384` | `direct_lookup` | 10 | 0.7000 | 1.0000 | 1.0000 | 1.0000 | 0.8500 |
| `lexical-hash-384` | `multi_doc` | 8 | 0.5000 | 0.8125 | 1.0000 | 0.6250 | 1.0000 |
| `lexical-hash-384` | `paraphrase` | 29 | 0.5862 | 0.8621 | 0.8621 | 0.8621 | 0.6868 |
| `bm25-lexical` | `ambiguous` | 6 | 0.3333 | 0.9167 | 1.0000 | 0.8333 | 0.8333 |
| `bm25-lexical` | `architecture` | 6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `bm25-lexical` | `difficult_terminology` | 8 | 0.8750 | 1.0000 | 1.0000 | 1.0000 | 0.9375 |
| `bm25-lexical` | `direct_lookup` | 10 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `bm25-lexical` | `multi_doc` | 8 | 0.5000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `bm25-lexical` | `paraphrase` | 29 | 0.8276 | 0.9655 | 0.9655 | 0.9655 | 0.8776 |
| `hybrid-rrf` | `ambiguous` | 6 | 0.4167 | 1.0000 | 1.0000 | 1.0000 | 0.8889 |
| `hybrid-rrf` | `architecture` | 6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `hybrid-rrf` | `difficult_terminology` | 8 | 0.7500 | 1.0000 | 1.0000 | 1.0000 | 0.8750 |
| `hybrid-rrf` | `direct_lookup` | 10 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `hybrid-rrf` | `multi_doc` | 8 | 0.4375 | 1.0000 | 1.0000 | 1.0000 | 0.9375 |
| `hybrid-rrf` | `paraphrase` | 29 | 0.8276 | 1.0000 | 1.0000 | 1.0000 | 0.8977 |

## Unanswerable Queries (Evaluated Separately)

| Retriever | Score Scale | Ans p50/max | Unans p50/max | Reject @0.05 (or 0.0) | False-Reject @0.05 | AUROC |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `onnx-minilm-l6-v2` | cosine [0,1] | 0.539/0.711 | 0.219/0.416 | 0.00% | 0.00% | 0.9716 |
| `lexical-hash-384` | cosine [0,1] | 0.261/0.639 | 0.145/0.214 | 0.00% | 0.00% | 0.8881 |
| `bm25-lexical` | okapi_bm25 [0,inf) | 17.022/45.712 | 5.648/10.872 | 0.00% (score==0) | n/a | 0.9746 |
| `hybrid-rrf` | rrf [0,0.0328] | 0.033/0.033 | 0.032/0.033 | n/a (rank) | n/a | 0.9381 |

## Cosine Threshold Sensitivity (`onnx-minilm-l6-v2` & `lexical-hash-384`)

| Retriever | Threshold | Unanswerable Reject Rate | Answerable False-Reject Rate |
| --- | ---: | ---: | ---: |
| `onnx-minilm-l6-v2` | 0.05 | 0.00% | 0.00% |
| `onnx-minilm-l6-v2` | 0.12 | 20.00% | 0.00% |
| `onnx-minilm-l6-v2` | 0.14 | 30.00% | 0.00% |
| `onnx-minilm-l6-v2` | 0.15 | 30.00% | 0.00% |
| `onnx-minilm-l6-v2` | 0.25 | 70.00% | 0.00% |
| `onnx-minilm-l6-v2` | 0.32 | 80.00% | 2.99% |
| `onnx-minilm-l6-v2` | 0.35 | 80.00% | 5.97% |
| `onnx-minilm-l6-v2` | 0.50 | 100.00% | 37.31% |
| `lexical-hash-384` | 0.05 | 0.00% | 0.00% |
| `lexical-hash-384` | 0.12 | 10.00% | 2.99% |
| `lexical-hash-384` | 0.14 | 40.00% | 4.48% |
| `lexical-hash-384` | 0.15 | 60.00% | 5.97% |
| `lexical-hash-384` | 0.25 | 100.00% | 40.30% |
| `lexical-hash-384` | 0.32 | 100.00% | 67.16% |
| `lexical-hash-384` | 0.35 | 100.00% | 73.13% |
| `lexical-hash-384` | 0.50 | 100.00% | 95.52% |

## Mode-Aware Cosine Threshold Calibration (Dev vs Frozen Holdout)

- **Dev (in-sample calibration):** `eval/rag/eval_dataset.json` (67 ans + 10 unans)
- **Holdout (out-of-sample, frozen before tuning):** `eval/rag/threshold_holdout.json` (16 ans + 16 unans)
- **Selection rule (dev ONLY):** minimize `FAR` subject to `FRR <= max_frr` (tie-break: lowest threshold for safety margin).

| Retriever | Policy | Threshold | Split | FRR (ans < t) | FRR 95% CI | FAR (unans >= t) | FAR 95% CI | Reject Rate |
| --- | --- | ---: | --- | ---: | --- | ---: | --- | ---: |
| `onnx-minilm-l6-v2` | baseline | 0.05 | dev (in-sample) | 0.00% (0/67) | [0.00, 0.05] | 100.00% (10/10) | [0.72, 1.00] | 0.00% |
| `onnx-minilm-l6-v2` | baseline | 0.05 | **holdout (OOS)** | 0.00% (0/16) | [0.00, 0.19] | 100.00% (16/16) | [0.81, 1.00] | 0.00% |
| `onnx-minilm-l6-v2` | prod (`max_frr=0`) | 0.25 | dev (in-sample) | 0.00% (0/67) | [0.00, 0.05] | 30.00% (3/10) | [0.11, 0.60] | 70.00% |
| `onnx-minilm-l6-v2` | prod (`max_frr=0`) | 0.25 | **holdout (OOS)** | 0.00% (0/16) | [0.00, 0.19] | 37.50% (6/16) | [0.18, 0.61] | 62.50% |
| `onnx-minilm-l6-v2` | sens (`max_frr=0.05`) | 0.32 | dev (in-sample) | 2.99% (2/67) | [0.01, 0.10] | 20.00% (2/10) | [0.06, 0.51] | 80.00% |
| `onnx-minilm-l6-v2` | sens (`max_frr=0.05`) | 0.32 | **holdout (OOS)** | 0.00% (0/16) | [0.00, 0.19] | 18.75% (3/16) | [0.07, 0.43] | 81.25% |
| `lexical-hash-384` | baseline | 0.05 | dev (in-sample) | 0.00% (0/67) | [0.00, 0.05] | 100.00% (10/10) | [0.72, 1.00] | 0.00% |
| `lexical-hash-384` | baseline | 0.05 | **holdout (OOS)** | 0.00% (0/16) | [0.00, 0.19] | 100.00% (16/16) | [0.81, 1.00] | 0.00% |
| `lexical-hash-384` | prod (`max_frr=0`) | 0.05 | dev (in-sample) | 0.00% (0/67) | [0.00, 0.05] | 100.00% (10/10) | [0.72, 1.00] | 0.00% |
| `lexical-hash-384` | prod (`max_frr=0`) | 0.05 | **holdout (OOS)** | 0.00% (0/16) | [0.00, 0.19] | 100.00% (16/16) | [0.81, 1.00] | 0.00% |
| `lexical-hash-384` | sens (`max_frr=0.05`) | 0.14 | dev (in-sample) | 4.48% (3/67) | [0.02, 0.12] | 60.00% (6/10) | [0.31, 0.83] | 40.00% |
| `lexical-hash-384` | sens (`max_frr=0.05`) | 0.14 | **holdout (OOS)** | 6.25% (1/16) | [0.01, 0.28] | 62.50% (10/16) | [0.39, 0.82] | 37.50% |

> **Sample-size & near-miss caveat:** Holdout contains 16 answerable and 16 unanswerable queries (8 off-domain + 8 in-domain near-misses); Wilson 95% CIs are wide. Short-circuit gating cleanly blocks low-score **off-domain** misses, while high-similarity **in-domain near-misses** (e.g., Raft, Paxos, Bloom filter/HyperLogLog formulas) still require the LangGraph LLM relevance grader.

## Why BM25 Can Beat Dense MiniLM Here (and Retrieval vs Faithfulness)

- On a compact 22-doc technical corpus with distinctive jargon (`bisect_left`, `heapq.heapify`, `MAX_STEPS`, `diag1`, `DisjointSetUnion`, `SSTables`), exact-term weighting (BM25 IDF) cleanly separates docs without compressing nuanced technical tokens into a general-purpose 384-dim sentence vector.
- Dense `all-MiniLM-L6-v2` excels when queries use synonyms/paraphrases with zero lexical overlap, and provides calibrated cosine similarity scores in `[0, 1]` that support threshold gating (unlike unbounded BM25 or rank-based RRF).
- **Retrieval metrics != answer faithfulness.** High Recall@5 only means the relevant document appeared in top-5; live Groq LLM grading, citation accuracy, and hallucination resistance are NOT measured here (see `evaluate_answers.py` for offline deterministic citation/fallback checks).

## Limitations

- Corpus contains 22 curated DSA/architecture/system-design docs across 6 formats (56 chunks); larger noisy production corpora typically widen the semantic gap.
- `multi_doc` Recall@1 is mathematically bounded by `1 / len(relevant_docs)` (e.g., `0.50` for 2-doc questions).
- Live HuggingFace Inference Router and live Groq API were NOT called offline (`onnx-minilm-l6-v2` uses the cached local ONNX `all-MiniLM-L6-v2` runtime).
