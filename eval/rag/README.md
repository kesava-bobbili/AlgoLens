# AlgoLens RAG Benchmark & Offline Answer-Quality Evaluation

Reproducible, zero-cost, offline evaluation suite for AlgoLens's Retrieval-Augmented Generation (RAG) pipeline (`backend/app/services/rag_service.py` and `backend/app/services/graph_workflow.py`). Makes **zero live Groq or HuggingFace API calls**.

## Architecture

```mermaid
flowchart LR
    C["22 Multi-Format Corpus Docs\n(.md, .py, .csv, .txt, .json, .pdf)"] --> E["RAGService._extract_text()\n+ _normalize_text()"]
    E --> S["RecursiveCharacterTextSplitter\n(chunk_size=900, overlap=160)"]
    S --> CH["56 Shared Chunks"]
    CH --> R1["onnx-minilm-l6-v2\n(ChromaDB cosine, thr=0.25*)"]
    CH --> R2["lexical-hash-384\n(blake2b fallback, thr=0.05*)"]
    CH --> R3["bm25-lexical\n(Okapi BM25 baseline)"]
    CH --> R4["hybrid-rrf**\n(MiniLM + BM25, rrf_k=60)"]
    Q["77 Dev Queries\n(67 ans | 10 unans)"] --> R1 & R2 & R3 & R4
    H["32 Frozen Holdout Queries\n(16 ans | 16 unans)"] --> R1 & R2
    R1 & R2 & R3 & R4 --> M["Retrieval Metrics +\nDev-Selected / Holdout FRR & FAR"]
    F["answer_eval_fixtures.json\n+ Runtime Safety Checks"] --> A["evaluate_answers.py\n(Citations, Mode-Aware Routing, Safety)"]
```

> *\*Mode-aware cosine short-circuit thresholds in `graph_workflow.py` (`DEFAULT_MIN_SCORE_BY_MODE`): `0.25` for `hf-minilm` / `local-minilm`, `0.05` for `lexical-hash` and unknown default. Selected strictly on `dev` (`max_frr=0.00`) and evaluated out-of-sample on `threshold_holdout.json`.*
> *\*\*`hybrid-rrf` is an **offline research candidate only** and is **NOT wired into AlgoLens production `RAGService`**.*

## Files

| Path | Purpose |
| --- | --- |
| `config.json` | Benchmark config (`top_k=5`, `fetch_k_min=20`, chunking, BM25/RRF params, mode thresholds, selection rule, category definitions) |
| `corpus/` | 22 curated multi-format docs (`.md`×17, `.py`×1, `.csv`×1, `.txt`×1, `.json`×1, `.pdf`×1) → 56 chunks |
| `eval_dataset.json` | 77 audited `dev` queries: 67 answerable across 6 categories + 10 unanswerable (strictly separated; used for threshold selection) |
| `threshold_holdout.json` | 32 frozen unseen holdout queries (16 answerable + 8 off-domain unanswerable + 8 in-domain near-misses) — NEVER used to select thresholds |
| `evaluate_rag.py` | Fair 4-retriever comparison + disjoint `dev`-vs-`holdout` FRR/FAR calibration with Wilson 95% CIs and strict integrity/leakage checks |
| `answer_eval_fixtures.json` | 12 human-reviewed offline fixtures (citation validity, grounding negatives, mode-aware LangGraph routing, LLM outage handling) |
| `evaluate_answers.py` | Offline citation, mode-aware LangGraph routing, grounding-heuristic, and `RAGService` runtime safety checks |
| `results/rag_eval_results.json` | Full per-query retrieval results, category breakdowns, timings, unanswerable distributions, and dev-vs-holdout threshold calibration |
| `results/rag_eval_summary.md` | Generated retrieval & threshold-calibration summary report |
| `results/answer_eval_results.json` | Full fixture and runtime safety results |
| `results/answer_eval_summary.md` | Generated offline answer/safety summary report |

## Reproducible Setup & Exact Commands (Clean Checkout)

```bash
# Requires Python 3.11+ (verified locally on Python 3.14.5; CI/Dockerfile target 3.11)
python3 -m venv backend/.venv
source backend/.venv/bin/activate
pip install -r backend/requirements.txt -r backend/requirements-dev.txt

# 1. Run retrieval benchmark + dev-vs-holdout threshold calibration (offline local ONNX MiniLM)
#    First run of DefaultEmbeddingFunction downloads ~80MB all-MiniLM-L6-v2 ONNX weights to Chroma's cache.
python eval/rag/evaluate_rag.py

# 2. Fast CI subset (zero ONNX model download required)
python eval/rag/evaluate_rag.py --retrievers lexical-hash-384 bm25-lexical

# 3. Run offline answer-quality, citation, mode-aware routing & safety checks (zero Groq calls)
python eval/rag/evaluate_answers.py

# 4. Run unit tests covering RAGService, LangGraph workflow, and eval pipeline
cd backend && pytest tests/test_rag_service.py tests/test_graph_workflow.py tests/test_rag_eval.py -v
```

## Evaluation Methodology by Category

All retrievers run on the **exact same 56 chunks**, **exact same query strings** (`relevant_docs` and `expected_answer_criteria` are strictly withheld), and **exact same candidate pool (`fetch_k=20`)** before document-level deduplication to `top_k=5`.

| Category | Dev Count | Definition & Scoring Rule |
| --- | ---: | --- |
| `direct_lookup` | 10 | Exact terminology / factual lookup anchored in a single doc (`Recall@1`, `Recall@5`, `Hit@5`, `MRR@5`). |
| `paraphrase` | 29 | Semantic phrasing avoiding exact corpus keywords. |
| `multi_doc` | 8 | Synthesis queries genuinely requiring ≥ 2 distinct docs. Because `Recall@1` is bounded by `1 / len(relevant_docs)` (`0.50` for 2-doc questions), `AllFound@5` is also reported. |
| `difficult_terminology` | 8 | Code identifiers, bitwise/math formulas, specialized jargon, and Python templates. |
| `ambiguous` | 6 | Intentionally underspecified queries with ≥ 2 plausible relevant docs; evaluated with any-relevant `Hit@1`/`Hit@5`/`MRR@5` alongside `Recall@k`. |
| `architecture` | 6 | AlgoLens internals grounded in `10_algolens_rag_architecture.md`. |
| `unanswerable` | 10 | 5 off-domain + 5 tricky in-domain near-misses. **Strictly excluded from Recall@k / Hit@k / MRR@k denominators** and evaluated separately via FRR/FAR, threshold rejection rate, and AUROC. |

**Timing method:** `time.perf_counter()` over a single timed pass of the `67` answerable queries after `2` unmeasured warmup queries. (`index_ms` includes embedding + ChromaDB add; `hybrid-rrf` sums MiniLM + BM25 index times and measures full fused query latency end-to-end.)

## Fresh Results (`eval/rag/results/`)

### Retrieval Comparison (67 Answerable Dev Queries Only; 22 Docs → 56 Chunks)

| Retriever | Status | Recall@1 | Recall@5 | Hit@5 | Doc MRR@5 | Chunk MRR@5 | Index (ms) | Query p50 (ms) | Query p95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `onnx-minilm-l6-v2` | prod | 0.6940 | 0.9925 | 1.0000 | 0.8662 | 0.8557 | 1540.8 | 76.35 | 79.08 |
| `lexical-hash-384` | prod fallback | 0.5672 | 0.8955 | 0.9254 | 0.7617 | 0.7537 | 38.4 | 0.77 | 0.83 |
| `bm25-lexical` | baseline | 0.7910 | 0.9776 | 0.9851 | 0.9246 | 0.9216 | 1.9 | 0.09 | 0.13 |
| `hybrid-rrf` | research** | 0.7761 | 1.0000 | 1.0000 | 0.9234 | 0.9204 | 1542.7 | 76.46 | 77.66 |

### Per-Category Summary

| Retriever | `direct_lookup` (10) | `paraphrase` (29) | `multi_doc` (8) `AllFound@5` | `difficult_term` (8) | `ambiguous` (6) `Hit@5` | `architecture` (6) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `onnx-minilm-l6-v2` | R@5=1.000 / MRR=1.000 | R@5=1.000 / MRR=0.783 | R@5=1.000 / All=1.000 | R@5=1.000 / MRR=0.875 | Hit=1.000 / R@5=0.917 | R@5=1.000 / MRR=1.000 |
| `lexical-hash-384` | R@5=1.000 / MRR=0.850 | R@5=0.862 / MRR=0.687 | R@5=0.813 / All=0.625 | R@5=1.000 / MRR=0.806 | Hit=0.833 / R@5=0.750 | R@5=1.000 / MRR=0.611 |
| `bm25-lexical` | R@5=1.000 / MRR=1.000 | R@5=0.966 / MRR=0.878 | R@5=1.000 / All=1.000 | R@5=1.000 / MRR=0.938 | Hit=1.000 / R@5=0.917 | R@5=1.000 / MRR=1.000 |
| `hybrid-rrf`** | R@5=1.000 / MRR=1.000 | R@5=1.000 / MRR=0.898 | R@5=1.000 / All=1.000 | R@5=1.000 / MRR=0.875 | Hit=1.000 / R@5=1.000 | R@5=1.000 / MRR=1.000 |

### Mode-Aware Cosine Threshold Calibration (Dev vs Frozen Holdout)

To prevent silent tune-and-eval leakage, per-mode cosine thresholds were selected **strictly on `dev` (`eval_dataset.json`: 67 ans + 10 unans)** using the conservative rule `minimize FAR subject to FRR <= max_frr` (tie-break: lowest threshold for safety margin), then evaluated once on the disjoint frozen **`threshold_holdout.json` (16 ans + 16 unans: 8 off-domain + 8 in-domain near-misses)**.

| Retriever | Policy | Threshold | Split | FRR (`ans < t`) | FRR 95% CI | FAR (`unans >= t`) | FAR 95% CI | Reject Rate |
| --- | --- | ---: | --- | ---: | --- | ---: | --- | ---: |
| `onnx-minilm-l6-v2` | baseline | `0.05` | dev (in-sample) | 0.00% (0/67) | [0.00, 0.05] | 100.00% (10/10) | [0.72, 1.00] | 0.00% |
| `onnx-minilm-l6-v2` | baseline | `0.05` | **holdout (OOS)** | 0.00% (0/16) | [0.00, 0.19] | 100.00% (16/16) | [0.81, 1.00] | 0.00% |
| `onnx-minilm-l6-v2` | **prod (`max_frr=0`)** | **`0.25`** | dev (in-sample) | **0.00% (0/67)** | [0.00, 0.05] | **30.00% (3/10)** | [0.11, 0.60] | **70.00%** |
| `onnx-minilm-l6-v2` | **prod (`max_frr=0`)** | **`0.25`** | **holdout (OOS)** | **0.00% (0/16)** | [0.00, 0.19] | **37.50% (6/16)** | [0.18, 0.61] | **62.50%** |
| `onnx-minilm-l6-v2` | sens (`max_frr=0.05`) | `0.32` | dev (in-sample) | 2.99% (2/67) | [0.01, 0.10] | 20.00% (2/10) | [0.06, 0.51] | 80.00% |
| `onnx-minilm-l6-v2` | sens (`max_frr=0.05`) | `0.32` | **holdout (OOS)** | 0.00% (0/16) | [0.00, 0.19] | 18.75% (3/16) | [0.07, 0.43] | 81.25% |
| `lexical-hash-384` | baseline / **prod** | **`0.05`** | dev (in-sample) | 0.00% (0/67) | [0.00, 0.05] | 100.00% (10/10) | [0.72, 1.00] | 0.00% |
| `lexical-hash-384` | baseline / **prod** | **`0.05`** | **holdout (OOS)** | 0.00% (0/16) | [0.00, 0.19] | 100.00% (16/16) | [0.81, 1.00] | 0.00% |
| `lexical-hash-384` | sens (`max_frr=0.05`) | `0.14` | dev (in-sample) | 4.48% (3/67) | [0.02, 0.12] | 60.00% (6/10) | [0.31, 0.83] | 40.00% |
| `lexical-hash-384` | sens (`max_frr=0.05`) | `0.14` | **holdout (OOS)** | 6.25% (1/16) | [0.01, 0.28] | 62.50% (10/16) | [0.39, 0.82] | 37.50% |

**AUROC (`answerable` vs `unanswerable`):**
- `onnx-minilm-l6-v2`: dev `0.9716` | holdout **`0.9727`** (holdout ans min/p50 `0.350/0.522`, unans p50/max `0.211/0.386`)
- `lexical-hash-384`: dev `0.8881` | holdout **`0.8594`** (holdout ans min/p50 `0.077/0.252`, unans p50/max `0.158/0.213`)
- `bm25-lexical`: dev `0.9746` (`0%` at `score==0`; unbounded scale — `0.05` cosine threshold not applicable)
- `hybrid-rrf`** : dev `0.9381` (rank-based score in `[0, 0.0328]`; always nonzero — gating must use raw cosine score)

**What gets blocked vs passed to LLM on `holdout` (`onnx-minilm-l6-v2`, `t=0.25`):**
- Blocked (**10/16**): **7/8 off-domain** misses (history, music theory, Maillard chemistry, football offside, warfarin, geology, contract law; `0.084–0.204`) + **3/8 near-misses** (ECDH `0.116`, Paxos `0.217`, HyperLogLog `0.222`).
- Passed to LangGraph LLM grader (**6/16**): 5/8 in-domain near-misses (RocksDB compaction `0.386`, Git merge `0.383`, FlashAttention `0.351`, WebAssembly `0.285`, TCP CUBIC `0.255`) + 1/8 off-domain (pulsar timing arrays `0.311`).
- **Why mode-awareness matters:** Blindly applying MiniLM's `0.25` threshold to `lexical-hash-384` would falsely reject **40.30%** of dev answerable queries! Keeping `lexical-hash-384` at `0.05` avoids false rejects while dynamically passing `lambda: self.min_score_threshold` to `build_rag_graph()` updates the gate automatically if fallback switches modes mid-session.

### Offline Answer-Quality, Citation & Safety Checks (`evaluate_answers.py`)

- **Fixture cases passed:** `12 / 12` (2 grounded positives, 1 fabricated citation negative, 1 wrong-retrieved-doc citation negative, 1 ungrounded numeric/claim negative, 3 LangGraph baseline routing checks, 2 LLM-unavailable/error regression checks, 2 mode-aware threshold routing checks at score `0.18`: blocked at `0.25` vs graded at `0.05`)
- **Runtime safety checks passed:** `7 / 7` (empty KB message, whitespace query returns `[]`, `NaN` cosine distance skipped instead of clamped to `1.0`, `.png` bytes rejected without mocking `_decode_text`, graph exception fallback, zero-hit direct fallback, dynamic mode-aware threshold switch + explicit override)

## Dataset Audit Fixes (`v1` → `v2.1`)

Audited all 40 original `v1` questions against `corpus/01..12`, expanded corpus (`12 → 22` docs across 6 formats), expanded `dev` (`40 → 77` queries), and added frozen `threshold_holdout.json` (`32` queries):
- `q03`: removed unsupported secondary label `02_two_pointers.md` (only `01_sliding_window.md` gives the "visited at most twice" amortized proof).
- `q18`: reclassified from `lexical` → `multi_doc` (both `05_graph_bfs_dfs.md` and `11_python_templates.py` contribute distinct parts of the answer).
- `q22`: reclassified from `lexical` → `ambiguous` (`06_monotonic_stack.md` and `12_complexity_cheatsheet.csv` both answer it).
- `q28`: removed weak secondary label `12_complexity_cheatsheet.csv` (`12` only names `"min-heap"` alongside Activity Selection without explaining Meeting Rooms II).
- `q32`: tightened phrasing from `"unauthorized or unavailable"` to `"rejected as unauthorized or returns an error status"` to reflect `rag_service.py` accurately (HTTP error statuses fall back; `RequestException` currently raises).
- `q34`: clarified `"documented as skipped"` because of the binary-decoding bug found during code audit (now fixed for binary/image uploads).
- `q36`: reclassified from `lexical` → `architecture`.
- `q39`: removed `"in the cheatsheet"` source-filename leakage and reclassified to `ambiguous` (`12_complexity_cheatsheet.csv` + `15_union_find_mst.md`).
- Added 10 new distractor/adjacent docs (`13..22`), 37 new `dev` questions (`q41..q67` + `u01..u10`), and 32 disjoint frozen holdout questions (`h_a01..h_a16`, `h_u01..h_u16`).

## Error Analysis & Why BM25 Can Beat Dense MiniLM Here

- **Why BM25 beats MiniLM on MRR@5 / Recall@1 here (`0.9246` vs `0.8662`):** On a compact 22-doc technical corpus filled with distinctive identifiers (`bisect_left`, `heapq.heapify`, `MAX_STEPS`, `diag1`, `DisjointSetUnion`, `SSTables`), exact-term IDF weighting avoids compressing rare tokens into a generic 384-dim sentence vector.
- **Where MiniLM beats BM25:** `bm25-lexical` missed `q03` (*"scanning each item at most twice with moving boundaries..."* — zero `"sliding window"`/`"amortized"` lexical overlap) and missed `09_hashing_prefix_sum.md` on `q67`. `onnx-minilm-l6-v2` hit both and only missed `15_union_find_mst.md` on `q65`.
- **Why `lexical-hash-384` trails badly:** 9 misses (`R@5=0.8955`, `AllFound@5=0.6250` on `multi_doc`, 4 paraphrase misses), confirming it is strictly an emergency low-RAM fallback.
- **Complementary fusion (`hybrid-rrf`**):** Zero misses (`R@5=1.0000`, `Hit@5=1.0000`, `AllFound@5=1.0000`, `MRR@5=0.9234`), a strong candidate for future opt-in production experimentation (keeping threshold gating on raw cosine similarity).

## Backend Audit: Defects Fixed vs Remaining

**Surgical fixes applied** (`rag_service.py`, `graph_workflow.py` — `_normalize_text` and chunking untouched to preserve eval parity):
1. `rag_service.py:retrieve()`: skip non-numeric / non-finite (`NaN`/`Inf`) ChromaDB distances instead of clamping `max(0.0, min(1.0, 1.0 - nan))` to `1.0`.
2. `rag_service.py:_extract_text()`: reject `BINARY_UNSUPPORTED_EXTENSIONS` (`.png`, `.jpg`, `.zip`, etc.) and null bytes (`b"\x00"` in first 4096 bytes) instead of silently falling through to `latin-1`.
3. `graph_workflow.py:grade_node()`: detect `"LLM unavailable"` / `"LLM error"` responses and route straight to `END` with `llm_unavailable=True`, preventing outages/missing keys from claiming context is irrelevant.
4. `rag_service.py:retrieve()`: return `[]` immediately for empty or whitespace-only queries.
5. `rag_service.py:_embed()`: reject `bool`, `NaN`, and `Inf` values in HuggingFace embedding vectors.
6. `graph_workflow.py` & `rag_service.py`: added configurable, embedding-mode-aware cosine short-circuit threshold (`DEFAULT_MIN_SCORE_BY_MODE`: `0.25` for `hf-minilm`/`local-minilm`, `0.05` for `lexical-hash`/default), passed dynamically via `lambda: self.min_score_threshold` so mid-session fallbacks automatically switch thresholds. Backward-compatible for existing `build_rag_graph(retrieve_fn, llm, top_k)` callers (`0.05` default). Logs active threshold and `max_score` without secrets or query text.

**Documented remaining (intentionally deferred):**
- `ingest_files()` appends a random `uuid4()` to `chunk_id` with no dedupe by `source_id`, and reads full payload into RAM before checking `MAX_UPLOAD_BYTES`.
- `_normalize_text()` strips blank lines (removing `\n\n` before `RecursiveCharacterTextSplitter`) and Python indentation.
- Nested `_embed_local()` failure during `_ensure_embed_mode('local-minilm')` re-indexing can leave stored chunks in `lexical-hash` while returning `local-minilm` query vectors.
- Dormant non-LangChain fallback `_split_text()` emits a trailing 160-char overlap chunk when `len(text) == chunk_size`.
- `requests.RequestException` in `_embed()` raises `RuntimeError` instead of falling back to `_embed_local()` (inconsistent with HTTP 401/429/5xx).
- `graph_workflow.py` has an unused `prompts` import; `prompts.py` `ANALYZE_PROMPT` omits `{time_complexity}`/`{space_complexity}` placeholders; `RAG_ANSWER_PROMPT` lacks explicit delimiter tags around untrusted retrieved context.

## Limitations

- **Small holdout sample (`n=16` ans, `n=16` unans):** Wilson 95% CIs are wide (e.g., MiniLM holdout `FRR=0.00%` spans `[0.00, 0.19]`, `FAR=37.50%` spans `[0.18, 0.61]`). Recalibrate on larger domain-specific logs before tightening thresholds further.
- **Short-circuiting ≠ semantic relevance grading:** Cosine gating blocks low-score off-domain misses (`7/8` on holdout), whereas high-similarity in-domain near-misses (Raft, RocksDB, FlashAttention, Bloom filter formulas) still depend on the LangGraph LLM grader.
- **Retrieval metrics ≠ answer faithfulness; live Groq is UNTESTED offline.** Token-overlap and numeric grounding heuristics in `evaluate_answers.py` are smoke checks, not human truth.
- **No live HuggingFace Router test:** `onnx-minilm-l6-v2` runs the same `all-MiniLM-L6-v2` architecture locally via ChromaDB's cached ONNX runtime; query latency is a single-pass CPU sample (`n=67`).
