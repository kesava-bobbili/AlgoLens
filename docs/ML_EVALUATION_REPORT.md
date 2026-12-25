# AlgoLens ML, RAG & Quality Evaluation Report

**Repository:** `kesava-bobbili/AlgoLens` (local working tree, branch `main`, HEAD `74e6234`)
**Report date:** 2026-12-25
**Status:** Local verification complete on Python `3.11.5` and `3.14.5`; see GitHub Actions for remote CI run status (live Groq API remains untested offline without `GROQ_API_KEY`).

---

## 1. Test Suite Reconciliation (`5` vs `119` vs `120` vs `141` vs `173`)

Counts below were verified directly against each checkout's git tree or working directory:

| Copy / Revision | Branch / State | Test Files | Tests | Status |
| --- | --- | ---: | ---: | --- |
| Baseline `AlgoLens` (`HEAD`) | `main` (`74e6234`) | 1 (`test_inference.py`) | **5** | Original baseline |
| `algolens-azure` (`HEAD`) | `main` / `checkpoint/pre-phase-0` | 6 | **119** (`18+17+19+8+22+35`) | Source of prior "119 tests" resume figure |
| `algolens-aws` (`HEAD`) | `main` (`3108976`) | 6 | **119** (`18+17+19+8+22+35`) | Same 6-file baseline suite |
| Separate local `AlgoLens` copy (dirty) | `add-tests-ci` (`171ec14`) | 6 | **120** (`18+17+19+8+23+35`) | Never merged into `origin/main` |
| `algolens-azure` working tree (uncommitted) | `phase-0-hardening` | 8 | **141** (`20+17+19+8+15+5+22+35`) | Separate uncommitted branch |
| `AlgoLens` prior QA baseline (pre-expansion) | `main` (uncommitted) | **10** | **118** | 75% cov *(corrected from prior report typo of 9 files)* |
| **Upgraded `AlgoLens` (final)** | `main` (uncommitted) | **13** | **173** | **173 passed, 93.40% cov** (see §4) |

---

## 2. RAG Retrieval & Offline Answer/Safety Evaluation (`eval/rag/`)

### Corpus, Dataset v2 & Audit Fixes
- **Corpus:** `eval/rag/corpus/` — **22 multi-format documents** (`.md`×17, `.py`, `.csv`, `.txt`, `.json`, `.pdf` via `pypdf`) → **56 chunks** using AlgoLens's `RAGService._extract_text()`, `_normalize_text()`, and `RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=160)`.
- **Dataset (`eval_dataset.json` v2):** **77 audited queries** — **67 answerable** (`direct_lookup`=10, `paraphrase`=29, `multi_doc`=8, `difficult_terminology`=8, `ambiguous`=6, `architecture`=6) + **10 `unanswerable`** (5 off-domain + 5 in-domain near-misses), strictly excluded from Recall@k / Hit@k / MRR@k denominators.
- **Audit fixes (v1 → v2):** Cleaned `q03` (dropped unsupported `02_two_pointers.md`), reclassified `q18`→`multi_doc`, `q22`→`ambiguous`, `q36`→`architecture`, dropped weak `12_complexity_cheatsheet.csv` from `q28`, tightened `q32` HTTP-error wording, noted doc-vs-code binary caveat on `q34`, and removed `"in the cheatsheet"` source-text leak in `q39`.

### Overall Retrieval Comparison (`top_k=5`, `fetch_k=20`, 67 answerable queries)

```bash
python eval/rag/evaluate_rag.py
python eval/rag/evaluate_answers.py
```

| Retriever | Status | Recall@1 | Recall@5 | Hit@5 | Doc MRR@5 | Chunk MRR@5 | Index (ms) | Query p50 (ms) | Query p95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `onnx-minilm-l6-v2` | prod | 0.6940 | 0.9925 | 1.0000 | 0.8662 | 0.8557 | 1540.8 | 76.35 | 79.08 |
| `lexical-hash-384` | prod fallback | 0.5672 | 0.8955 | 0.9254 | 0.7617 | 0.7537 | 38.4 | 0.77 | 0.83 |
| `bm25-lexical` | baseline | **0.7910** | 0.9776 | 0.9851 | **0.9246** | **0.9216** | **1.9** | **0.09** | **0.13** |
| `hybrid-rrf` (`rrf_k=60`) | research only* | 0.7761 | **1.0000** | **1.0000** | 0.9234 | 0.9204 | 1542.7 | 76.46 | 77.66 |

*\*`hybrid-rrf` fuses `onnx-minilm-l6-v2` + `bm25-lexical` offline only and is **not** wired into production `RAGService`. Timings are local benchmark results measured via `time.perf_counter()` over a single pass of the 67 answerable queries after 2 unmeasured warmup queries.*

### Unanswerable Queries (Evaluated Separately, `n=10`)

| Retriever | Score Scale | Ans p50/max | Unans p50/max | Reject @0.05 (or 0.0) | False-Reject @0.05 | AUROC |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `onnx-minilm-l6-v2` | cosine `[0, 1]` | 0.539 / 0.711 | 0.219 / 0.416 | 0.00% | 0.00% | 0.9716 |
| `lexical-hash-384` | cosine `[0, 1]` | 0.261 / 0.639 | 0.145 / 0.214 | 0.00% | 0.00% | 0.8881 |
| `bm25-lexical` | Okapi `[0, ∞)` | 17.022 / 45.712 | 5.648 / 10.872 | 0.00% (`score==0`) | n/a | **0.9746** |
| `hybrid-rrf` | RRF `[0, 0.0328]` | 0.033 / 0.033 | 0.032 / 0.033 | n/a (rank-based) | n/a | 0.9381 |

### Mode-Aware Cosine Threshold Calibration (Dev vs Frozen Unseen Holdout)

`graph_workflow.py` now supports `DEFAULT_MIN_SCORE_BY_MODE = {"hf-minilm": 0.25, "local-minilm": 0.25, "lexical-hash": 0.05}` (backward-compatible default `0.05` for legacy callers) and `RAGService._get_graph()` passes a dynamic callable `lambda: self.min_score_threshold` so mid-session fallback automatically switches from `0.25` to `0.05`. Thresholds were selected **strictly on `dev`** (`eval_dataset.json`, 67 ans + 10 unans) minimizing `FAR` subject to `FRR <= max_frr` (tie-break: lowest threshold), then evaluated once on the **frozen disjoint holdout** (`eval/rag/threshold_holdout.json`, 16 ans + 16 unans: 8 off-domain + 8 in-domain near-misses; zero ID/question overlap verified by `validate_disjoint_splits()`).

| Retriever | Policy | Threshold | Split | FRR (ans < t) | FRR 95% CI | FAR (unans >= t) | FAR 95% CI | Reject Rate |
| --- | --- | ---: | --- | ---: | --- | ---: | --- | ---: |
| `onnx-minilm-l6-v2` | baseline | 0.05 | dev (in-sample) | 0.00% (0/67) | [0.00, 0.05] | 100.00% (10/10) | [0.72, 1.00] | 0.00% |
| `onnx-minilm-l6-v2` | baseline | 0.05 | **holdout (OOS)** | 0.00% (0/16) | [0.00, 0.19] | 100.00% (16/16) | [0.81, 1.00] | 0.00% |
| `onnx-minilm-l6-v2` | **prod (`max_frr=0`)** | **0.25** | dev (in-sample) | 0.00% (0/67) | [0.00, 0.05] | 30.00% (3/10) | [0.11, 0.60] | 70.00% |
| `onnx-minilm-l6-v2` | **prod (`max_frr=0`)** | **0.25** | **holdout (OOS)** | **0.00% (0/16)** | [0.00, 0.19] | **37.50% (6/16)** | [0.18, 0.61] | **62.50%** |
| `onnx-minilm-l6-v2` | sens (`max_frr=0.05`) | 0.32 | dev (in-sample) | 2.99% (2/67) | [0.01, 0.10] | 20.00% (2/10) | [0.06, 0.51] | 80.00% |
| `onnx-minilm-l6-v2` | sens (`max_frr=0.05`) | 0.32 | holdout (OOS) | 0.00% (0/16) | [0.00, 0.19] | 18.75% (3/16) | [0.07, 0.43] | 81.25% |
| `lexical-hash-384` | baseline / **prod** | **0.05** | dev (in-sample) | 0.00% (0/67) | [0.00, 0.05] | 100.00% (10/10) | [0.72, 1.00] | 0.00% |
| `lexical-hash-384` | baseline / **prod** | **0.05** | **holdout (OOS)** | 0.00% (0/16) | [0.00, 0.19] | 100.00% (16/16) | [0.81, 1.00] | 0.00% |
| `lexical-hash-384` | sens (`max_frr=0.05`) | 0.14 | dev (in-sample) | 4.48% (3/67) | [0.02, 0.12] | 60.00% (6/10) | [0.31, 0.83] | 40.00% |
| `lexical-hash-384` | sens (`max_frr=0.05`) | 0.14 | holdout (OOS) | 6.25% (1/16) | [0.01, 0.28] | 62.50% (10/16) | [0.39, 0.82] | 37.50% |

Holdout AUROC: `onnx-minilm-l6-v2` **`0.9727`** (vs dev `0.9716`), `lexical-hash-384` **`0.8594`** (vs dev `0.8881`). Note wide Wilson 95% CIs at `n=16`: cosine gating blocks low-score **off-domain** misses (7/8 off-domain + 3/8 near-misses on MiniLM holdout), while high-similarity **in-domain near-misses** (e.g., Raft/Paxos, Bloom formulas) still require the LLM relevance grader. Applying `0.25` to `lexical-hash-384` would falsely reject `40.30%` of dev answerables.

### Offline Answer-Quality, Citation & Safety Evaluation (`evaluate_answers.py`)
- **Fixtures (`answer_eval_fixtures.json`):** **`12 / 12` PASS** (grounded single/multi-doc citations, hallucinated/wrong-doc citations, ungrounded numbers, LangGraph `<0.05` skip, `IRRELEVANT`/`RELEVANT`, `LLM unavailable`/`LLM error` routing, plus mode-aware `0.25` MiniLM block vs `0.05` lexical passthrough at `score=0.18`).
- **Runtime safety (`RAGService`):** **`7 / 7` PASS** (empty KB, whitespace query, NaN distance rejection, binary `.png` rejection, graph exception fallback, no matching chunks, and dynamic mode-aware threshold).
- **Caveat:** **Live Groq API generation quality is UNTESTED offline.** Token-overlap and numeric grounding heuristics are deterministic smoke checks, not human faithfulness truth.

### Analysis, Applied Fixes & Remaining Backlog
- **Why BM25 beats MiniLM here:** On a compact 22-doc technical corpus with distinctive jargon (`bisect_left`, `heapq.heapify`, `MAX_STEPS`, `DisjointSetUnion`, `SSTables`), Okapi BM25's exact-term IDF weighting avoids semantic compression loss and runs ~850× faster than local ONNX MiniLM in this local single-pass benchmark (`0.09` vs `76.35` ms p50; `878×` using unrounded `0.087` vs `76.348` ms). Dense MiniLM excels on zero-overlap paraphrases and yields calibrated cosine scores for threshold gating.
- **5 surgical backend fixes applied during audit:**
  1. `rag_service.py`: skip non-numeric / non-finite (`NaN`/`Inf`) distances in `retrieve()` (previously `1.0 - nan` clamped to `1.0`!).
  2. `rag_service.py`: reject `BINARY_UNSUPPORTED_EXTENSIONS` and `\x00` bytes in `_extract_text()` instead of silently decoding `.png` as `latin-1`.
  3. `graph_workflow.py`: add `llm_unavailable: bool` so `"LLM unavailable"` / `"LLM error"` verdicts route straight to `END` without falsely claiming context is irrelevant.
  4. `rag_service.py`: return `[]` for empty/whitespace queries in `retrieve()`.
  5. `rag_service.py`: reject `bool`, `NaN`, and `Inf` entries in HF embedding response validation.
- **Deferred items (documented in `eval/rag/README.md`):** `source_id` upload deduplication, streaming upload-size enforcement before `file.read()`, preserving blank lines/indentation in `_normalize_text()`, nested fallback edge case in `_ensure_embed_mode()`, empty-string lexical-hash guard, `RequestException` fallback consistency, unused `prompts` import in `graph_workflow.py`, missing `{time_complexity}`/`{space_complexity}` placeholders in `ANALYZE_PROMPT`, and delimiter tags in `RAG_ANSWER_PROMPT`.

---

## 3. Hugging Face Supervised ML Experiment (`ml_experiments/leetcode_pattern_clf/`)

**Environment & Provenance:** `newfacade/LeetCodeDataset` (revision `215604aeed66`, `apache-2.0`; `train.jsonl` sha256 `ef7d64d3...`, `test.jsonl` sha256 `aec95194...`). Seed `42`, device `mps`, Python `3.11.5`, `scikit-learn==1.9.1`, `torch==2.16.0`, `transformers==5.27.1`, `numpy==2.4.6`, `scipy==1.17.1`. Dependencies are isolated from `backend/requirements.txt`; **this model is NOT deployed inside the Render API**.

### Leakage, Near-Duplicate & Multi-Label Audits
- **Splits:** Train `1,424` / Val `356` (stratified from `2015-08-07`–`2024-07-28`), Held-out Test `154` (official temporal `2024-08-04`–`2025-03-23`; raw test has 228 rows through `2025-03-30`, 11 untagged).
- **Exact overlaps (raw train vs test):** `task_id=0`, `question_id=0`, `normalized_desc=0`.
- **Near-duplicate TF-IDF cosine (`>=0.90`):** **Test → Train+Val = `0`** (`>=0.80` = `0`, max `0.7175`, 1 shared slug `paint-house`). **Val → Train = `10`** (`>=0.80` = `14`, max `0.9950`, 31 shared I/II base slugs → val scores are slightly optimistic).
- **Token truncation at `max_length=256`:** `70.4%` train / `87.0%` test.
- **Multi-label overlap:** 6-class mapped `>=2` tags: Train `320/1,424` (`22.5%`), Val `77/356` (`21.6%`), Test `46/154` (`29.9%`). Across **all 10 classes**: `631/2,016` (`31.3%`) train+val, `52/162` (`32.1%`) test. Priority #6 `Hashing` loses `54.9%` of test occurrences (23 primary vs 51 multi-label).

| Pattern Class | In 6-Class? | Train+Val Primary / Multi-Label | Test Primary / Multi-Label |
| --- | :---: | :---: | :---: |
| `Dynamic Programming` | Yes | 511 / 511 | 52 / 52 |
| `Sliding Window` | Yes | 108 / 122 | 22 / 22 |
| `Binary Search` | Yes | 192 / 246 | 18 / 25 |
| `Graph / BFS / DFS` | Yes | 349 / 420 | 24 / 27 |
| `Greedy` | Yes | 284 / 373 | 15 / 26 |
| `Hashing` | Yes | 336 / 540 | 23 / 51 |
| `Recursion / Backtracking` | No (sparse) | 74 / 137 | 3 / 6 |
| `Two Pointers` | No (sparse) | 90 / 195 | 4 / 8 |
| `Stack / Queue` | No (sparse) | 57 / 165 | 1 / 3 |
| `Linked List` | No (sparse) | 15 / 48 | 0 / 0 |

### 6-Class Single-Label Results (`n=154`, Selected Strictly by Val Macro-F1)

| Model | Val Macro-F1 | Test Acc | Test Macro-F1 | 95% Paired Bootstrap CI | Test Weighted-F1 | Time (s) |
| --- | ---: | ---: | ---: | :---: | ---: | ---: |
| `rule_based_keyword_classifier` (`OUT_OF_SET=16`) | 0.3019 | 0.3442 | **0.2890** | [0.2239, 0.3509] | 0.3383 | 0.40 |
| `tfidf_logistic_regression` ★ *(val winner)* | **0.5627** | 0.5000 | **0.4891** | [0.4074, 0.5617] | 0.5136 | 7.31 |
| `all-MiniLM-L6-v2:unweighted` (`len=256`, ep 6) | 0.3523 | 0.4416 | **0.3003** | [0.2516, 0.3457] | 0.3883 | 160.15 |
| `all-MiniLM-L6-v2:sqrt_inverse` (`len=256`, ep 6) | 0.5039 | 0.5130 | **0.4580** | [0.3838, 0.5252] | 0.5018 | 149.81 |
| `all-MiniLM-L6-v2:inverse_freq` (`len=256`, ep 5) | 0.5079 | **0.5390** | **0.5245** | [0.4378, 0.5977] | **0.5471** | 148.47 |
| `all-MiniLM-L6-v2:inverse_freq:len384` (ep 6) | 0.4957 | 0.5325 | **0.5162** | [0.4320, 0.5852] | 0.5339 | 502.62 |

- **Paired bootstrap significance (2,000 resamples, seed `42`):**
  - `tfidf_vs_rules`: `+0.2002` `[+0.1099, +0.2810]`, `p=0.0000` — **significant**.
  - `inverse_freq_minilm_vs_rules`: `+0.2355` `[+0.1386, +0.3254]`, `p=0.0000` — **significant**.
  - **`inverse_freq_minilm_vs_tfidf`: `+0.0353` `[-0.0523, +0.1249]`, `p=0.4200` — NOT statistically significant on `n=154`.**
  - `unweighted_vs_inverse_freq`: `-0.2242` `[-0.2967, -0.1430]`, `p=0.0000` — **significant** (unweighted collapsed Sliding Window & Binary Search to `0.0000` F1).
  - `sqrt_inverse_vs_inverse_freq`: `-0.0665` `[-0.1338, +0.0026]`, `p=0.0620` — **not significant** (reduced `Greedy` over-prediction from 47 to 24, but dropped Binary Search to `0.0870` F1).
- **Supplemental 10-class multi-label (`OneVsRest TF-IDF + LogReg`, `C=4.0`, `balanced`, `thr=0.4`, `test=162`, `2.82s`):** micro-F1 **`0.5506`**, macro-F1 **`0.4740`** (9 present classes) / `0.4266` (all 10 incl. 0-support `Linked List`), samples-F1 `0.5486`, Hamming loss `0.1481` (`Hashing` improved `0.4490 → 0.6142`).

---

## 4. Backend QA, CI, Dependency & Repo Audit

- **Backend pytest + coverage (`pytest --cov=app --cov-report=term-missing --cov-fail-under=80`):**
  - Python `3.14.5` (latest rerun): **`173 passed, 1 warning in 1.86s`** — **`93.40%` statement coverage** (`1,137` statements, `75` missed; earlier run was `1.23s`).
  - Python `3.11.5` (clean CI-matching venv): **`173 passed in 2.08s` (`0` warnings)** — **`88.33%` statement coverage** (`1,165` statements, `136` missed; `visualize_service.py` drops from 99% to 46% only because `sys.settrace` replaces `coverage.py`'s hook on 3.11, whereas 3.12+ uses PEP 669 `sys.monitoring`).
  - Key module coverage (Python `3.14.5`): `classifier.py` 100%, `analyze_service.py` 100%, `graph_workflow.py` 100%, `interview_service.py` 100%, `llm/client.py` **100%** (up from 66%), `api/v1/knowledge.py` **100%** (up from 50%), `api/v1/interview.py` **100%** (up from 82%), `visualize_service.py` **99%** (up from 59%), `github_service.py` **98%** (up from 31%), `rag_service.py` **84%** (up from 81%).
  - Test audit note: updated `test_extract_unsupported_binary_raises` to drop its `_decode_text` mock so real `.png`/null-byte rejection is tested; added `test_github_service.py` (14), `test_llm_client.py` (9), `test_knowledge_api.py` (9), visualizer `_ExecutionTracer`/compile/runtime tests (+6), interview HTTP test (+1), RAG v2 & answer/holdout/FRR-FAR tests (+5), RAG safety & dynamic-threshold tests (+5), graph `llm_unavailable` & mode-aware threshold tests (+4), ML v2 helper/schema tests (+2).
- **Frontend (`apps/web/`):** `npm run lint` (`No ESLint warnings or errors`, deprecation notice for Next 16), `npx tsc --noEmit` (0 errors), `npm run build` (`Generating static pages (9/9)`).
- **CI (`.github/workflows/ci.yml`):** YAML valid, least-privilege `permissions: contents: read`, safe empty dummy env vars, zero secrets, runs `compileall`, `pytest --cov-fail-under=80`, `evaluate_rag.py --retrievers lexical-hash-384 bm25-lexical`, `evaluate_answers.py`, and frontend `npm ci` / `lint` / `tsc` / `build`. Heavy ML deps stay out of routine backend CI (`train_and_eval.py --smoke-test` requires `sklearn`/`torch`).
- **Python 3.11 vs 3.14 & dependency audit:**
  - `backend/Dockerfile`, `render.yaml`, and `ci.yml` target Python `3.11`. On Python `3.11.5`, the upstream `chromadb` `asyncio.iscoroutinefunction` `DeprecationWarning` does **not** occur (only observed on Python `3.14.5`, slated for removal in Python 3.16). Set `asyncio_default_fixture_loop_scope = "function"` in `backend/pyproject.toml` to eliminate the `pytest-asyncio` deprecation warning as well.
  - Direct dependencies in `backend/requirements.txt` and `backend/requirements-dev.txt` are now pinned (`==`) to the versions verified on Python `3.11.5` (with `eval-type-backport==0.4.0; python_version < "3.10"`). Transitive dependencies remain unlocked.
- **Security, path & large-file hygiene:** Secret scan across the repo returned **0 hits**; `.env` files are absent (only `.env*.example`); machine-specific absolute home paths removed from `docs/ML_EVALUATION_REPORT.md`; `ml_experiments/leetcode_pattern_clf/data/{train,test}.jsonl` (`89 MB` / `7.1 MB`) and `artifacts/` are verified gitignored via `git check-ignore`.

---

## 5. Standalone APS Failure Prediction Summary (`aps-failure-prediction`)

In a separate sibling directory (`aps-failure-prediction/`, outside AlgoLens), the historical Colab notebook `idse_final_report.ipynb` (44 cells) was audited and freshly reproduced leak-free on the official public **UCI Scania APS Failure dataset (ID 421, GPL-3.0)**:
- **Data provenance & reconciliation:** Official UCI `60,000 × 171` train (`59,000` neg / `1,000` pos, `850,015` missing) and `16,000 × 171` test (`15,625` neg / `375` pos, `228,680` missing); `0` duplicates, `0` train–test overlap. The historical local copy (`59,998` rows, `849,997` missing) matched UCI value-for-value except 2 absent `neg` rows (`idx 23919` with 10 missing, `idx 47892` with 8 missing).
- **Historical notebook defects:** Cell 10 imputed/dropped 8 cols on all 59,998 rows before Cell 14 val split (leakage #1); Cell 22 crashed (undefined `rf_pipe`, 170 vs 162 feature mismatch); Cells 26–32 leaked before Cell 35 split (leakage #2).
- **Fresh leak-free test results (`10×FP + 500×FN`, strict 48k/12k stratified split, val-only threshold tuning, `pytest` 8 passed):**
  - Historical leaked `PCA(50)+LR(w=50)` (`t=0.5`): cost **`18,810`** (P `0.48`, R `0.92`, F1 `0.63`, ROC-AUC `0.9857`).
  - Fresh leak-free `pca50_logreg_weighted`: cost `18,290` (`t=0.5`) / `15,540` (val `t=0.4078`).
  - Val-selected winner `hgb_unweighted_lr05_l31` (val cost `4,740`, val `t=0.0260`, not swapped after seeing test): test cost **`16,680`**, P `0.613`, R `0.923`, F1 `0.737`, macro-F1 `0.865`, PR-AUC **`0.9215`**, ROC-AUC **`0.9954`**.
  - RF family representative `rf_w25_leaf2` (val cost `5,680`, val `t=0.1661`): test cost **`11,130`** (FP=313, FN=16), PR-AUC `0.9038`, ROC-AUC `0.9949` (below IDA 2016 #3 = `11,480`).

---

## 6. Resume Claims Status

### Supported by Reproducible Local Evidence *(commit & push before citing remote CI/deployment)*
- Built **AlgoLens** (FastAPI, Next.js 15, Groq, LangGraph `StateGraph`, ChromaDB, 3-tier 384-dim embeddings) with **173 passing backend tests (93.40% coverage)**, passing frontend `lint`/`tsc`/`build` (`9/9` routes), and a locally validated GitHub Actions CI workflow.
- Built a **77-query RAG benchmark** (+ **32-query frozen holdout**) comparing ONNX MiniLM, `lexical-hash-384`, Okapi BM25 (`0.9246` MRR@5, `0.09 ms` local p50), and offline `hybrid-rrf` (`1.0000` Recall@5), calibrated a dynamic **mode-aware cosine threshold** (`0.25` MiniLM → `62.50%` unseen holdout rejection at `0.00%` FRR vs `0%` at `0.05`; `0.05` `lexical-hash-384`), passed **12/12** offline answer/citation fixtures and **7/7** runtime safety checks, and fixed 5 real RAG/LangGraph defects.
- Evaluated **`all-MiniLM-L6-v2`** vs **TF-IDF + LogReg** (val-selected winner: `0.5627` val / `0.4891` test macro-F1) vs rule-based baseline (`0.2890`) on temporally split `newfacade/LeetCodeDataset` (`n=154`, 2,000 paired bootstrap CIs, zero exact/near-dup test leakage) plus a 10-class multi-label `OneVsRest` supplement (`0.5506` micro-F1).
- Rebuilt **APS Failure Prediction** leak-free on official UCI ID 421 (`60k/16k × 171`), auditing 44 notebook cells and cutting cost from `18,810` (historical leaked PCA+LR) to `16,680` (val-selected HistGB, `0.9954` ROC-AUC) and `11,130` (RF family rep, val-tuned threshold).

### Must Remain Excluded
- Do **not** claim GitHub Actions CI has passed remotely yet.
- Do **not** claim fine-tuned MiniLM is deployed inside the Render API (decoupled offline experiment) or beats TF-IDF with statistical significance (`p=0.42`).
- Do **not** claim live Groq RAG faithfulness/hallucination scores or latency (untested offline).
- Do **not** claim uncommitted `algolens-azure` Phase 0 hardening is deployed to Azure.
