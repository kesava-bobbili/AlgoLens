# LeetCode DSA Pattern Classification — ML Experiment Results (v2 Audit & Reproduction)

- **Dataset:** `newfacade/LeetCodeDataset` (revision `215604aeed66`, license: `apache-2.0`)
- **Seed:** `42` | **Device:** `mps` | **Python:** `3.11.5`
- **Libraries:** `scikit-learn==1.9.1`, `torch==2.16.0`, `transformers==5.27.1`, `numpy==2.4.6`, `scipy==1.17.1`
- **Splits (zero exact task_id / question_id / normalized-text overlap):** Train `1424` / Val `356` (mapped from `2015-08-07` to `2024-07-28`), Held-out Test `154` (mapped from `2024-08-04` to `2025-03-23`; raw test spans `2024-08-04` to `2025-03-30` with `11` untagged rows)
- **Multi-label overlap (6-class mapped):** Train `320/1424` (`22.5%`), Val `77/356` (`21.6%`), Test `46/154` (`29.9%`) carry `>=2` AlgoLens tags.

> **Deployment note:** This model is an offline experiment kept strictly separate from `backend/requirements.txt` and is **NOT deployed** inside the Render API (preserving the <512 MB RAM footprint).

## 6-Class Single-Label Benchmark (Selected Strictly by Val Macro-F1)

| Model | Val Macro-F1 | Test Acc | Test Macro-P | Test Macro-R | Test Macro-F1 | Test 95% Bootstrap CI | Test Weighted-F1 | Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `rule_based_keyword_classifier` | 0.3019 | 0.3442 | 0.3914 | 0.2713 | **0.2890** | [0.2239, 0.3509] | 0.3383 | 0.40 |
| `tfidf_logistic_regression` * | 0.5627 | 0.5000 | 0.5025 | 0.4917 | **0.4891** | [0.4074, 0.5617] | 0.5136 | 7.31 |
| `hf_finetuned:sentence-transformers/all-MiniLM-L6-v2:unweighted` | 0.3523 | 0.4416 | 0.2835 | 0.3298 | **0.3003** | [0.2516, 0.3457] | 0.3883 | 160.15 |
| `hf_finetuned:sentence-transformers/all-MiniLM-L6-v2:sqrt_inverse` | 0.5039 | 0.5130 | 0.4744 | 0.4642 | **0.4580** | [0.3838, 0.5252] | 0.5018 | 149.81 |
| `hf_finetuned:sentence-transformers/all-MiniLM-L6-v2:inverse_freq` | 0.5079 | 0.5390 | 0.5662 | 0.5638 | **0.5245** | [0.4378, 0.5977] | 0.5471 | 148.47 |
| `hf_finetuned:sentence-transformers/all-MiniLM-L6-v2:inverse_freq:len384` | 0.4957 | 0.5325 | 0.5419 | 0.5576 | **0.5162** | [0.4320, 0.5852] | 0.5339 | 502.62 |

`*` = best overall model selected solely by validation macro-F1 (zero peeking at test).

## Paired Bootstrap Significance Tests (Test Set, n=154, 2,000 Resamples, seed=42)

| Comparison (A vs B) | Macro-F1 (A) | Macro-F1 (B) | Diff (A − B) | 95% Paired CI | Two-Sided p | Sig @ 95%? |
| --- | ---: | ---: | ---: | :---: | ---: | :---: |
| `tfidf_vs_rules` | 0.4891 | 0.2890 | +0.2002 | [+0.1099, +0.2810] | 0.0000 | **Yes** |
| `best_val_minilm_vs_tfidf` | 0.5245 | 0.4891 | +0.0353 | [-0.0523, +0.1249] | 0.4200 | **No** |
| `best_val_minilm_vs_rules` | 0.5245 | 0.2890 | +0.2355 | [+0.1386, +0.3254] | 0.0000 | **Yes** |
| `inverse_freq_minilm_vs_tfidf` | 0.5245 | 0.4891 | +0.0353 | [-0.0523, +0.1249] | 0.4200 | **No** |
| `inverse_freq_minilm_vs_rules` | 0.5245 | 0.2890 | +0.2355 | [+0.1386, +0.3254] | 0.0000 | **Yes** |
| `unweighted_vs_inverse_freq` | 0.3003 | 0.5245 | -0.2242 | [-0.2967, -0.1430] | 0.0000 | **Yes** |
| `sqrt_inverse_vs_inverse_freq` | 0.4580 | 0.5245 | -0.0665 | [-0.1338, +0.0026] | 0.0620 | **No** |

## Transformer Class-Weight & Length Ablation (Best Epoch Selected on Val)

| Variant | Scheme | Max Len | Best Epoch | Val Loss @ Best | Val Macro-F1 | Test Macro-F1 | Pred Greedy (true=15) | Pred DP (true=52) | Class Weights (DP / SW / BS / Gr / Gdy / H) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `all-MiniLM-L6-v2:unweighted` | `unweighted` | 256 | 6 | 1.2405 | 0.3523 | **0.3003** | 26 | 77 | 1.00 / 1.00 / 1.00 / 1.00 / 1.00 / 1.00 |
| `all-MiniLM-L6-v2:sqrt_inverse` | `sqrt_inverse` | 256 | 6 | 1.2442 | 0.5039 | **0.4580** | 24 | 60 | 0.70 / 1.52 / 1.14 / 0.85 / 0.94 / 0.86 |
| `all-MiniLM-L6-v2:inverse_freq` | `inverse_freq` | 256 | 5 | 1.2395 | 0.5079 | **0.5245** | 47 | 33 | 0.58 / 2.76 / 1.54 / 0.85 / 1.05 / 0.88 |
| `all-MiniLM-L6-v2:inverse_freq:len384` | `inverse_freq` | 384 | 6 | 1.2423 | 0.4957 | **0.5162** | 39 | 30 | 0.58 / 2.76 / 1.54 / 0.85 / 1.05 / 0.88 |

## Predicted Class Count Diagnostic (Test Set: Over-Prediction Check)

| Class | True Test Support | `rule_based_keyword_classifier` | `tfidf_logistic_regression` | `MiniLM:all-MiniLM-L6-v2:unweighted` | `MiniLM:all-MiniLM-L6-v2:sqrt_inverse` | `MiniLM:all-MiniLM-L6-v2:inverse_freq` | `MiniLM:all-MiniLM-L6-v2:inverse_freq:len384` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Dynamic Programming` | 52 | 79 | 42 | 77 | 60 | 33 | 30 |
| `Sliding Window` | 22 | 17 | 23 | 0 | 24 | 27 | 34 |
| `Binary Search` | 18 | 2 | 16 | 0 | 5 | 15 | 13 |
| `Graph / BFS / DFS` | 24 | 14 | 19 | 21 | 24 | 20 | 22 |
| `Greedy` | 15 | 0 | 28 | 26 | 24 | 47 | 39 |
| `Hashing` | 23 | 26 | 26 | 30 | 17 | 12 | 16 |

## Per-Class Test F1 (6-Class Task)

| Class | Support | `rule_based_keyword_classifier` | `tfidf_logistic_regression` | `MiniLM:all-MiniLM-L6-v2:unweighted` | `MiniLM:all-MiniLM-L6-v2:sqrt_inverse` | `MiniLM:all-MiniLM-L6-v2:inverse_freq` | `MiniLM:all-MiniLM-L6-v2:inverse_freq:len384` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Dynamic Programming` | 52 | 0.4275 | 0.5319 | 0.6202 | 0.5536 | 0.5882 | 0.5366 |
| `Sliding Window` | 22 | 0.3590 | 0.5778 | 0.0000 | 0.6522 | 0.6939 | 0.6786 |
| `Binary Search` | 18 | 0.1000 | 0.3529 | 0.0000 | 0.0870 | 0.3636 | 0.2581 |
| `Graph / BFS / DFS` | 24 | 0.6842 | 0.7442 | 0.7556 | 0.7500 | 0.6818 | 0.6522 |
| `Greedy` | 15 | 0.0000 | 0.2791 | 0.0488 | 0.2051 | 0.4194 | 0.4074 |
| `Hashing` | 23 | 0.1633 | 0.4490 | 0.3774 | 0.5000 | 0.4000 | 0.5641 |

## All 10 AlgoLens Pattern Classes — Exact Raw Support

Across all 10 AlgoLens patterns: `631/2016` (`31.3%`) mapped train+val problems and `52/162` (`32.1%`) mapped test problems carry `>=2` pattern tags.

| Pattern Class | Included in 6-Class? | Train+Val Primary | Train+Val Multi-Label | Test Primary | Test Multi-Label |
| --- | :---: | ---: | ---: | ---: | ---: |
| `Dynamic Programming` | Yes | 511 | 511 | 52 | 52 |
| `Sliding Window` | Yes | 108 | 122 | 22 | 22 |
| `Binary Search` | Yes | 192 | 246 | 18 | 25 |
| `Graph / BFS / DFS` | Yes | 349 | 420 | 24 | 27 |
| `Greedy` | Yes | 284 | 373 | 15 | 26 |
| `Hashing` | Yes | 336 | 540 | 23 | 51 |
| `Recursion / Backtracking` | No (sparse) | 74 | 137 | 3 | 6 |
| `Two Pointers` | No (sparse) | 90 | 195 | 4 | 8 |
| `Stack / Queue` | No (sparse) | 57 | 165 | 1 | 3 |
| `Linked List` | No (sparse) | 15 | 48 | 0 | 0 |

## Supplemental 10-Class Multi-Label Experiment (Separate Benchmark)

- **Model:** `TfidfVectorizer + OneVsRest(LogisticRegression)` (tuned on val micro-F1, `C=4.0`, `class_weight=balanced`, threshold `0.4`, elapsed `2.82s`)
- **Splits:** Train `1612` / Val `404` / Test `162`
- **Val:** micro-F1 `0.5757`, macro-F1 (all 10) `0.5740`, samples-F1 `0.5849`, Hamming loss `0.1416`
- **Test:** micro-F1 **`0.5506`**, macro-F1 (9 present classes) `0.4740`, macro-F1 (all 10 incl. 0-support Linked List) `0.4266`, samples-F1 `0.5486`, Hamming loss `0.1481`, subset acc `0.2099`

| Class | Test Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| `Dynamic Programming` | 52 | 0.5672 | 0.7308 | 0.6387 |
| `Sliding Window` | 22 | 0.6250 | 0.6818 | 0.6522 |
| `Binary Search` | 25 | 0.3158 | 0.4800 | 0.3810 |
| `Graph / BFS / DFS` | 27 | 0.7692 | 0.7407 | 0.7547 |
| `Greedy` | 26 | 0.2931 | 0.6538 | 0.4048 |
| `Hashing` | 51 | 0.5132 | 0.7647 | 0.6142 |
| `Recursion / Backtracking` | 6 | 0.2500 | 0.3333 | 0.2857 |
| `Two Pointers` | 8 | 0.3333 | 0.3750 | 0.3529 |
| `Stack / Queue` | 3 | 0.1250 | 0.3333 | 0.1818 |
| `Linked List` | 0 | 0.0000 | 0.0000 | 0.0000 |

## Leakage & Near-Duplicate Audit

- **Exact overlap (raw train vs raw test):** `task_id=0`, `question_id=0`, `normalized_desc=0`
- **Near-duplicate TF-IDF cosine (`>= 0.90`):**
  - Held-out **test -> train+val**: **`0`** pairs `>= 0.90` (`0` pairs `>= 0.80`, max cosine `0.7175`; `1` shared base slug: `['paint-house']`). Test split is clean.
  - Random stratified **val -> train**: **`10`** pairs `>= 0.90` (`14` pairs `>= 0.80`, max cosine `0.9950`; `31` shared LeetCode I/II base slugs). Validation scores are therefore slightly optimistic relative to the temporal test split.

## Limitations & Caveats

- **Multi-label ambiguity:** 29.9% of the 6-class test split (32.1% across all 10 classes) carries `>=2` AlgoLens tags; priority ordering makes `Dynamic Programming` retain 100% of its appearances while `Hashing` (priority #6) loses 54.9% of its test occurrences (23 primary vs 51 multi-label).
- **Small temporal test set (`n=154`):** 95% macro-F1 confidence intervals span roughly `±0.07–0.08`; modest point-estimate differences must be judged via paired bootstrap CIs, not raw rankings.
- **Token truncation:** At `max_length=256`, a large fraction of LeetCode problem descriptions (including trailing constraints) are truncated — see `token_truncation_audit` in `metrics.json`.
- **Rule-based denominator note:** `rule_based_keyword_classifier` emits `OUT_OF_SET` for predictions outside the 6 classes (`16` on test); those count as errors in accuracy/recall/F1 and are omitted from the 6×6 confusion matrix (`sum=138`).
- **Not deployed in production:** Heavy `torch`/`transformers` dependencies remain isolated under `ml_experiments/leetcode_pattern_clf/requirements.txt` and are not loaded by AlgoLens's Render API.
