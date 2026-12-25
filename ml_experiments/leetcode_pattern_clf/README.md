# LeetCode DSA Pattern Classification Experiment

Reproducible supervised NLP benchmark on **`newfacade/LeetCodeDataset`** (revision `215604aeed660029df7de2fea5a4d7b6ed476a08`, Apache-2.0) comparing three model families on a temporally held-out 2024–2025 split (`n=154`, zero exact `task_id` / `question_id` / normalized-text overlap):

1. **Rule-based baseline** — AlgoLens's existing keyword/regex classifier (`backend/app/core/classifier.py`, 10 patterns, 95 keywords).
2. **TF-IDF + Logistic Regression** — `scikit-learn` baseline tuning `C`, n-grams, `max_features`, and `class_weight` (`"balanced"` vs `None`) strictly on validation macro-F1.
3. **Fine-tuned Hugging Face Transformer** — `sentence-transformers/all-MiniLM-L6-v2` (`AutoModelForSequenceClassification`) trained with PyTorch AdamW + dynamic batch padding across three loss-weighting schemes (`unweighted`, `sqrt_inverse`, `inverse_freq`) at `max_length=256`, plus a `max_length=384` ablation on the val-best weighting scheme. Best epoch and model selection use **validation macro-F1 only**.
4. **Supplemental 10-class multi-label benchmark** — `TfidfVectorizer + OneVsRest(LogisticRegression)` across ALL 10 AlgoLens patterns (reported separately from the 6-class single-label benchmark).

> **Deployment note:** All ML dependencies (`torch`, `transformers`, `scipy`, `matplotlib`) live strictly in this folder's `requirements.txt` and are **NOT** added to `backend/requirements.txt` or deployed inside the Render API (<512 MB RAM footprint).

## Headline Test Results (6-Class Temporal Split, n=154, seed=42)

| Model | Val Macro-F1 | Test Macro-F1 | 95% Bootstrap CI (2,000) | Test Acc | Time (s) |
| --- | ---: | ---: | :---: | ---: | ---: |
| `rule_based_keyword_classifier` | 0.3019 | **0.2890** | [0.2239, 0.3509] | 0.3442 | 0.40 |
| `tfidf_logistic_regression` (val winner) | **0.5627** | **0.4891** | [0.4074, 0.5617] | 0.5000 | 7.31 |
| `all-MiniLM-L6-v2:unweighted` (`len=256`) | 0.3523 | 0.3003 | [0.2516, 0.3457] | 0.4416 | 160.15 |
| `all-MiniLM-L6-v2:sqrt_inverse` (`len=256`) | 0.5039 | 0.4580 | [0.3838, 0.5252] | 0.5130 | 149.81 |
| `all-MiniLM-L6-v2:inverse_freq` (`len=256`) | 0.5079 | **0.5245** | [0.4378, 0.5977] | 0.5390 | 148.47 |
| `all-MiniLM-L6-v2:inverse_freq` (`len=384`) | 0.4957 | 0.5162 | [0.4320, 0.5852] | 0.5325 | 502.62 |

- **Paired significance (test `n=154`):** TF-IDF beats rules (`+0.2002`, 95% CI `[+0.1099, +0.2810]`, `p<0.001`) and MiniLM `inverse_freq` beats rules (`+0.2355`, `[+0.1386, +0.3254]`, `p<0.001`). **MiniLM `inverse_freq` vs TF-IDF (`+0.0353`, `[-0.0523, +0.1249]`, `p=0.4200`) is NOT statistically significant.**
- **Supplemental 10-class multi-label (`OneVsRest TF-IDF+LogReg`, `test=162`):** micro-F1 `0.5506`, macro-F1 `0.4740` (9 present classes; `0.4266` across all 10 including 0-support `Linked List`).
- See [results/summary.md](results/summary.md), [results/confusion_matrices.png](results/confusion_matrices.png), [results/comparison.csv](results/comparison.csv), [results/per_class_f1.csv](results/per_class_f1.csv), [results/test_predictions.csv](results/test_predictions.csv), and [results/metrics.json](results/metrics.json).

## Key Limitations

- **Multi-label ambiguity:** `29.9%` of 6-class test (`32.1%` across all 10 patterns) carries `>=2` AlgoLens tags; priority #6 `Hashing` loses `54.9%` of its test occurrences (`23` primary vs `51` multi-label).
- **Greedy over-prediction under `inverse_freq`:** Down-weighting `Dynamic Programming` (`0.58`) relative to `Greedy` (`1.05`) drives `47` Greedy predictions for `15` test support (`precision=0.2766, recall=0.8667`). `sqrt_inverse` reduces Greedy predictions to `24` but under-predicts `Binary Search` (`5` of `18`), dropping test macro-F1 to `0.4580`; `unweighted` collapses `Sliding Window` and `Binary Search` to `0.0000` F1.
- **Validation vs temporal test:** Random stratified `val->train` has `10` near-duplicate pairs (`cos>=0.90`, `31` shared I/II base slugs), making val slightly optimistic. Held-out `test->train+val` has `0` pairs `>=0.80` (max `0.7175`).
- **Token truncation:** At `max_length=256`, `70.4%` of train and `87.0%` of test descriptions truncate trailing examples/constraints (raising to `384` did not improve val or test macro-F1).

## Reproducing

Requirements: **Python 3.11+** (verified on `3.11.5`; exact library versions recorded in `results/metrics.json` under `environment`). PyTorch automatically selects the first available accelerator (`cuda` → `mps` → `cpu`).

Dataset acquisition: if `data/train.jsonl` and `data/test.jsonl` are absent, `train_and_eval.py` downloads them automatically from Hugging Face (`newfacade/LeetCodeDataset`, Apache-2.0):
- `https://huggingface.co/datasets/newfacade/LeetCodeDataset/resolve/main/LeetCodeDataset-train.jsonl` (pinned ref run revision `215604aeed660029df7de2fea5a4d7b6ed476a08`, SHA-256 `ef7d64d34b092859607c1010bdd23540860a8cfff2ed7aeb0fe82e0ad524919b`)
- `https://huggingface.co/datasets/newfacade/LeetCodeDataset/resolve/main/LeetCodeDataset-test.jsonl` (SHA-256 `aec951945feb555b4c72783519452a7a0437ca8c6e5624a83d0ae888718fa4ed`)

To verify exact dataset identity if Hugging Face `main` advances, compare local `sha256sum` against the hashes above (or fetch from `/resolve/215604aeed660029df7de2fea5a4d7b6ed476a08/` into `data/train.jsonl` and `data/test.jsonl`).

Run from the repository root:

```bash
python3.11 -m venv ml_venv
source ml_venv/bin/activate
pip install -r ml_experiments/leetcode_pattern_clf/requirements.txt

# Fast offline smoke test (no network downloads, uses synthetic fixture + tiny 1-layer BERT if uncached; never overwrites results/)
python ml_experiments/leetcode_pattern_clf/train_and_eval.py --smoke-test

# Baselines + 10-class multi-label only (fast CPU; downloads data/ if missing)
python ml_experiments/leetcode_pattern_clf/train_and_eval.py --skip-transformer

# Full benchmark (~16 min on Apple Silicon MPS; downloads data/ and MiniLM weights on first run)
python ml_experiments/leetcode_pattern_clf/train_and_eval.py --ablate-max-length 384

# Subsequent offline reruns once HF model weights are cached locally
python ml_experiments/leetcode_pattern_clf/train_and_eval.py --local-files-only --ablate-max-length 384
```

Raw datasets (`data/`), model checkpoints (`artifacts/`), and `__pycache__/` are gitignored.
