# AlgoLens — AI Engineering Copilot

<p align="center">
  <strong>Full-stack code intelligence, execution tracing, mock interviews, GitHub review, and RAG knowledge platform.</strong>
</p>

<p align="center">
  Pattern detection · Execution visualization · Interview simulation · GitHub analysis · RAG knowledge base
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Next.js-15-black?style=flat-square&logo=next.js" alt="Next.js" />
  <img src="https://img.shields.io/badge/FastAPI-0.110+-009688?style=flat-square&logo=fastapi" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Groq-gpt--oss--20b_%2F_LLaMA_3.1-f55036?style=flat-square" alt="Groq" />
  <img src="https://img.shields.io/badge/RAG-LangChain_+_LangGraph_+_ChromaDB-22c55e?style=flat-square" alt="RAG" />
  <img src="https://img.shields.io/badge/Tests-173_passing_(93%25_cov)-16a34a?style=flat-square" alt="Tests" />
  <img src="https://img.shields.io/badge/TypeScript-5.7-3178C6?style=flat-square&logo=typescript" alt="TypeScript" />
</p>

---

## Problem & Solution

Engineers preparing for technical interviews and onboarding to unfamiliar codebases juggle separate tools for pattern identification, code tracing, mock interviews, repo reviews, and searching personal notes. **AlgoLens** combines all five workflows into one FastAPI + Next.js 15 app backed by Groq LLMs, a stateful LangGraph RAG pipeline, ChromaDB vector search, and a 3-tier 384-dim embedding fallback chain (`HF Router → local ONNX MiniLM → lexical-hash-384`) that keeps retrieval usable offline.

| Analyze | Visualizer | Interview | GitHub |
|---------|------------|-----------|--------|
| ![Analyze](docs/analyze.png) | ![Visualizer](docs/visualize.png) | ![Interview](docs/interview.png) | ![GitHub](docs/repo.png) |

**Live demo:** [algo-lens-gilt.vercel.app](https://algo-lens-gilt.vercel.app) *(run locally via [Setup](#setup); the offline ML experiment and pending QA/eval upgrades below are not yet pushed or deployed).*

---

## Architecture

```mermaid
flowchart TB
  subgraph client ["Next.js 15 · apps/web"]
    Landing[Landing Page]
    Analyze[Analyze UI]
    Viz[Visualizer UI]
    Interview[Interview UI]
    GitHub[GitHub UI]
    Knowledge[Knowledge Base UI]
  end

  subgraph api ["FastAPI · backend/app"]
    Router[API v1 Router]
    Svc[Services Layer]
    Core[Keyword Classifier]
    LLM[Groq Client]
    RAG[RAG Service]
    VectorDB[ChromaDB Store]
    Graph[LangGraph StateGraph]
  end

  subgraph external ["External / Offline Fallback"]
    GroqAPI[Groq API]
    GH[GitHub REST API]
    HF[HF Router / Local ONNX MiniLM / lexical-hash-384]
  end

  Landing --> Analyze
  Analyze --> Router
  Viz --> Router
  Interview --> Router
  GitHub --> Router
  Knowledge --> Router
  Router --> Svc
  Svc --> Core
  Svc --> LLM
  Svc --> RAG
  RAG --> VectorDB
  RAG --> HF
  RAG --> Graph
  Graph --> LLM
  LLM --> GroqAPI
  Svc --> GH
```

### Project structure

```text
AlgoLens/
├── apps/web/                         # Next.js 15 + React 19 + TypeScript frontend
├── backend/
│   ├── app/                          # FastAPI routes, classifier, LLM client, RAG & LangGraph
│   ├── tests/                        # 13 pytest files (173 tests, 93.40% statement coverage)
│   ├── pyproject.toml                # pytest config (pythonpath = ["."], asyncio_mode = "auto")
│   └── requirements-dev.txt          # Backend runtime + pytest/coverage deps
├── eval/rag/                         # 22-doc / 77-query RAG eval + offline answer/safety checks
├── ml_experiments/
│   └── leetcode_pattern_clf/         # Decoupled HF/PyTorch experiment (NOT in Render API)
├── docs/ML_EVALUATION_REPORT.md      # Full metrics, audits, reconciliation & limitations
├── .github/workflows/ci.yml          # CI workflow (runs on push/PR to main)
├── render.yaml                       # Render backend deployment
└── docker-compose.yml
```

---

## Verified Benchmark & Quality Highlights

Full methodology, error analysis, and caveats live in [docs/ML_EVALUATION_REPORT.md](docs/ML_EVALUATION_REPORT.md).

### 1. RAG Retrieval Benchmark (`eval/rag/`, 22 docs → 56 chunks, 67 answerable + 10 unanswerable)

| Retriever | Status | Recall@1 | Recall@5 | Hit@5 | Doc MRR@5 | Query p50 (ms) | Unans. AUROC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `onnx-minilm-l6-v2` | prod | 0.6940 | 0.9925 | 1.0000 | 0.8662 | 76.35 | 0.9716 |
| `lexical-hash-384` | prod fallback | 0.5672 | 0.8955 | 0.9254 | 0.7617 | 0.77 | 0.8881 |
| `bm25-lexical` | baseline | **0.7910** | 0.9776 | 0.9851 | **0.9246** | **0.09** | **0.9746** |
| `hybrid-rrf` (`k=60`) | research only | 0.7761 | **1.0000** | **1.0000** | 0.9234 | 76.46 | 0.9381 |

- **Key finding:** On a compact 22-doc technical corpus, Okapi BM25 beats dense MiniLM on Recall@1 and MRR@5 and queries ~850× faster in local single-pass benchmarks (`0.09` vs `76.35` ms p50 across the same 67 answerable queries after 2 unmeasured warmup queries; see [eval/rag/results/rag_eval_summary.md](eval/rag/results/rag_eval_summary.md) for index/p95 latencies), while MiniLM gives calibrated cosine scores and strong paraphrase coverage. Unanswerable queries (10 dev + 16 frozen holdout) are scored **separately** from Recall@k.
- **Mode-aware cosine short-circuit gate (`graph_workflow.py` + `rag_service.py`):** Dynamically applies **`0.25`** for `hf-minilm`/`local-minilm` and **`0.05`** for `lexical-hash-384` (selected strictly on dev with `max_frr=0.00`, evaluated on frozen disjoint `eval/rag/threshold_holdout.json` — `16` ans + `16` unans). On the **unseen holdout**, MiniLM `0.25` cuts FAR from `100.00%` (`16/16`) → **`37.50%` (`6/16`, 62.50% rejected)** at **`0.00%` FRR (`0/16`)**, while `lexical-hash-384` safely stays at `0.05` (using `0.25` there would falsely reject `40.30%` of dev answerables).
- **Offline answer/citation/safety eval (`eval/rag/evaluate_answers.py`):** **12/12** fixture checks and **7/7** runtime safety checks pass (live Groq generation quality is **untested offline**).

### 2. Decoupled ML Experiment (`ml_experiments/leetcode_pattern_clf/`, 6-class temporal test `n=154`)

| Model | Val Macro-F1 | Test Macro-F1 | 95% Paired Bootstrap CI | Note |
| --- | ---: | ---: | :---: | --- |
| `rule_based_keyword_classifier` | 0.3019 | 0.2890 | [0.2239, 0.3509] | Existing `classifier.py` (16 out-of-set preds) |
| `tfidf_logistic_regression` ★ | **0.5627** | 0.4891 | [0.4074, 0.5617] | Val-selected winner (no test peeking) |
| `all-MiniLM-L6-v2` (`inverse_freq`) | 0.5079 | **0.5245** | [0.4378, 0.5977] | Diff vs TF-IDF `+0.0353` (`p=0.42`, **not sig.**) |

- Supplemental **10-class multi-label** `OneVsRest(TF-IDF + LogReg)` (`test=162`): **0.5506 micro-F1**, `0.4740` macro-F1 (9 present classes).
- Heavy `torch`/`transformers`/`scikit-learn` dependencies are isolated in `ml_experiments/leetcode_pattern_clf/requirements.txt` and are **not deployed** in the Render API.

### 3. Test Suite, Frontend & CI

- **Backend:** **173 passed** (`1.86s` / `93.40%` statement coverage on Python `3.14.5`; `2.08s` / `88.33%` coverage / `0` warnings on Python `3.11.5` — lower only because `visualize_service.py`'s `sys.settrace` replaces `coverage.py`'s hook on 3.11, whereas 3.12+ uses PEP 669 `sys.monitoring`) across 13 test files (`classifier.py`, `graph_workflow.py`, `interview_service.py`, `llm/client.py`, `api/v1/knowledge.py`, `api/v1/interview.py` at 100%; `visualize_service.py` 99% on 3.14; `github_service.py` 98%; `rag_service.py` 84%).
- **Frontend (`apps/web/`):** `npm run lint`, `npx tsc --noEmit`, and `npm run build` (`9/9` static pages) all pass.
- **CI (`.github/workflows/ci.yml`):** YAML valid, least-privilege `permissions: contents: read`, and all backend/frontend commands verified locally on Python `3.11.5` and Node 20 (direct deps pinned in `backend/requirements.txt` and `backend/requirements-dev.txt`).

---

## Setup

### Backend (Python 3.11; CI, Dockerfile, and Render target Python 3.11)

```bash
git clone https://github.com/kesava-bobbili/AlgoLens.git
cd AlgoLens
python3 -m venv venv && source venv/bin/activate
pip install -r backend/requirements-dev.txt
cp .env.example .env   # set GROQ_API_KEY (and optional HF_TOKEN, GITHUB_TOKEN)
./scripts/dev-backend.sh
```

API: `http://localhost:8000` · Docs: `http://localhost:8000/docs`

### Frontend

```bash
cd apps/web
cp .env.local.example .env.local
npm install
npm run dev
```

App: `http://localhost:3000`

### Reproducible Checks & Evaluations

```bash
# Backend tests + coverage (same gate as CI)
cd backend && pytest --cov=app --cov-report=term-missing --cov-fail-under=80

# RAG retrieval benchmark + dev-vs-holdout threshold calibration (use --retrievers lexical-hash-384 bm25-lexical if ONNX model not cached)
python eval/rag/evaluate_rag.py

# Deterministic offline answer/citation/routing/safety checks (zero paid API calls)
python eval/rag/evaluate_answers.py

# Frontend checks
cd apps/web && npm run lint && npx tsc --noEmit && npm run build

# Decoupled HF/PyTorch experiment (separate venv, downloads Apache-2.0 LeetCodeDataset)
pip install -r ml_experiments/leetcode_pattern_clf/requirements.txt
python ml_experiments/leetcode_pattern_clf/train_and_eval.py --smoke-test
python ml_experiments/leetcode_pattern_clf/train_and_eval.py
```

---

## API Overview & Examples

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Health check |
| `POST` | `/api/v1/analyze` | Classify DSA pattern & explain with Groq LLM |
| `GET` | `/api/v1/patterns` | List the 10 supported DSA patterns |
| `POST` | `/api/v1/visualize/trace` | Line-by-line AST-validated Python execution trace |
| `POST` | `/api/v1/interview/start` | Start a multi-turn mock interview |
| `POST` | `/api/v1/interview/respond` | Submit an answer for scored feedback & follow-up |
| `POST` | `/api/v1/github/analyze` | Fetch GitHub metadata/tree/README & review architecture |
| `POST` | `/api/v1/knowledge/ingest` | Upload & index notes, PDFs, Office docs, CSV, JSON, code |
| `POST` | `/api/v1/knowledge/query` | Ask a LangGraph-orchestrated RAG question |
| `POST` | `/api/v1/knowledge/similar` | Retrieve semantically similar indexed chunks |
| `GET` | `/api/v1/knowledge/stats` | Inspect vector store chunk count & embedding mode |

```bash
# Analyze a problem
curl -X POST http://localhost:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{"problem_text": "Find the maximum sum subarray of size k in a contiguous window"}'

# Trace Python code (imports/dangerous builtins blocked)
curl -X POST http://localhost:8000/api/v1/visualize/trace \
  -H "Content-Type: application/json" \
  -d '{"code": "def fib(n):\n    return n if n <= 1 else fib(n-1) + fib(n-2)\nprint(fib(4))"}'

# Query indexed knowledge base
curl -X POST http://localhost:8000/api/v1/knowledge/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How does Kahn topological sort detect cycles?", "top_k": 5}'
```

---

## Environment Variables

| Variable | Where | Required | Description |
|----------|-------|----------|-------------|
| `GROQ_API_KEY` | Backend `.env` | Yes (for LLM) | Groq API key (`openai/gpt-oss-20b` with `llama-3.1-8b-instant` fallback) |
| `HF_TOKEN` | Backend `.env` | No | HuggingFace token (falls back to local ONNX MiniLM, then `lexical-hash-384`) |
| `GITHUB_TOKEN` | Backend `.env` | No | Raises GitHub REST API rate limits |
| `CORS_ALLOW_ALL` | Backend `.env` | No | `true` for local dev |
| `CHROMA_PERSISTENT` | Backend `.env` | No | `true` for persistent local vector DB (default: in-memory) |
| `NEXT_PUBLIC_API_URL` | `apps/web/.env.local` | Yes | Backend API base URL |

---

## Honest Limitations & Next Steps

- **Unverified live LLM generation:** Offline RAG answer checks validate citations, routing, and safety guards using fixtures — live Groq faithfulness/hallucination rate requires a user-supplied `GROQ_API_KEY` and remains untested offline.
- **RAG near-misses & backlog:** Mode-aware cosine gating (`0.25` MiniLM / `0.05` `lexical-hash-384`) filters low-score off-domain misses (`62.50%` rejected on frozen holdout at `0.00%` FRR), while high-similarity in-domain near-misses (e.g., Raft/Paxos, Bloom formulas) still require the LLM relevance grader (and `lexical-hash-384` cannot gate aggressively without high false rejections). Remaining deferred items include `source_id` upload deduplication, streaming upload-size checks before `file.read()`, preserving blank lines/indentation in `_normalize_text()`, and replacing `lexical-hash-384` fallback with Okapi BM25.
- **Small ML test set & runtime note:** `n=154` yields wide bootstrap CIs (`±0.07–0.08`) and `32.1%` of problems carry `>=2` AlgoLens tags. Direct backend deps are pinned to Python `3.11.5`-verified versions in `backend/requirements.txt` (transitive deps are not hash-locked); running under Python `3.14.5` emits 1 upstream `chromadb` `asyncio.iscoroutinefunction` `DeprecationWarning` (absent on Python `3.11.5`).
- **Planned features:** Streaming SSE responses, Redis-backed interview sessions, user accounts/history, light mode, and live RRF/BM25 fallback integration.

---

## License

MIT — built with Groq · FastAPI · LangChain · LangGraph · ChromaDB · Next.js
