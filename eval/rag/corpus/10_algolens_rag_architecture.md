# AlgoLens Platform Architecture and RAG Pipeline

## Inference and Pattern Classification
AlgoLens exposes a FastAPI v1 backend paired with a Next.js 15 TypeScript frontend. Incoming coding problems pass through `_is_non_problem()` in `analyze_service.py` to reject greetings such as "hi" or "hello", then through a deterministic keyword classifier (`backend/app/core/classifier.py`) covering 10 DSA pattern categories and 95 keywords using word-boundary regex matching for single words. Groq serves LLM completions via `openai/gpt-oss-20b` by default (with `reasoning_effort="low"`, `include_reasoning=False`, and `+384` completion-token headroom), falling back once to `llama-3.1-8b-instant` only on HTTP 404 or decommissioned-model errors (not on HTTP 429 quota errors).

## Multi-Format Ingestion and Chunking
`RAGService` (`backend/app/services/rag_service.py`) accepts `.pdf` (`pypdf`), `.docx` (`python-docx`), `.pptx` (`python-pptx`), `.xlsx`/`.xlsm` (`openpyxl`), `.csv`, `.json`, and 30 text/code extensions. Images and scanned PDFs are rejected because OCR is disabled. Extracted text is normalized and split with `RecursiveCharacterTextSplitter` (`chunk_size=900`, `chunk_overlap=160`).

## Three-Tier 384-Dim Embeddings and Vector Store
1. HuggingFace Inference Router (`sentence-transformers/all-MiniLM-L6-v2` feature-extraction, batch size 32).
2. Local ONNX fallback via ChromaDB `DefaultEmbeddingFunction()` (`all-MiniLM-L6-v2`).
3. Zero-dependency `lexical-hash-384` fallback using signed `blake2b` feature hashing over stemmed words (weight `3.0`), character 3-grams (`0.3`), and word bigrams (`0.8`), L2-normalized. If fallback switches vector spaces mid-session, `_ensure_embed_mode()` re-indexes stored chunks automatically.

ChromaDB stores vectors in collection `algolens_knowledge` using `hnsw:space: cosine` (ephemeral in-memory unless `CHROMA_PERSISTENT=true`).

## LangGraph Workflow and Execution Tracer
`build_rag_graph()` (`graph_workflow.py`) compiles a stateful `StateGraph` (`retrieve -> grade -> generate | fallback -> END`). Chunks whose best cosine similarity score falls below `0.05` skip the LLM grader and route straight to `fallback`. Separately, `VisualizeService` traces user Python snippets using `sys.settrace` inside restricted `SAFE_BUILTINS`, blocking imports/classes/lambdas/try/with/yield and enforcing `MAX_STEPS = 200` and `EXEC_TIMEOUT_SEC = 3.0`.
