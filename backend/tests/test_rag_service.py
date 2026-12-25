"""Tests for RAGService ingestion, extraction, embeddings, fallback, and retrieval."""

from __future__ import annotations

import io
import json
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import UploadFile

from app.config import Settings, get_settings
from app.services.rag_service import MAX_UPLOAD_BYTES, RAGService, TEXT_EXTENSIONS


@pytest.fixture()
def rag_service(mock_embed, mock_llm):
    import chromadb

    with patch("app.services.rag_service.LLMClient", return_value=mock_llm):
        service = RAGService()
    client = chromadb.Client()
    service._collection = client.create_collection(
        name=f"test_rag_{uuid4().hex}",
        metadata={"hnsw:space": "cosine"},
    )
    return service


@pytest.fixture()
def seeded_rag_service(rag_service, mock_embed):
    docs = [
        "Dynamic programming breaks problems into overlapping subproblems.",
        "The sliding window technique processes subarrays in O(n) time.",
        "Binary search works on sorted arrays in O(log n) time.",
    ]
    ids = [f"seed-{i}" for i in range(len(docs))]
    metadatas = [
        {
            "source_id": f"seed-src-{i}",
            "filename": f"notes_{i}.md",
            "file_type": "md",
            "chunk_index": 0,
        }
        for i in range(len(docs))
    ]
    rag_service._collection.add(
        ids=ids,
        documents=docs,
        metadatas=metadatas,
        embeddings=mock_embed.side_effect(docs),
    )
    return rag_service


def test_embed_uses_dotenv_token_and_inference_router(
    monkeypatch, tmp_path, mock_hf_requests
):
    env_file = tmp_path / ".env"
    env_file.write_text("HF_TOKEN=test-dotenv-token\n", encoding="utf-8")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setitem(Settings.model_config, "env_file", str(env_file))
    get_settings.cache_clear()
    try:
        service = RAGService()
        assert service._embed(["binary search"]) == mock_hf_requests.return_value.json()
    finally:
        get_settings.cache_clear()

    mock_hf_requests.assert_called_once_with(
        "https://router.huggingface.co/hf-inference/models/"
        "sentence-transformers/all-MiniLM-L6-v2/pipeline/feature-extraction",
        headers={"Authorization": "Bearer test-dotenv-token"},
        json={"inputs": ["binary search"]},
        timeout=60,
    )


class TestEmptyKnowledgeBase:
    def test_answer_question_empty_kb_returns_message(self, rag_service, mock_llm):
        result = rag_service.answer_question("What is DP?")
        assert result["retrieval_count"] == 0
        assert result["sources"] == []
        assert "No documents are indexed yet" in result["answer"]
        mock_llm.answer_with_context.assert_not_called()

    def test_retrieve_empty_returns_empty_list(self, rag_service):
        assert rag_service.retrieve("any query") == []

    def test_embed_empty_list_returns_empty(self, rag_service):
        assert rag_service._embed_local([]) == []

    def test_stats_empty_returns_zero_chunks(self, rag_service):
        stats = rag_service.stats()
        assert stats["chunks"] == 0
        assert stats["embedding_model"] == "sentence-transformers/all-MiniLM-L6-v2"
        assert stats["vector_store"] == "ChromaDB"


class TestRetrievalAndModeSwitching:
    def test_retrieve_clamps_top_k_above_collection_count(self, seeded_rag_service):
        # Requesting top_k=10 on a 3-doc collection must not raise.
        results = seeded_rag_service.retrieve("dynamic programming", top_k=10)
        assert len(results) == 3
        assert all(0.0 <= r["score"] <= 1.0 for r in results)

    def test_similar_problem(self, seeded_rag_service):
        result = seeded_rag_service.similar_problem("overlapping subproblems", top_k=2)
        assert len(result["matches"]) == 2

    def test_embed_mode_switch_reindexes_existing_chunks(self, mock_llm):
        import chromadb

        with patch("app.services.rag_service.LLMClient", return_value=mock_llm):
            service = RAGService()
        service._hf_token = ""
        client = chromadb.Client()
        service._collection = client.create_collection(
            name=f"test_reindex_{uuid4().hex}",
            metadata={"hnsw:space": "cosine"},
        )
        # Seed under local-minilm mode with dummy 384-dim vectors, then force switch to lexical-hash.
        service._embed_mode = "local-minilm"
        service._collection.add(
            ids=["c1"],
            documents=["Tamil Nadu Express departure 21:05"],
            metadatas=[{"source_id": "s1", "filename": "ticket.txt", "file_type": "txt", "chunk_index": 0}],
            embeddings=[[1.0] + [0.0] * 383],
        )
        service._local_embedder = Mock_err = MagicMock(side_effect=RuntimeError("onnx down"))
        vecs = service._embed(["departure 21:05"])
        assert Mock_err.called
        assert service._embed_mode == "lexical-hash"
        assert "lexical-hash-384" in service.embedding_model_name
        assert len(vecs[0]) == 384

        # Verify stored chunk was re-indexed into the lexical-hash space (cosine similarity > 0.3).
        hits = service.retrieve("departure 21:05", top_k=1)
        assert len(hits) == 1
        assert hits[0]["score"] > 0.3


class TestAnswerQuestionWithGraph:
    def test_langgraph_path_relevant(self, seeded_rag_service, mock_llm):
        mock_llm._complete.return_value = "RELEVANT"
        result = seeded_rag_service.answer_question("What is dynamic programming?")
        assert result["answer"] == "Mock RAG answer grounded in context"
        assert result["retrieval_count"] > 0
        mock_llm._complete.assert_called_once()
        mock_llm.answer_with_context.assert_called_once()

    def test_langgraph_path_irrelevant(self, seeded_rag_service, mock_llm):
        mock_llm._complete.return_value = "IRRELEVANT"
        result = seeded_rag_service.answer_question("Quantum field theory?")
        assert "does not appear relevant" in result["answer"]
        mock_llm.answer_with_context.assert_not_called()

    def test_fallback_when_graph_unavailable(self, seeded_rag_service, mock_llm):
        with patch.object(seeded_rag_service, "_get_graph", return_value=None):
            result = seeded_rag_service.answer_question("What is DP?")
        mock_llm.answer_with_context.assert_called_once()
        assert result["answer"] == "Mock RAG answer grounded in context"


class TestIngestionAndFileExtraction:
    @pytest.mark.asyncio
    async def test_ingest_valid_markdown_and_skip_oversized(self, rag_service):
        good = UploadFile(filename="notes.md", file=io.BytesIO(b"# DP\nOptimal substructure"))
        too_big = UploadFile(filename="huge.txt", file=io.BytesIO(b"a" * (MAX_UPLOAD_BYTES + 1)))
        empty = UploadFile(filename="empty.txt", file=io.BytesIO(b"   \n  "))

        summary = await rag_service.ingest_files([good, too_big, empty])
        assert summary["files_processed"] == 1
        assert summary["chunks_indexed"] >= 1
        assert len(summary["skipped_files"]) == 2
        assert any("upload limit" in msg for msg in summary["skipped_files"])
        assert any("no extractable text" in msg for msg in summary["skipped_files"])

    def test_split_text_chunks_long_text(self, rag_service):
        chunks = rag_service._split_text("word " * 500)
        assert len(chunks) >= 2
        assert all(len(c) <= 1200 for c in chunks)

    def test_extract_text_formats(self, rag_service):
        assert rag_service._extract_text("notes.txt", b"Hello") == "Hello"
        assert "Header" in rag_service._extract_text("a.md", b"# Header\nBody")
        assert "def foo" in rag_service._extract_text("m.py", b"def foo():\n    return 1")
        assert json.loads(rag_service._extract_text("d.json", b'{"k":"v"}'))["k"] == "v"
        assert "Alice" in rag_service._extract_text("d.csv", b"name,age\nAlice,30")

    def test_extract_docx_pptx_xlsx(self, rag_service):
        from docx import Document
        from openpyxl import Workbook
        from pptx import Presentation

        # DOCX
        doc = Document()
        doc.add_paragraph("Sliding window invariant")
        buf = io.BytesIO()
        doc.save(buf)
        assert "Sliding window invariant" in rag_service._extract_text("n.docx", buf.getvalue())

        # PPTX
        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = "Binary Search Slide"
        buf = io.BytesIO()
        prs.save(buf)
        assert "Binary Search Slide" in rag_service._extract_text("s.pptx", buf.getvalue())

        # XLSX (also verifies clean extraction & close)
        wb = Workbook()
        ws = wb.active
        ws.title = "Complexities"
        ws.append(["Pattern", "Time"])
        ws.append(["BFS", "O(V + E)"])
        buf = io.BytesIO()
        wb.save(buf)
        text = rag_service._extract_text("c.xlsx", buf.getvalue())
        assert "Sheet: Complexities" in text and "O(V + E)" in text

    def test_extract_unsupported_binary_raises(self, rag_service):
        with pytest.raises(ValueError, match="unsupported binary"):
            rag_service._extract_text("scan.png", b"\x89PNG\r\n\x1a\n")
        with pytest.raises(ValueError, match="unsupported binary"):
            rag_service._extract_text("blob.dat", b"hello\x00world")

    def test_retrieve_empty_or_whitespace_query_returns_empty(self, seeded_rag_service):
        assert seeded_rag_service.retrieve("") == []
        assert seeded_rag_service.retrieve("   \n\t ") == []

    def test_retrieve_skips_non_finite_and_non_numeric_distances(self, rag_service):
        rag_service._collection = MagicMock()
        rag_service._collection.count.return_value = 4
        rag_service._collection.query.return_value = {
            "documents": [["nan-doc", "inf-doc", "bad-doc", "valid-doc"]],
            "metadatas": [
                [
                    {"source_id": "s1", "filename": "a.md", "file_type": "md", "chunk_index": 0},
                    {"source_id": "s2", "filename": "b.md", "file_type": "md", "chunk_index": 0},
                    {"source_id": "s3", "filename": "c.md", "file_type": "md", "chunk_index": 0},
                    {"source_id": "s4", "filename": "d.md", "file_type": "md", "chunk_index": 0},
                ]
            ],
            "distances": [[float("nan"), float("inf"), "not-a-number", 0.25]],
        }
        hits = rag_service.retrieve("binary search", top_k=4)
        assert [h["filename"] for h in hits] == ["d.md"]
        assert hits[0]["score"] == 0.75

    def test_embed_rejects_bool_nan_and_inf_vectors(self, mock_hf_requests):
        service = RAGService()
        service._hf_token = "hf-test"
        service._local_embedder = MagicMock(side_effect=RuntimeError("no local fallback"))
        for bad_val in (True, float("nan"), float("inf")):
            mock_hf_requests.return_value.status_code = 200
            mock_hf_requests.return_value.json.return_value = [[bad_val] + [0.1] * 383]
            with pytest.raises(RuntimeError, match="Unexpected MiniLM embedding shape"):
                service._embed(["alpha"])


class TestModeAwareThreshold:
    def test_min_score_threshold_tracks_embed_mode_and_override(self, mock_llm):
        with patch("app.services.rag_service.LLMClient", return_value=mock_llm):
            service = RAGService()
            override = RAGService(min_score_threshold=0.33)
        assert service.min_score_threshold == 0.05
        service._embed_mode = "hf-minilm"
        assert service.min_score_threshold == 0.25
        service._embed_mode = "local-minilm"
        assert service.min_score_threshold == 0.25
        service._embed_mode = "lexical-hash"
        assert service.min_score_threshold == 0.05
        override._embed_mode = "hf-minilm"
        assert override.min_score_threshold == 0.33
        with pytest.raises(ValueError, match="min_score_threshold"):
            RAGService(min_score_threshold=1.5)

    def test_graph_uses_dynamic_threshold_without_rebuilding(self, mock_llm):
        with patch("app.services.rag_service.LLMClient", return_value=mock_llm):
            service = RAGService()
        mock_llm._complete.return_value = "RELEVANT"
        doc = [{"source_id": "s1", "filename": "a.md", "file_type": "md", "chunk_index": 0, "text": "DP", "score": 0.18}]
        with patch.object(service, "retrieve", return_value=doc):
            graph = service._get_graph()
            service._embed_mode = "local-minilm"
            r_minilm = graph.invoke({"question": "off-domain", "sources": []})
            assert r_minilm["is_relevant"] is False
            mock_llm._complete.assert_not_called()

            # Same compiled graph picks up lexical-hash's 0.05 gate after fallback.
            service._embed_mode = "lexical-hash"
            assert service._get_graph() is graph
            r_lex = graph.invoke({"question": "on-domain", "sources": []})
            assert r_lex["is_relevant"] is True
            mock_llm._complete.assert_called_once()

    def test_text_extensions_and_helpers(self, rag_service):
        assert {".py", ".md", ".js", ".txt", ".ts", ".json"} <= TEXT_EXTENSIONS
        assert rag_service._normalize_text("a\n\n  b  \n") == "a\nb"
        assert rag_service._source_id("x.txt", b"1") == rag_service._source_id("x.txt", b"1")
        assert rag_service._source_id("x.txt", b"1") != rag_service._source_id("x.txt", b"2")
        assert "l" in rag_service._decode_text(b"\xe9l\xe8ve")
