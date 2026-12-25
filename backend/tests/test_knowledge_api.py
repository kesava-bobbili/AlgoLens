"""HTTP-level tests for the knowledge API routes (api/v1/knowledge.py)."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException

from app.api.v1.knowledge import ingest_knowledge

_SAMPLE_SOURCE = {
    "source_id": "src-1",
    "filename": "notes.md",
    "file_type": "md",
    "chunk_index": 0,
    "text": "Sliding window runs in O(n).",
    "score": 0.92,
}


class TestKnowledgeIngestRoute:
    def test_ingest_valid_file(self, client):
        summary = {
            "files_processed": 1,
            "chunks_indexed": 2,
            "skipped_files": [],
            "message": "Indexed 2 chunks from 1 file.",
        }
        with patch(
            "app.api.v1.knowledge._service.ingest_files",
            new=AsyncMock(return_value=summary),
        ) as mock_ingest:
            resp = client.post(
                "/api/v1/knowledge/ingest",
                files=[("files", ("notes.md", b"# Window\nO(n)", "text/markdown"))],
            )
        assert resp.status_code == 200
        assert resp.json() == summary
        mock_ingest.assert_awaited_once()

    def test_ingest_missing_files_returns_422(self, client):
        assert client.post("/api/v1/knowledge/ingest").status_code == 422

    @pytest.mark.asyncio
    async def test_ingest_empty_list_raises_400(self):
        with pytest.raises(HTTPException) as exc_info:
            await ingest_knowledge(files=[])
        assert exc_info.value.status_code == 400

    def test_ingest_runtime_error_returns_500(self, client):
        with patch(
            "app.api.v1.knowledge._service.ingest_files",
            new=AsyncMock(side_effect=RuntimeError("embedding backend down")),
        ):
            resp = client.post(
                "/api/v1/knowledge/ingest",
                files=[("files", ("notes.md", b"text", "text/markdown"))],
            )
        assert resp.status_code == 500
        assert "embedding backend down" in resp.json()["detail"]


class TestKnowledgeQuerySimilarStatsRoutes:
    def test_query_returns_answer_and_sources(self, client):
        payload = {
            "answer": "Use a sliding window.",
            "sources": [_SAMPLE_SOURCE],
            "retrieval_count": 1,
        }
        with patch(
            "app.api.v1.knowledge._service.answer_question",
            return_value=payload,
        ) as mock_query:
            resp = client.post(
                "/api/v1/knowledge/query",
                json={"question": "How to optimize subarray sums?", "top_k": 3},
            )
        assert resp.status_code == 200
        assert resp.json() == payload
        mock_query.assert_called_once_with("How to optimize subarray sums?", top_k=3)

    def test_query_runtime_error_returns_500(self, client):
        with patch(
            "app.api.v1.knowledge._service.answer_question",
            side_effect=RuntimeError("vector store error"),
        ):
            resp = client.post("/api/v1/knowledge/query", json={"question": "test"})
        assert resp.status_code == 500
        assert "vector store error" in resp.json()["detail"]

    def test_similar_returns_matches_and_forwards_top_k(self, client):
        with patch(
            "app.api.v1.knowledge._service.similar_problem",
            return_value={"matches": [_SAMPLE_SOURCE]},
        ) as mock_sim:
            resp = client.post(
                "/api/v1/knowledge/similar",
                json={"problem_text": "Max sum subarray of size k", "top_k": 4},
            )
        assert resp.status_code == 200
        assert resp.json() == {"matches": [_SAMPLE_SOURCE]}
        mock_sim.assert_called_once_with("Max sum subarray of size k", top_k=4)

    def test_similar_runtime_error_returns_500(self, client):
        with patch(
            "app.api.v1.knowledge._service.similar_problem",
            side_effect=RuntimeError("similar failed"),
        ):
            resp = client.post("/api/v1/knowledge/similar", json={"problem_text": "abc"})
        assert resp.status_code == 500
        assert "similar failed" in resp.json()["detail"]

    def test_stats_runtime_error_returns_500(self, client):
        with patch(
            "app.api.v1.knowledge._service.stats",
            side_effect=RuntimeError("stats failed"),
        ):
            resp = client.get("/api/v1/knowledge/stats")
        assert resp.status_code == 500
        assert "stats failed" in resp.json()["detail"]
