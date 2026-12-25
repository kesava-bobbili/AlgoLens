"""Tests for FastAPI API endpoints, validation, and safe error handling."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch


class TestHealthEndpoint:
    def test_root_returns_200(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        data = resp.json()
        assert data["message"] == "AlgoLens API is live"
        assert "version" in data
        assert data["docs"] == "/docs"

    def test_legacy_patterns_endpoint(self, client):
        resp = client.get("/patterns")
        assert resp.status_code == 200
        assert resp.json()["total"] == 10


class TestAnalyzeEndpoint:
    def test_analyze_valid_input(self, client):
        with patch(
            "app.api.v1.analyze._service._llm.explain_problem",
            return_value="Mock explanation",
        ):
            resp = client.post(
                "/api/v1/analyze",
                json={"problem_text": "Find the maximum sum subsequence with optimal structure"},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["pattern"] == "Dynamic Programming"
        assert data["ai_explanation"] == "Mock explanation"
        assert {"confidence", "time_complexity", "space_complexity", "all_matches"} <= data.keys()

    def test_analyze_greeting_short_circuits_llm(self, client):
        with patch("app.api.v1.analyze._service._llm.explain_problem") as explain:
            resp = client.post("/api/v1/analyze", json={"problem_text": "hello!"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["pattern"] == "Not a Coding Problem"
        assert data["time_complexity"] == "N/A"
        explain.assert_not_called()

    def test_analyze_empty_input_rejected(self, client):
        assert client.post("/api/v1/analyze", json={"problem_text": ""}).status_code == 422

    def test_analyze_missing_field_rejected(self, client):
        assert client.post("/api/v1/analyze", json={}).status_code == 422

    def test_analyze_too_long_input_rejected(self, client):
        assert client.post("/api/v1/analyze", json={"problem_text": "x" * 10001}).status_code == 422


class TestPatternsEndpoint:
    def test_patterns_returns_all_ten(self, client):
        resp = client.get("/api/v1/patterns")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 10
        assert "Dynamic Programming" in data["patterns"]


class TestVisualizeEndpoint:
    def test_visualize_valid_code(self, client):
        resp = client.post("/api/v1/visualize/trace", json={"code": "x = 42\ny = x + 1"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["error"] is None
        assert len(data["steps"]) > 0

    def test_visualize_empty_code_rejected(self, client):
        assert client.post("/api/v1/visualize/trace", json={"code": ""}).status_code == 422

    def test_visualize_missing_code_rejected(self, client):
        assert client.post("/api/v1/visualize/trace", json={}).status_code == 422

    def test_visualize_import_returns_error(self, client):
        resp = client.post("/api/v1/visualize/trace", json={"code": "import os"})
        assert resp.status_code == 200
        assert resp.json()["error"] is not None
        assert resp.json()["steps"] == []

    def test_visualize_syntax_error_returns_error(self, client):
        resp = client.post("/api/v1/visualize/trace", json={"code": "if True"})
        assert resp.status_code == 200
        assert resp.json()["error"] is not None

    def test_visualize_unexpected_exception_does_not_leak_detail(self, client):
        with patch(
            "app.api.v1.visualize._service.trace",
            side_effect=RuntimeError("/secret/internal/path"),
        ):
            resp = client.post("/api/v1/visualize/trace", json={"code": "x = 1"})
        assert resp.status_code == 500
        assert "/secret/internal/path" not in resp.json()["detail"]


class TestGitHubEndpoint:
    def test_github_empty_url_rejected(self, client):
        assert client.post("/api/v1/github/analyze", json={"repo_url": ""}).status_code == 422

    def test_github_missing_url_rejected(self, client):
        assert client.post("/api/v1/github/analyze", json={}).status_code == 422

    def test_github_invalid_host_returns_400(self, client):
        resp = client.post(
            "/api/v1/github/analyze",
            json={"repo_url": "https://gitlab.com/owner/repo"},
        )
        assert resp.status_code == 400

    def test_github_unexpected_error_returns_sanitized_502(self, client):
        with patch(
            "app.api.v1.github._service.analyze",
            new=AsyncMock(side_effect=RuntimeError("internal stack secret")),
        ):
            resp = client.post(
                "/api/v1/github/analyze",
                json={"repo_url": "https://github.com/owner/repo"},
            )
        assert resp.status_code == 502
        assert "internal stack secret" not in resp.json()["detail"]


class TestKnowledgeEndpointValidation:
    def test_query_empty_question_rejected(self, client):
        assert client.post("/api/v1/knowledge/query", json={"question": ""}).status_code == 422

    def test_query_missing_question_rejected(self, client):
        assert client.post("/api/v1/knowledge/query", json={}).status_code == 422

    def test_similar_empty_text_rejected(self, client):
        assert client.post("/api/v1/knowledge/similar", json={"problem_text": ""}).status_code == 422

    def test_top_k_out_of_range_rejected(self, client):
        resp = client.post(
            "/api/v1/knowledge/query",
            json={"question": "valid question", "top_k": 99},
        )
        assert resp.status_code == 422

    def test_knowledge_stats_returns_expected_schema(self, client):
        with patch(
            "app.api.v1.knowledge._service.stats",
            return_value={
                "chunks": 0,
                "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                "vector_store": "ChromaDB",
            },
        ):
            resp = client.get("/api/v1/knowledge/stats")
        assert resp.status_code == 200
        assert resp.json()["vector_store"] == "ChromaDB"
