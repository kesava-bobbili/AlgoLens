"""Shared fixtures for the AlgoLens backend test suite.

External services (Groq, HuggingFace, GitHub) are patched so tests run
deterministically offline without consuming paid API credits.
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("GROQ_API_KEY", "test-dummy-key")
os.environ.setdefault("HF_TOKEN", "test-dummy-hf-token")
os.environ.setdefault("CORS_ALLOW_ALL", "true")
os.environ.setdefault("CHROMA_PERSISTENT", "false")

from app.config import get_settings  # noqa: E402

get_settings.cache_clear()


@pytest.fixture()
def client() -> TestClient:
    """Fresh TestClient wrapping the real FastAPI app with Groq mocked."""
    with patch("app.llm.client.Groq"):
        from app.main import app

        with TestClient(app) as c:
            yield c


@pytest.fixture()
def mock_llm() -> MagicMock:
    """Pre-configured MagicMock replacing LLMClient."""
    llm = MagicMock()
    llm._complete.return_value = "RELEVANT"
    llm.complete.return_value = "RELEVANT"
    llm.explain_problem.return_value = "Mock AI explanation"
    llm.interview_question.return_value = "Mock opening question?"
    llm.interview_evaluate.return_value = "SCORE: 8\nFEEDBACK: Good.\nFOLLOW_UP: DONE"
    llm.answer_with_context.return_value = "Mock RAG answer grounded in context"
    llm.analyze_github_repo.return_value = "Mock AI repo analysis"
    return llm


@pytest.fixture()
def mock_embed():
    """Patch RAGService._embed to return deterministic normalized 384-dim vectors."""

    def fake_embed(texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            h = abs(hash(text)) % (10**9)
            raw = [((h + i) % 1000) / 1000.0 + 0.001 for i in range(384)]
            vectors.append(raw)
        return vectors

    with patch("app.services.rag_service.RAGService._embed", side_effect=fake_embed) as m:
        yield m


@pytest.fixture()
def mock_hf_requests():
    """Patch requests.post used by RAGService._embed for HF Router API."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = [[(i % 1000) / 1000.0 for i in range(384)]]
    with patch("app.services.rag_service.requests.post", return_value=mock_resp) as m:
        yield m
