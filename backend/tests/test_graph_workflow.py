"""Tests for the LangGraph RAG workflow (graph_workflow.py).

Tests routing decisions (retrieve -> grade -> generate | fallback) matching the
current 0.05 similarity short-circuit threshold and 450-char context preview.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from app.services.graph_workflow import (
    DEFAULT_MIN_SCORE_BY_MODE,
    DEFAULT_MIN_SCORE_THRESHOLD,
    RAGState,
    _build_context_summary,
    _validate_threshold,
    build_rag_graph,
    resolve_min_score_threshold,
)


def _make_sources(
    count: int = 3,
    score: float = 0.85,
    text: str = "Dynamic programming is used for optimal substructure problems.",
) -> list[dict[str, Any]]:
    return [
        {
            "source_id": f"src-{i}",
            "filename": f"notes_{i}.md",
            "file_type": "md",
            "chunk_index": i,
            "text": text,
            "score": score,
        }
        for i in range(count)
    ]


class TestGraphRoutingRelevant:
    def test_relevant_sources_route_to_generate(self, mock_llm: MagicMock):
        sources = _make_sources(count=3, score=0.85)
        retrieve_fn = MagicMock(return_value=sources)
        mock_llm._complete.return_value = "RELEVANT"

        graph = build_rag_graph(retrieve_fn=retrieve_fn, llm=mock_llm, top_k=5)
        initial_state: RAGState = {
            "question": "What is dynamic programming?",
            "sources": [],
            "is_relevant": False,
            "answer": "",
        }
        result = graph.invoke(initial_state)

        retrieve_fn.assert_called_once_with("What is dynamic programming?", top_k=5)
        mock_llm._complete.assert_called_once()
        mock_llm.answer_with_context.assert_called_once_with(
            "What is dynamic programming?", sources
        )
        assert result["is_relevant"] is True
        assert result["answer"] == "Mock RAG answer grounded in context"

    def test_moderate_score_above_005_invokes_grader(self, mock_llm: MagicMock):
        sources = _make_sources(count=2, score=0.12)
        retrieve_fn = MagicMock(return_value=sources)
        mock_llm._complete.return_value = "RELEVANT"

        graph = build_rag_graph(retrieve_fn=retrieve_fn, llm=mock_llm, top_k=3)
        result = graph.invoke({"question": "Explain sliding window", "sources": []})

        mock_llm._complete.assert_called_once()
        mock_llm.answer_with_context.assert_called_once()
        assert result["is_relevant"] is True

    def test_top_k_in_state_overrides_default(self, mock_llm: MagicMock):
        retrieve_fn = MagicMock(return_value=_make_sources(count=2, score=0.8))
        mock_llm._complete.return_value = "RELEVANT"
        graph = build_rag_graph(retrieve_fn=retrieve_fn, llm=mock_llm, top_k=5)
        graph.invoke({"question": "q", "top_k": 2})
        retrieve_fn.assert_called_once_with("q", top_k=2)


class TestGraphRoutingIrrelevant:
    def test_irrelevant_grading_routes_to_fallback(self, mock_llm: MagicMock):
        sources = _make_sources(count=3, score=0.50)
        retrieve_fn = MagicMock(return_value=sources)
        mock_llm._complete.return_value = "IRRELEVANT"

        graph = build_rag_graph(retrieve_fn=retrieve_fn, llm=mock_llm, top_k=5)
        result = graph.invoke({"question": "Quantum computing?", "sources": []})

        mock_llm._complete.assert_called_once()
        mock_llm.answer_with_context.assert_not_called()
        assert result["is_relevant"] is False
        assert "does not appear relevant" in result["answer"]

    def test_score_below_005_skips_llm_grading(self, mock_llm: MagicMock):
        sources = _make_sources(count=3, score=0.04)
        retrieve_fn = MagicMock(return_value=sources)

        graph = build_rag_graph(retrieve_fn=retrieve_fn, llm=mock_llm, top_k=5)
        result = graph.invoke({"question": "unrelated query", "sources": []})

        mock_llm._complete.assert_not_called()
        mock_llm.answer_with_context.assert_not_called()
        assert result["is_relevant"] is False

    def test_empty_sources_routes_to_fallback(self, mock_llm: MagicMock):
        retrieve_fn = MagicMock(return_value=[])
        graph = build_rag_graph(retrieve_fn=retrieve_fn, llm=mock_llm, top_k=5)
        result = graph.invoke({"question": "anything", "sources": []})

        mock_llm._complete.assert_not_called()
        mock_llm.answer_with_context.assert_not_called()
        assert result["is_relevant"] is False

    def test_llm_unavailable_routes_directly_to_end(self, mock_llm: MagicMock):
        sources = _make_sources(count=2, score=0.80)
        retrieve_fn = MagicMock(return_value=sources)
        graph = build_rag_graph(retrieve_fn=retrieve_fn, llm=mock_llm, top_k=5)
        for msg in ("LLM unavailable: set GROQ_API_KEY in .env.", "LLM error: timeout"):
            mock_llm._complete.return_value = msg
            result = graph.invoke({"question": "Explain DP", "sources": []})
            assert result["llm_unavailable"] is True
            assert result["is_relevant"] is False
            assert result["answer"] == msg
            assert "does not appear relevant" not in result["answer"]
            mock_llm.answer_with_context.assert_not_called()


class TestBuildContextSummary:
    def test_formats_sources_correctly(self):
        summary = _build_context_summary(_make_sources(count=2, score=0.75))
        assert "Source 1" in summary
        assert "Source 2" in summary
        assert "score=0.75" in summary

    def test_empty_sources(self):
        assert _build_context_summary([]) == ""

    def test_truncates_long_text_at_450_chars(self):
        summary = _build_context_summary([{"score": 0.5, "text": "x" * 700}])
        assert len(summary.split("): ")[1]) == 450


class TestModeAwareThresholdHelpers:
    def test_defaults_and_mode_resolution(self):
        assert DEFAULT_MIN_SCORE_THRESHOLD == 0.05
        assert DEFAULT_MIN_SCORE_BY_MODE == {
            "hf-minilm": 0.25,
            "local-minilm": 0.25,
            "lexical-hash": 0.05,
        }
        assert resolve_min_score_threshold(None) == 0.05
        assert resolve_min_score_threshold("hf-minilm") == 0.25
        assert resolve_min_score_threshold("local-minilm") == 0.25
        assert resolve_min_score_threshold("lexical-hash") == 0.05
        assert resolve_min_score_threshold("unknown-mode") == 0.05

    def test_validate_threshold_accepts_bounds_and_rejects_invalid(self):
        assert _validate_threshold(0) == 0.0
        assert _validate_threshold(0.25) == 0.25
        assert _validate_threshold(1.0) == 1.0
        for bad in (True, False, -0.01, 1.01, float("nan"), float("inf"), "0.25"):
            with pytest.raises(ValueError, match="min_score_threshold"):
                _validate_threshold(bad)  # type: ignore[arg-type]

    def test_build_rag_graph_validates_threshold_and_supports_callable(self, mock_llm: MagicMock, caplog):
        retrieve_fn = MagicMock(return_value=_make_sources(count=1, score=0.18))
        mock_llm._complete.return_value = "RELEVANT"

        with pytest.raises(ValueError, match="min_score_threshold"):
            build_rag_graph(retrieve_fn=retrieve_fn, llm=mock_llm, min_score_threshold=float("nan"))

        # Backward-compatible 3-arg call defaults to 0.05 (score 0.18 reaches grader).
        legacy_graph = build_rag_graph(retrieve_fn, mock_llm, 3)
        assert legacy_graph.invoke({"question": "legacy?", "sources": []})["is_relevant"] is True
        mock_llm._complete.assert_called_once()
        mock_llm._complete.reset_mock()

        # Callable threshold is re-read on every invocation and logs threshold without query text.
        current = {"t": 0.25}
        dyn_graph = build_rag_graph(
            retrieve_fn=retrieve_fn,
            llm=mock_llm,
            top_k=3,
            min_score_threshold=lambda: current["t"],
        )
        with caplog.at_level("INFO", logger="app.services.graph_workflow"):
            r_blocked = dyn_graph.invoke({"question": "secret-query-text", "sources": []})
        assert r_blocked["is_relevant"] is False
        mock_llm._complete.assert_not_called()
        assert "0.250" in caplog.text
        assert "secret-query-text" not in caplog.text

        current["t"] = 0.05
        r_allowed = dyn_graph.invoke({"question": "q2", "sources": []})
        assert r_allowed["is_relevant"] is True
        mock_llm._complete.assert_called_once()
