"""Unit tests for LLMClient prompt formatting, fallback, and safety (llm/client.py)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
from groq import APIStatusError

from app.config import DEFAULT_LLM_MODEL
from app.llm import prompts
from app.llm.client import LLMClient


def _make_client(api_key: str = "test-key", model: str = DEFAULT_LLM_MODEL) -> tuple[LLMClient, MagicMock]:
    mock_groq = MagicMock()
    settings = SimpleNamespace(groq_api_key=api_key, llm_model=model)
    with (
        patch("app.llm.client.get_settings", return_value=settings),
        patch("app.llm.client.Groq", return_value=mock_groq),
    ):
        client = LLMClient()
    return client, mock_groq


def _completion_with_text(text: str | None):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


class TestLLMClientCompletion:
    def test_missing_api_key_returns_unavailable_message(self):
        client, mock_groq = _make_client(api_key="")
        assert client._client is None
        msg = client.complete("hello")
        assert "GROQ_API_KEY" in msg
        mock_groq.chat.completions.create.assert_not_called()

    def test_complete_delegates_to_internal_complete(self):
        client, mock_groq = _make_client()
        mock_groq.chat.completions.create.return_value = _completion_with_text("  ok  ")
        assert client.complete("ping", max_tokens=50) == "ok"
        assert mock_groq.chat.completions.create.call_args.kwargs["messages"] == [
            {"role": "user", "content": "ping"}
        ]

    def test_empty_completion_returns_unavailable_without_retry(self):
        client, mock_groq = _make_client()
        mock_groq.chat.completions.create.return_value = _completion_with_text("   ")
        msg = client.complete("ping")
        assert "unavailable" in msg.lower()
        assert mock_groq.chat.completions.create.call_count == 1

    def test_decommissioned_model_code_falls_back_to_backup_model(self):
        client, mock_groq = _make_client(model=DEFAULT_LLM_MODEL)
        req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        err = APIStatusError(
            "retired",
            response=httpx.Response(400, request=req),
            body={"error": {"code": "model_decommissioned"}},
        )
        mock_groq.chat.completions.create.side_effect = [err, _completion_with_text("fallback ok")]
        assert client.complete("hello", max_tokens=20) == "fallback ok"
        models = [c.kwargs["model"] for c in mock_groq.chat.completions.create.call_args_list]
        assert models == [DEFAULT_LLM_MODEL, "llama-3.1-8b-instant"]
        assert client._model == "llama-3.1-8b-instant"

    def test_unexpected_exception_does_not_leak_details_or_retry(self):
        client, mock_groq = _make_client()
        mock_groq.chat.completions.create.side_effect = RuntimeError("secret-provider-trace")
        msg = client.complete("hello")
        assert "unavailable" in msg.lower()
        assert "secret-provider-trace" not in msg
        assert mock_groq.chat.completions.create.call_count == 1


class TestLLMClientPrompts:
    def test_explain_problem_formats_prompt(self):
        client, _ = _make_client()
        with patch.object(client, "_complete", return_value="exp") as comp:
            res = client.explain_problem("Two Sum", "Hashing", "O(n)", "O(n)")
        assert res == "exp"
        prompt = comp.call_args.args[0]
        assert "Two Sum" in prompt and "Hashing" in prompt and "O(n)" in prompt
        assert comp.call_args.kwargs["max_tokens"] == 1000

    def test_interview_question_and_evaluate_format_prompts(self):
        client, _ = _make_client()
        with patch.object(client, "_complete", return_value="q") as comp:
            assert client.interview_question("Reverse Linked List", "Linked List") == "q"
            p1 = comp.call_args.args[0]
            assert "Reverse Linked List" in p1 and "Linked List" in p1
            assert "do not reveal the solution" in p1.lower()
            assert comp.call_args.kwargs["max_tokens"] == 300

            assert client.interview_evaluate("Reverse Linked List", "How?", "3 pointers") == "q"
            p2 = comp.call_args.args[0]
            assert "How?" in p2 and "3 pointers" in p2
            assert comp.call_args.kwargs["max_tokens"] == 600

    def test_answer_with_context_formats_sources_and_caps_at_12000_chars(self):
        client, _ = _make_client()
        sources = [
            {"filename": "dp.md", "chunk_index": 0, "score": 0.91, "text": "A" * 7000},
            {"filename": "bfs.md", "chunk_index": 2, "score": 0.80, "text": "B" * 7000},
        ]
        with patch.object(client, "_complete", return_value="ans") as comp:
            assert client.answer_with_context("Explain DP vs BFS", sources) == "ans"
        prompt = comp.call_args.args[0]
        assert "SOURCE 1: dp.md chunk 0 (score 0.91)" in prompt
        assert "Explain DP vs BFS" in prompt
        # Second chunk should be truncated because context is capped at 12,000 chars.
        assert prompt.count("B") < 7000
        assert comp.call_args.kwargs["max_tokens"] == 1000

    def test_analyze_github_repo_concatenates_untrusted_readme_safely_and_truncates(self):
        client, _ = _make_client()
        evil_tree = "src/{repo_full_name}/{{weird}}.py\n"
        evil_readme = "Hello {missing_key} {{double}} " + ("R" * 10000)
        with patch.object(client, "_complete", return_value="review") as comp:
            res = client.analyze_github_repo(
                repo_full_name="acme/demo",
                description="",
                language="",
                topics=[],
                languages_block="",
                tree=evil_tree,
                readme_excerpt=evil_readme,
            )
        assert res == "review"
        prompt = comp.call_args.args[0]
        assert comp.call_args.kwargs["max_tokens"] == 2500
        assert "No description" in prompt
        assert "Unknown" in prompt
        assert "None" in prompt
        assert "Unavailable" in prompt
        assert evil_tree in prompt
        assert "{missing_key}" in prompt
        assert "{{double}}" in prompt
        after_marker = prompt.split(prompts.GITHUB_ANALYSIS_README_MARKER, 1)[1]
        assert len(after_marker) == 8000
