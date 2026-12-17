"""Offline checks for model availability and document embeddings."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import requests
from groq import APIStatusError

from app.config import DEFAULT_LLM_MODEL
from app.llm.client import LLMClient
from app.services.rag_service import RAGService


def provider_error(code):
    response = httpx.Response(code, request=httpx.Request("POST", "https://example.org"))
    return APIStatusError("private provider detail", response=response, body=None)


class InferenceTests(unittest.TestCase):
    def test_retired_model_falls_back_once_and_grading_gets_a_reasoning_budget(self):
        client = LLMClient()
        client._model = "retired"
        client._client = Mock()
        create = client._client.chat.completions.create
        completion = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="RELEVANT"))])
        create.side_effect = [provider_error(404), completion, completion]
        self.assertEqual(client._complete("grade", max_tokens=10), "RELEVANT")
        self.assertEqual(client._complete("grade", max_tokens=10), "RELEVANT")
        self.assertEqual([c.kwargs["model"] for c in create.call_args_list],
                         ["retired", DEFAULT_LLM_MODEL, DEFAULT_LLM_MODEL])
        self.assertGreater(create.call_args.kwargs["max_completion_tokens"], 10)
        self.assertNotIn("reasoning_effort", create.call_args_list[0].kwargs)

    def test_quota_errors_do_not_trigger_second_model_or_expose_details(self):
        client = LLMClient()
        client._client = Mock()
        create = client._client.chat.completions.create
        create.side_effect = provider_error(429)
        text = client._complete("test")
        self.assertIn("unavailable", text)
        self.assertNotIn("private provider detail", text)
        create.assert_called_once()

    @patch("app.services.rag_service.requests.post")
    def test_router_and_vector_shapes(self, post):
        service = RAGService()
        service._hf_token = "test"
        post.return_value.status_code = 200
        vec = [0.25] * 384
        post.return_value.json.return_value = vec
        self.assertEqual(service._embed(["one"]), [vec])
        self.assertEqual(post.call_args.args[0], "https://router.huggingface.co/hf-inference/"
                         "models/sentence-transformers/all-MiniLM-L6-v2/pipeline/feature-extraction")
        self.assertEqual(post.call_args.kwargs["json"], {"inputs": ["one"]})
        post.return_value.json.return_value = [[vec, vec], [vec, vec]]
        self.assertEqual(service._embed(["one", "two"]), [vec, vec])
        post.return_value.json.return_value = [[]]
        with self.assertRaises(RuntimeError):
            service._embed(["one"])
        post.side_effect = requests.ConnectionError("private provider detail")
        with self.assertRaisesRegex(RuntimeError, "Could not reach"):
            service._embed(["one"])

    @patch("app.services.rag_service.requests.post")
    def test_403_and_missing_token_fall_back_to_local_embedder(self, post):
        service = RAGService()
        vec = [0.5] * 384
        service._local_embedder = Mock(return_value=[vec])

        service._hf_token = ""
        self.assertEqual(service._embed(["alpha"]), [vec])
        post.assert_not_called()

        service._hf_token = "scoped-token"
        post.return_value.status_code = 403
        self.assertEqual(service._embed(["beta"]), [vec])
        post.assert_called_once()
