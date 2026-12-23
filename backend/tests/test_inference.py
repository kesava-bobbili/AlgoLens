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

    def test_local_embedder_failure_falls_back_to_lexical_hash_and_retrieves_match(self):
        import math
        from app.core.classifier import classify_problem
        from app.services.analyze_service import AnalyzeService
        from app.schemas.analyze import ProblemRequest

        service = RAGService()
        service._hf_token = ""
        service._local_embedder = Mock(side_effect=RuntimeError("onnxruntime missing"))
        vecs = service._embed([
            "Train Number: 12622 Tamil Nadu Express. Departure Time: 21:05. Journey Date: 28 December 2026.",
            "Binary search runs in O(log n) time on sorted arrays.",
            "when is the train",
        ])
        self.assertEqual(len(vecs), 3)
        self.assertTrue(all(len(v) == 384 for v in vecs))
        self.assertIn("lexical-hash-384", service.embedding_model_name)

        def cosine(a, b):
            na = math.sqrt(sum(x * x for x in a))
            nb = math.sqrt(sum(x * x for x in b))
            return sum(x * y for x, y in zip(a, b)) / (na * nb)

        ticket_sim = cosine(vecs[0], vecs[2])
        bs_sim = cosine(vecs[1], vecs[2])
        self.assertGreater(ticket_sim, bs_sim)
        self.assertGreater(ticket_sim, 0.10)

        service._collection = Mock()
        service._collection.count.return_value = 0
        empty_query = service.answer_question("when is the train")
        self.assertEqual(empty_query["retrieval_count"], 0)
        self.assertIn("No documents are indexed yet", empty_query["answer"])

        self.assertEqual(classify_problem("two pointer")["pattern"], "Two Pointers")
        self.assertEqual(classify_problem("binary search")["pattern"], "Binary Search")
        self.assertEqual(classify_problem("use dp here")["pattern"], "Dynamic Programming")
        self.assertNotIn("Hashing", classify_problem("assume nothing")["all_matches"])

        greeting = AnalyzeService().analyze(ProblemRequest(problem_text="hi"))
        self.assertEqual(greeting.pattern, "Not a Coding Problem")
        self.assertEqual(greeting.time_complexity, "N/A")
        self.assertEqual(greeting.space_complexity, "N/A")
