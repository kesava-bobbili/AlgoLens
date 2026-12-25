#!/usr/bin/env python3
"""Deterministic offline answer-quality, citation, routing, and safety evaluator.

IMPORTANT:
  - Makes ZERO live Groq or HuggingFace API calls.
  - Tests fixed, human-reviewed fixture cases (`answer_eval_fixtures.json`) plus
    real runtime safety checks against `RAGService` and `build_rag_graph()`.
  - Automated grounding heuristics are NOT human truth, and live Groq generation
    faithfulness/hallucination rate remains UNTESTED offline.

Checks:
  (a) Source citation validity (cited filenames exist in retrieved sources)
  (b) LangGraph `score < 0.05` fallback routing and `IRRELEVANT`/`RELEVANT` edges
  (c) Safe handling of empty KB, missing/errored LLM, retrieval exceptions,
      whitespace-only queries, NaN ChromaDB distances, and unsupported `.png` uploads
  (d) Grounding-check heuristics (content-token overlap + numeric literal support)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.graph_workflow import build_rag_graph  # noqa: E402
from app.services.rag_service import RAGService  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_FIXTURES = EVAL_DIR / "answer_eval_fixtures.json"
DEFAULT_RESULTS_DIR = EVAL_DIR / "results"

_CITATION_RE = re.compile(r"\[([A-Za-z0-9_.\-]+\.(?:md|py|csv|txt|json|pdf|docx|pptx|xlsx))\]")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "can", "will", "into", "when", "then",
        "than", "only", "also", "such", "more", "most", "some", "each", "over",
        "answer", "why", "matches", "next", "step", "review", "explains", "defines",
        "shows", "documented", "specifies", "uses", "use", "using",
    }
)


def extract_citations(answer: str) -> list[str]:
    """Extract bracketed filename citations such as [01_sliding_window.md]."""
    seen: set[str] = set()
    out: list[str] = []
    for match in _CITATION_RE.findall(answer):
        if match not in seen:
            seen.add(match)
            out.append(match)
    return out


def check_citation_validity(answer: str, retrieved_sources: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify every cited filename actually appears in retrieved_sources."""
    retrieved_names = {str(s["filename"]) for s in retrieved_sources}
    cited = extract_citations(answer)
    invalid = [c for c in cited if c not in retrieved_names]
    return {
        "cited_docs": cited,
        "retrieved_docs": sorted(retrieved_names),
        "invalid_citations": invalid,
        "has_citation": len(cited) > 0,
        "all_citations_valid": len(cited) > 0 and len(invalid) == 0,
    }


def _answer_body(answer: str) -> str:
    """Isolate ANSWER: section when structured so heuristic checks substantive claims."""
    m = re.search(r"ANSWER:\s*(.*?)(?:\n\s*WHY_THIS_MATCHES:|\n\s*NEXT_STEP:|\Z)", answer, re.S)
    return m.group(1).strip() if m else answer.strip()


def check_grounding_heuristic(
    answer: str,
    retrieved_sources: list[dict[str, Any]],
    min_token_overlap: float = 0.45,
) -> dict[str, Any]:
    """Lightweight heuristic checking lexical overlap & numeric literal support.

    NOT a substitute for human evaluation or NLI entailment verification.
    """
    body = _CITATION_RE.sub("", _answer_body(answer)).lower()
    ctx = " ".join(str(s.get("text", "")) for s in retrieved_sources).lower()

    ans_tokens = [t for t in re.findall(r"[a-z0-9_]+", body) if len(t) >= 3 and t not in _STOPWORDS]
    ctx_tokens = set(re.findall(r"[a-z0-9_]+", ctx))
    unique_ans = set(ans_tokens)
    overlap = (len(unique_ans & ctx_tokens) / len(unique_ans)) if unique_ans else 0.0

    ans_nums = set(_NUMBER_RE.findall(body))
    ctx_nums = set(_NUMBER_RE.findall(ctx))
    unsupported_nums = sorted(ans_nums - ctx_nums)

    grounded = overlap >= min_token_overlap and len(unsupported_nums) == 0
    return {
        "token_overlap": round(overlap, 4),
        "min_token_overlap": min_token_overlap,
        "answer_numbers": sorted(ans_nums),
        "unsupported_numbers": unsupported_nums,
        "grounded_heuristic": grounded,
    }


def evaluate_fixture(fixture: dict[str, Any]) -> dict[str, Any]:
    ctype = fixture["case_type"]
    sources = fixture.get("retrieved_sources", [])

    if ctype == "citation_and_grounding":
        ans = fixture["candidate_answer"]
        cit = check_citation_validity(ans, sources)
        grd = check_grounding_heuristic(ans, sources)
        passed = (
            cit["all_citations_valid"] == fixture["expected_citations_valid"]
            and grd["grounded_heuristic"] == fixture["expected_grounded_heuristic"]
        )
        return {
            "id": fixture["id"],
            "case_type": ctype,
            "passed": passed,
            "citation": cit,
            "grounding": grd,
            "notes": fixture.get("notes", ""),
        }

    if ctype in ("langgraph_routing", "error_handling"):
        mock_llm = MagicMock()
        mock_llm._complete.return_value = fixture["mock_grader_verdict"]
        mock_llm.answer_with_context.return_value = "Mock grounded answer."
        retrieve_fn = MagicMock(return_value=sources)

        kwargs: dict[str, Any] = {"retrieve_fn": retrieve_fn, "llm": mock_llm, "top_k": 5}
        if "min_score_threshold" in fixture:
            kwargs["min_score_threshold"] = fixture["min_score_threshold"]
        graph = build_rag_graph(**kwargs)
        result = graph.invoke(
            {
                "question": fixture["question"],
                "top_k": 5,
                "sources": [],
                "is_relevant": False,
                "answer": "",
            }
        )
        answer = result.get("answer", "")
        if result.get("llm_unavailable"):
            actual_route = "llm_unavailable"
        elif result.get("is_relevant"):
            actual_route = "generate"
        else:
            actual_route = "fallback"

        grader_called = mock_llm._complete.called
        gen_called = mock_llm.answer_with_context.called
        passed = (
            actual_route == fixture["expected_route"]
            and grader_called == fixture["expected_llm_grader_called"]
            and gen_called == fixture["expected_generate_called"]
        )
        if actual_route == "llm_unavailable":
            passed = passed and ("does not appear relevant" not in answer.lower())
        return {
            "id": fixture["id"],
            "case_type": ctype,
            "passed": passed,
            "actual_route": actual_route,
            "expected_route": fixture["expected_route"],
            "grader_called": grader_called,
            "generate_called": gen_called,
            "answer_preview": answer[:120],
            "notes": fixture.get("notes", ""),
        }

    raise ValueError(f"Unsupported fixture case_type: {ctype!r}")


def run_runtime_safety_checks() -> list[dict[str, Any]]:
    """Run real offline safety checks against RAGService (no live APIs)."""
    import chromadb

    checks: list[dict[str, Any]] = []

    def _fresh_service() -> RAGService:
        mock_llm = MagicMock()
        mock_llm._complete.return_value = "RELEVANT"
        mock_llm.answer_with_context.return_value = "Mock answer."
        with patch("app.services.rag_service.LLMClient", return_value=mock_llm):
            svc = RAGService()
        svc._hf_token = ""
        client = chromadb.Client()
        svc._collection = client.create_collection(
            name=f"safety_{uuid4().hex}",
            metadata={"hnsw:space": "cosine"},
        )
        return svc

    # 1. Empty KB safe handling
    svc = _fresh_service()
    empty_res = svc.answer_question("What is dynamic programming?")
    checks.append(
        {
            "id": "s01_empty_kb_safe_message",
            "passed": (
                empty_res["retrieval_count"] == 0
                and empty_res["sources"] == []
                and "no documents are indexed" in empty_res["answer"].lower()
                and not svc._llm.answer_with_context.called
            ),
            "detail": f"retrieval_count={empty_res['retrieval_count']}, answer_prefix={empty_res['answer'][:60]!r}",
        }
    )

    # 2. Whitespace-only query returns [] cleanly (even with non-empty KB)
    svc = _fresh_service()
    svc._embed_mode = "lexical-hash"
    svc._collection.add(
        ids=["c1"],
        documents=["Binary search halves a sorted search space."],
        metadatas=[{"source_id": "s1", "filename": "bs.md", "file_type": "md", "chunk_index": 0}],
        embeddings=svc._embed_lexical(["Binary search halves a sorted search space."]),
    )
    ws_hits = svc.retrieve("   \t\n  ", top_k=5)
    checks.append(
        {
            "id": "s02_whitespace_query_returns_empty",
            "passed": ws_hits == [],
            "detail": f"returned {len(ws_hits)} hits for whitespace query",
        }
    )

    # 3. NaN ChromaDB cosine distance is skipped (never clamped to score=1.0)
    svc = _fresh_service()
    fake_col = MagicMock()
    fake_col.count.return_value = 2
    fake_col.query.return_value = {
        "documents": [["bad doc", "good doc"]],
        "metadatas": [[
            {"source_id": "b", "filename": "bad.md", "file_type": "md", "chunk_index": 0},
            {"source_id": "g", "filename": "good.md", "file_type": "md", "chunk_index": 0},
        ]],
        "distances": [[float("nan"), 0.25]],
    }
    svc._collection = fake_col
    svc._embed_mode = "lexical-hash"
    nan_hits = svc.retrieve("binary search", top_k=2)
    checks.append(
        {
            "id": "s03_nan_distance_rejected",
            "passed": len(nan_hits) == 1 and nan_hits[0]["filename"] == "good.md" and nan_hits[0]["score"] == 0.75,
            "detail": f"hits={[(h['filename'], h['score']) for h in nan_hits]}",
        }
    )

    # 4. Unsupported binary PNG rejected without mocking _decode_text
    svc = _fresh_service()
    png_rejected = False
    png_msg = ""
    try:
        svc._extract_text("scan.png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
    except ValueError as exc:
        png_rejected = "unsupported binary" in str(exc).lower()
        png_msg = str(exc)
    checks.append(
        {
            "id": "s04_binary_png_rejected",
            "passed": png_rejected,
            "detail": png_msg or "ERROR: PNG bytes were silently decoded",
        }
    )

    # 5. Retrieval error inside LangGraph falls back cleanly without swallowing silently if unrecoverable
    svc = _fresh_service()
    svc._collection.add(
        ids=["c1"],
        documents=["BFS uses a FIFO deque."],
        metadatas=[{"source_id": "s1", "filename": "bfs.md", "file_type": "md", "chunk_index": 0}],
        embeddings=svc._embed_lexical(["BFS uses a FIFO deque."]),
    )
    svc._embed_mode = "lexical-hash"
    boom_graph = MagicMock()
    boom_graph.invoke.side_effect = RuntimeError("transient graph error")
    with patch.object(svc, "_get_graph", return_value=boom_graph):
        fb_res = svc.answer_question("What data structure does BFS use?")
    checks.append(
        {
            "id": "s05_graph_exception_falls_back_to_direct_rag",
            "passed": fb_res["retrieval_count"] == 1 and fb_res["answer"] == "Mock answer.",
            "detail": f"retrieval_count={fb_res['retrieval_count']}, answer={fb_res['answer']!r}",
        }
    )

    # 6. Direct retrieval returning empty list inside answer_question handles safely
    svc = _fresh_service()
    svc._collection.add(
        ids=["c1"],
        documents=["DFS uses recursion or an explicit stack."],
        metadatas=[{"source_id": "s1", "filename": "dfs.md", "file_type": "md", "chunk_index": 0}],
        embeddings=svc._embed_lexical(["DFS uses recursion or an explicit stack."]),
    )
    with patch.object(svc, "_get_graph", return_value=None), patch.object(svc, "retrieve", return_value=[]):
        no_hit_res = svc.answer_question("unrelated")
    checks.append(
        {
            "id": "s06_no_matching_chunks_safe_message",
            "passed": no_hit_res["retrieval_count"] == 0 and "no matching knowledge chunks" in no_hit_res["answer"].lower(),
            "detail": no_hit_res["answer"],
        }
    )

    # 7. Mode-aware dynamic threshold switches cleanly on embedding fallback
    svc = _fresh_service()
    t_none = svc.min_score_threshold
    svc._embed_mode = "local-minilm"
    t_minilm = svc.min_score_threshold
    svc._embed_mode = "lexical-hash"
    t_lex = svc.min_score_threshold
    svc_override = RAGService(min_score_threshold=0.33)
    checks.append(
        {
            "id": "s07_mode_aware_dynamic_threshold",
            "passed": (t_none == 0.05 and t_minilm == 0.25 and t_lex == 0.05 and svc_override.min_score_threshold == 0.33),
            "detail": f"none={t_none}, local-minilm={t_minilm}, lexical-hash={t_lex}, override={svc_override.min_score_threshold}",
        }
    )

    return checks


def render_answer_summary(payload: dict[str, Any]) -> str:
    lines = [
        "# AlgoLens Offline Answer-Quality, Citation & Safety Evaluation",
        "",
        "> **Caveat:** Live Groq generation quality and human-judged faithfulness are **UNTESTED offline**.",
        "> These checks validate deterministic citation parsing, grounding heuristics, LangGraph routing,",
        "> and runtime safety guards with zero paid API calls. Automated heuristics are NOT human truth.",
        "",
        f"- **Fixture cases passed:** `{payload['fixture_passed']} / {payload['fixture_total']}`",
        f"- **Runtime safety checks passed:** `{payload['safety_passed']} / {payload['safety_total']}`",
        "",
        "## Fixture Results (`answer_eval_fixtures.json`)",
        "",
        "| ID | Category | Passed | Key Signal |",
        "| --- | --- | :---: | --- |",
    ]
    for r in payload["fixture_results"]:
        if r["case_type"] == "citation_and_grounding":
            sig = f"cit_valid={r['citation']['all_citations_valid']}, overlap={r['grounding']['token_overlap']:.2f}, bad_nums={r['grounding']['unsupported_numbers']}"
        else:
            sig = f"route={r['actual_route']} (exp {r['expected_route']}), grader={r['grader_called']}, gen={r['generate_called']}"
        lines.append(f"| `{r['id']}` | `{r['case_type']}` | {'PASS' if r['passed'] else 'FAIL'} | {sig} |")

    lines.extend(
        [
            "",
            "## Runtime Safety Checks (`RAGService`)",
            "",
            "| ID | Passed | Detail |",
            "| --- | :---: | --- |",
        ]
    )
    for c in payload["safety_results"]:
        lines.append(f"| `{c['id']}` | {'PASS' if c['passed'] else 'FAIL'} | {c['detail']} |")

    return "\n".join(lines) + "\n"


def run_answer_evaluation(
    fixtures_path: Path = DEFAULT_FIXTURES,
    out_dir: Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    fixtures = json.loads(fixtures_path.read_text(encoding="utf-8"))
    if not isinstance(fixtures, list) or not fixtures:
        raise ValueError("Answer eval fixtures must be a non-empty list.")

    fixture_results = [evaluate_fixture(f) for f in fixtures]
    safety_results = run_runtime_safety_checks()

    payload = {
        "live_groq_tested": False,
        "fixtures_path": str(fixtures_path.relative_to(REPO_ROOT)) if fixtures_path.is_relative_to(REPO_ROOT) else str(fixtures_path),
        "fixture_total": len(fixture_results),
        "fixture_passed": sum(1 for r in fixture_results if r["passed"]),
        "safety_total": len(safety_results),
        "safety_passed": sum(1 for c in safety_results if c["passed"]),
        "fixture_results": fixture_results,
        "safety_results": safety_results,
        "caveat": (
            "Live Groq API generation quality is UNTESTED offline. "
            "Token-overlap and numeric grounding heuristics are deterministic smoke checks, not human truth."
        ),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "answer_eval_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    (out_dir / "answer_eval_summary.md").write_text(
        render_answer_summary(payload), encoding="utf-8"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline answer/citation/fallback evaluation for AlgoLens RAG.")
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()

    payload = run_answer_evaluation(
        fixtures_path=args.fixtures.resolve(),
        out_dir=args.out_dir.resolve(),
    )
    print(render_answer_summary(payload))
    if payload["fixture_passed"] != payload["fixture_total"] or payload["safety_passed"] != payload["safety_total"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
