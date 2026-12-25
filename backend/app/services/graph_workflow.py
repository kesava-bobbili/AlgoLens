from __future__ import annotations

import logging
import math
from typing import Any, Callable, TypedDict

from langgraph.graph import END, StateGraph

from app.llm import prompts
from app.llm.client import LLMClient

logger = logging.getLogger(__name__)

DEFAULT_MIN_SCORE_THRESHOLD = 0.05
# Selected strictly on dev set (eval/rag/eval_dataset.json) using max_frr=0.00
# conservative rule; evaluated separately on frozen threshold_holdout.json.
DEFAULT_MIN_SCORE_BY_MODE: dict[str, float] = {
    "hf-minilm": 0.25,
    "local-minilm": 0.25,
    "lexical-hash": 0.05,
}


def _validate_threshold(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"min_score_threshold must be a finite number in [0.0, 1.0], got {value!r}")
    val = float(value)
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"min_score_threshold must be in [0.0, 1.0], got {val}")
    return val


def resolve_min_score_threshold(embed_mode: str | None) -> float:
    """Return the cosine short-circuit threshold for an embedding backend mode."""
    if embed_mode is None:
        return DEFAULT_MIN_SCORE_THRESHOLD
    return DEFAULT_MIN_SCORE_BY_MODE.get(embed_mode, DEFAULT_MIN_SCORE_THRESHOLD)


class RAGState(TypedDict, total=False):
    question: str
    top_k: int
    sources: list[dict[str, Any]]
    is_relevant: bool
    llm_unavailable: bool
    answer: str


RELEVANCE_PROMPT = """You are a grading assistant. Decide whether the retrieved context is relevant to the user's question.

User question:
{question}

Retrieved context (summaries):
{context_summary}

Respond with EXACTLY one word: RELEVANT or IRRELEVANT
"""


def _build_context_summary(sources: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for i, s in enumerate(sources, 1):
        score = s.get("score", 0)
        text_preview = s.get("text", "")[:450]
        lines.append(f"Source {i} (score={score:.2f}): {text_preview}")
    return "\n".join(lines)


def build_rag_graph(
    retrieve_fn,
    llm: LLMClient,
    top_k: int = 5,
    min_score_threshold: float | Callable[[], float] = DEFAULT_MIN_SCORE_THRESHOLD,
) -> StateGraph:
    """Build a LangGraph StateGraph for the RAG pipeline.

    Nodes:
        retrieve  -> grade -> generate (if relevant)
                           -> fallback  (if not relevant)
    """
    if callable(min_score_threshold):
        threshold_fn: Callable[[], float] = lambda: _validate_threshold(min_score_threshold())
    else:
        fixed_threshold = _validate_threshold(min_score_threshold)
        threshold_fn = lambda: fixed_threshold

    def retrieve_node(state: RAGState) -> dict:
        k = int(state.get("top_k") or top_k)
        sources = retrieve_fn(state["question"], top_k=k)
        return {"sources": sources}

    def grade_node(state: RAGState) -> dict:
        sources = state.get("sources", [])
        if not sources:
            return {"is_relevant": False}

        active_threshold = threshold_fn()
        max_score = max(s.get("score", 0) for s in sources)
        if max_score < active_threshold:
            logger.info(
                "Best chunk score %.3f below threshold %.3f, marking irrelevant.",
                max_score,
                active_threshold,
            )
            return {"is_relevant": False}

        context_summary = _build_context_summary(sources)
        prompt = RELEVANCE_PROMPT.format(
            question=state["question"],
            context_summary=context_summary[:4000],
        )
        raw_verdict = str(llm._complete(prompt, max_tokens=10) or "").strip()
        verdict = raw_verdict.upper()
        if verdict.startswith("LLM UNAVAILABLE") or verdict.startswith("LLM ERROR"):
            logger.warning("Relevance grading skipped due to LLM unavailability: %s", raw_verdict)
            return {"is_relevant": False, "llm_unavailable": True, "answer": raw_verdict}
        is_relevant = "RELEVANT" in verdict and "IRRELEVANT" not in verdict
        logger.info("Relevance grading verdict: %s -> is_relevant=%s", verdict, is_relevant)
        return {"is_relevant": is_relevant, "llm_unavailable": False}

    def generate_node(state: RAGState) -> dict:
        answer = llm.answer_with_context(state["question"], state["sources"])
        return {"answer": answer}

    def fallback_node(state: RAGState) -> dict:
        return {
            "answer": (
                "The retrieved context does not appear relevant to your question. "
                "Try rephrasing your question, or upload more specific notes and "
                "editorials to your knowledge base for better retrieval."
            )
        }

    def route_after_grade(state: RAGState) -> str:
        if state.get("llm_unavailable", False):
            return END
        return "generate" if state.get("is_relevant", False) else "fallback"

    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade", grade_node)
    graph.add_node("generate", generate_node)
    graph.add_node("fallback", fallback_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade",
        route_after_grade,
        {"generate": "generate", "fallback": "fallback", END: END},
    )
    graph.add_edge("generate", END)
    graph.add_edge("fallback", END)

    return graph.compile()
