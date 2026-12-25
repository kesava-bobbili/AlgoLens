"""Tests for multi-turn mock interviews (interview_service.py) and spoiler guard."""

from __future__ import annotations

from unittest.mock import patch

from app.llm import prompts
from app.schemas.interview import InterviewRespondRequest, InterviewStartRequest
from app.services.interview_service import InterviewService


def test_interview_start_prompt_forbids_spoilers():
    lower = prompts.INTERVIEW_START_PROMPT.lower()
    assert "do not reveal the solution" in lower


def test_interview_multi_turn_flow_and_completion(mock_llm):
    mock_llm.interview_question.return_value = "What data structure would you choose?"
    mock_llm.interview_evaluate.side_effect = [
        "SCORE: 7\nFEEDBACK: Solid start.\nFOLLOW_UP: What is the space complexity?",
        "SCORE: 15\nFEEDBACK: Correct O(n).\nFOLLOW_UP: DONE",
    ]
    with patch("app.services.interview_service.LLMClient", return_value=mock_llm):
        svc = InterviewService()

    started = svc.start(InterviewStartRequest(problem_text="Two sum unsorted array"))
    assert started.session_id
    assert started.question == "What data structure would you choose?"

    turn1 = svc.respond(InterviewRespondRequest(session_id=started.session_id, answer="A hash map"))
    assert turn1.score == 7
    assert turn1.done is False
    assert turn1.follow_up == "What is the space complexity?"

    turn2 = svc.respond(InterviewRespondRequest(session_id=started.session_id, answer="O(n)"))
    assert turn2.score == 10  # clamped to [1, 10]
    assert turn2.done is True
    assert turn2.follow_up is None

    # Session removed after completion
    expired = svc.respond(InterviewRespondRequest(session_id=started.session_id, answer="extra"))
    assert expired.done is True
    assert "expired" in expired.feedback.lower()


def test_interview_max_turns_terminates(mock_llm):
    mock_llm.interview_question.return_value = "Opening?"
    mock_llm.interview_evaluate.return_value = "SCORE: 6\nFEEDBACK: Okay.\nFOLLOW_UP: Next?"
    with patch("app.services.interview_service.LLMClient", return_value=mock_llm):
        svc = InterviewService()
    started = svc.start(InterviewStartRequest(problem_text="Binary search sorted array"))
    last = None
    for _ in range(InterviewService.MAX_TURNS):
        last = svc.respond(InterviewRespondRequest(session_id=started.session_id, answer="ans"))
    assert last is not None and last.done is True


def test_interview_score_and_section_parsing():
    assert InterviewService._parse_score("SCORE: 0") == 1
    assert InterviewService._parse_score("SCORE: 9") == 9
    assert InterviewService._parse_score("no score") is None
    assert InterviewService._parse_section("FEEDBACK:\nGreat.\nFOLLOW_UP: Why?", "FEEDBACK") == "Great."


def test_interview_http_endpoints(client, mock_llm):
    mock_llm.interview_question.return_value = "What approach fits?"
    mock_llm.interview_evaluate.return_value = "SCORE: 8\nFEEDBACK: Clear.\nFOLLOW_UP: DONE"
    with patch("app.api.v1.interview._service._llm", mock_llm):
        start_resp = client.post(
            "/api/v1/interview/start",
            json={"problem_text": "Find two numbers that sum to target in sorted array"},
        )
        assert start_resp.status_code == 200
        sid = start_resp.json()["session_id"]
        assert start_resp.json()["question"] == "What approach fits?"

        eval_resp = client.post(
            "/api/v1/interview/respond",
            json={"session_id": sid, "answer": "Use two pointers in O(n)."},
        )
        assert eval_resp.status_code == 200
        assert eval_resp.json()["score"] == 8
        assert eval_resp.json()["done"] is True
