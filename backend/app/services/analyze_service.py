import re

from app.core.classifier import classify_problem, get_complexity_hint
from app.llm.client import LLMClient
from app.schemas.analyze import AnalysisResponse, ProblemRequest

_NON_PROBLEM_PHRASES = frozenset({
    "hi", "hii", "hiii", "hello", "hey", "yo", "sup",
    "good morning", "good afternoon", "good evening",
    "how are you", "who are you", "what are you",
    "test", "testing", "ok", "okay", "thanks", "thank you", "bye",
})


def _is_non_problem(text: str) -> bool:
    cleaned = re.sub(r"[^a-z0-9\s]", "", text.lower()).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return not cleaned or cleaned in _NON_PROBLEM_PHRASES


class AnalyzeService:
    def __init__(self) -> None:
        self._llm = LLMClient()

    def analyze(self, request: ProblemRequest) -> AnalysisResponse:
        if _is_non_problem(request.problem_text):
            return AnalysisResponse(
                pattern="Not a Coding Problem",
                confidence="Low",
                time_complexity="N/A",
                space_complexity="N/A",
                ai_explanation=(
                    "APPROACH:\n"
                    "Please enter a coding or DSA problem statement (or pick one of the example chips above).\n\n"
                    "KEY INSIGHT:\n"
                    "AlgoLens needs a problem description with an input, goal, or algorithm name such as 'two pointers' or 'binary search'."
                ),
                all_matches={},
            )

        classification = classify_problem(request.problem_text)
        pattern = classification["pattern"]
        complexity = get_complexity_hint(pattern)

        explanation = self._llm.explain_problem(
            request.problem_text,
            pattern,
            complexity["time"],
            complexity["space"],
        )

        return AnalysisResponse(
            pattern=pattern,
            confidence=classification["confidence"],
            time_complexity=complexity["time"],
            space_complexity=complexity["space"],
            ai_explanation=explanation,
            all_matches=classification["all_matches"],
        )
