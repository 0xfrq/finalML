from collections.abc import Callable
from typing import Literal, TypedDict

QuestionType = Literal["bridge", "comparison"]
Mode = Literal["baseline", "recreate", "hybrid"]
Status = Literal["ok", "fallback", "error"]
DecompositionStatus = Literal["ok", "fallback"]

class Passage(TypedDict):
    title: str
    text: str
    score: float | None

class QuestionInput(TypedDict):
    id: str
    question: str
    candidates: list[Passage]

class GoldRecord(TypedDict):
    id: str
    type: QuestionType
    answer: str

class Hint(TypedDict):
    question: str
    answer: str

class RetrievalStep(TypedDict):
    stage: Literal["original", "hop1", "hop2"]
    query: str
    titles: list[str]

class TraceRecord(TypedDict):
    id: str
    mode: Mode
    predicted_type: QuestionType | None
    subquestions: list[str]
    subanswers: list[str | None]
    retrievals: list[RetrievalStep]
    answer: str | None
    latency_ms: float
    status: Status
    reason: str | None

class DecompositionError(ValueError):
    """The decomposer could not produce a valid pair of subquestions."""

Classify = Callable[[str], QuestionType]
Decompose = Callable[[str, QuestionType], tuple[str, str]]
Retrieve = Callable[[str, list[Passage], int], list[Passage]]
Read = Callable[[str, list[Passage], list[Hint]], str | None]
ReadWithOriginal = Callable[[str, list[Passage], list[Hint], list[Passage]], str | None]

