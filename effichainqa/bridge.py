"""Bridge-hop execution: q1 -> a1 -> filled q2 -> final reader.

The module keeps the hop logic independent from the decomposer so it can be
unit-tested with fake retrievers and readers, and then wrapped as a runner
processor with :func:`make_bridge_processor`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Sequence

from .contracts import Hint, Passage, QuestionInput, ReadWithOriginal, TraceRecord
from .retriever import DEFAULT_TOP_K, retrieve

BRIDGE_PLACEHOLDER = "{bridge}"
Retrieve = Callable[[str, list[Passage], int], list[Passage]]
Read = Callable[[str, list[Passage], list[Hint] | None], str | None]
BridgeStatus = Literal["ok", "fallback", "error"]


def _clean_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = " ".join(str(value).split()).strip()
    return cleaned or None


def normalize_bridge_answer(value: str | None) -> str | None:
    """Return a usable bridge answer, or ``None`` when the value cannot be used."""
    cleaned = _clean_text(value)
    if cleaned is None:
        return None
    if BRIDGE_PLACEHOLDER in cleaned:
        return None
    return cleaned


def merge_passages(*groups: Sequence[Passage]) -> list[Passage]:
    """Concatenate passage groups, dropping duplicate ``(title, text)`` pairs.

    The first occurrence wins, so callers control evidence priority by the
    order of ``groups``.
    """
    merged: list[Passage] = []
    seen: set[tuple[str, str]] = set()
    for group in groups:
        for passage in group:
            title = str(passage.get("title", "")).strip()
            text = str(passage.get("text", "")).strip()
            if not text:
                continue
            key = (title, text)
            if key in seen:
                continue
            seen.add(key)
            merged.append(
                {"title": title, "text": text, "score": passage.get("score")}
            )
    return merged


def _titles(passages: Sequence[Passage]) -> list[str]:
    return list(dict.fromkeys(str(p.get("title", "")) for p in passages))


@dataclass(frozen=True)
class BridgeOutcome:
    question: str
    q1: str
    q2_template: str
    q2_filled: str | None
    a1: str | None
    answer: str | None
    status: BridgeStatus
    reason: str | None
    hop1_passages: tuple[Passage, ...] = ()
    hop2_passages: tuple[Passage, ...] = ()
    original_passages: tuple[Passage, ...] = ()
    merged_passages: tuple[Passage, ...] = ()

    @property
    def hop2_query(self) -> str | None:
        return self.q2_filled

    def to_dict(self) -> dict[str, object]:
        return {
            "question": self.question,
            "q1": self.q1,
            "q2_template": self.q2_template,
            "q2_filled": self.q2_filled,
            "a1": self.a1,
            "answer": self.answer,
            "status": self.status,
            "reason": self.reason,
            "evidence_titles": {
                "hop1": _titles(self.hop1_passages),
                "hop2": _titles(self.hop2_passages),
                "original": _titles(self.original_passages),
                "merged": _titles(self.merged_passages),
            },
        }


def _fallback(
    question: str,
    q1: str,
    q2_template: str,
    candidates: list[Passage],
    hop1: Sequence[Passage],
    reason: str,
    retrieve_fn: Retrieve,
    read_fn: Read,
    k: int,
) -> BridgeOutcome:
    """Answer the original question when hop1 cannot drive hop2."""
    original = retrieve_fn(question, candidates, k)
    answer = _clean_text(read_fn(question, original, []))
    if answer is None:
        status: BridgeStatus = "error"
        full_reason = f"{reason}; fallback reader also returned no answer"
    else:
        status = "fallback"
        full_reason = reason
    return BridgeOutcome(
        question=question,
        q1=q1,
        q2_template=q2_template,
        q2_filled=None,
        a1=None,
        answer=answer,
        status=status,
        reason=full_reason,
        hop1_passages=tuple(hop1),
        original_passages=tuple(original),
    )


def run_bridge(
    question: str,
    q1: str,
    q2_template: str,
    candidates: list[Passage],
    *,
    retrieve_fn: Retrieve = retrieve,
    read_fn: Read | None = None,
    read_final_fn: ReadWithOriginal | None = None,
    k: int = DEFAULT_TOP_K,
) -> BridgeOutcome:
    """Execute one bridge chain and return a traceable outcome."""
    if read_fn is None:
        # Imported lazily so unit tests do not need torch/transformers.
        from .reader import read as read_fn

    question = _clean_text(question) or ""
    q1 = _clean_text(q1) or ""
    q2_template = _clean_text(q2_template) or ""
    if not question:
        raise ValueError("question must be a non-empty string")
    if not q1:
        raise ValueError("q1 must be a non-empty string")
    if not q2_template:
        raise ValueError("q2 template must be a non-empty string")

    hop1 = retrieve_fn(q1, candidates, k)
    a1 = normalize_bridge_answer(read_fn(q1, hop1, []))

    if a1 is None:
        return _fallback(
            question,
            q1,
            q2_template,
            candidates,
            hop1,
            "hop1 reader returned no usable answer",
            retrieve_fn,
            read_fn,
            k,
        )

    if q2_template.count(BRIDGE_PLACEHOLDER) != 1:
        return _fallback(
            question,
            q1,
            q2_template,
            candidates,
            hop1,
            "q2 template must contain exactly one {bridge} placeholder",
            retrieve_fn,
            read_fn,
            k,
        )

    q2_filled = q2_template.replace(BRIDGE_PLACEHOLDER, a1)
    hop2 = retrieve_fn(q2_filled, candidates, k)
    original = retrieve_fn(question, candidates, k)
    merged = merge_passages(hop2, hop1, original)

    hints = [{"question": q1, "answer": a1}]
    if read_final_fn is None:
        answer = _clean_text(read_fn(question, merged, hints))
    else:
        answer = _clean_text(read_final_fn(question, merged, hints, original))
    if answer is None:
        status: BridgeStatus = "error"
        reason: str | None = "final reader returned no answer"
    else:
        status = "ok"
        reason = None

    return BridgeOutcome(
        question=question,
        q1=q1,
        q2_template=q2_template,
        q2_filled=q2_filled,
        a1=a1,
        answer=answer,
        status=status,
        reason=reason,
        hop1_passages=tuple(hop1),
        hop2_passages=tuple(hop2),
        original_passages=tuple(original),
        merged_passages=tuple(merged),
    )


def apply_bridge_outcome(trace: TraceRecord, outcome: BridgeOutcome) -> None:
    """Write a bridge outcome to a runner trace without changing the schema."""
    trace["predicted_type"] = "bridge"
    trace["subquestions"] = [
        outcome.q1,
        outcome.q2_filled or outcome.q2_template,
    ]
    trace["subanswers"] = [outcome.a1]

    retrievals = [
        {
            "stage": "hop1",
            "query": outcome.q1,
            "titles": _titles(outcome.hop1_passages),
        }
    ]
    if outcome.q2_filled is not None:
        retrievals.append(
            {
                "stage": "hop2",
                "query": outcome.q2_filled,
                "titles": _titles(outcome.hop2_passages),
            }
        )
    retrievals.append(
        {
            "stage": "original",
            "query": outcome.question,
            "titles": _titles(outcome.original_passages),
        }
    )
    trace["retrievals"] = retrievals
    trace["answer"] = outcome.answer
    trace["status"] = outcome.status
    trace["reason"] = outcome.reason


def make_bridge_processor(
    q1: str,
    q2_template: str,
    *,
    retrieve_fn: Retrieve = retrieve,
    read_fn: Read | None = None,
    k: int = DEFAULT_TOP_K,
):
    """Build a runner-compatible processor for a known bridge decomposition."""

    def process(item: QuestionInput, trace: TraceRecord) -> None:
        outcome = run_bridge(
            item["question"],
            q1,
            q2_template,
            item["candidates"],
            retrieve_fn=retrieve_fn,
            read_fn=read_fn,
            k=k,
        )
        apply_bridge_outcome(trace, outcome)
        if outcome.answer is None:
            raise ValueError(outcome.reason or "bridge produced no answer")

    return process
