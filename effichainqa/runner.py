import json
from collections.abc import Callable
from pathlib import Path 
from time import perf_counter
from typing import cast

from .contracts import Mode, Passage, QuestionInput, TraceRecord

Processor = Callable[[QuestionInput, TraceRecord], None]

_REQUIRED_PASSAGE_KEYS = frozenset(Passage.__required_keys__)

def load_ids(path: Path) -> list[str]:
    ids = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(ids, list) or not ids:
        raise ValueError(f"{path}: expected a non-empty JSON array of IDs")
    if any(not isinstance(item, str) or not item.strip() for item in ids):
        raise ValueError(f"{path}: every ID must be a non-empty string")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: dpulicate ID in selection")
    return ids

def load_dataset(path: Path) -> dict[str, dict[str, object]]:
    records = {}
    with path.open(encoding="utf-8-sig") as source:
        for line_no, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc

            question_id = row.get("id") if isinstance(row, dict) else None
            if not isinstance(question_id, str) or not question_id.strip():
                raise ValueError(f"{path}:{line_no}: expected a non-empty id")
            if question_id in records:
                raise ValueError(f"{path}:{line_no}: duplicate id {question_id}")
            records[question_id] = row
    return records

def validate_question(row: dict[str, object]) -> QuestionInput:
    if row.keys() != QuestionInput.__required_keys__:
        raise ValueError("expected exactly id, question and candidates")
    question = row["question"]
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    candidates = row["candidates"]
    if not isinstance(candidates, list):
        raise ValueError("candidates must be a list")

    normalized: list[Passage] = []
    for passage in candidates:
        if not isinstance(passage, dict) or not _REQUIRED_PASSAGE_KEYS <= passage.keys():
            raise ValueError("each candidate must have title, text and score")
        title = passage["title"]
        text = passage["text"]
        score = passage["score"]
        if not isinstance(title, str) or not isinstance(text, str):
            raise ValueError("passage title and text must be strings")
        if score is not None and not isinstance(score, (int, float)):
            raise ValueError("passage score must be a number or null")
        normalized.append({"title": title, "text": text, "score": score})

    # Datasets may carry extra fields such as ``sentences``; the contract only
    # consumes title, text, and score, so downstream code gets a clean record.
    return cast(
        QuestionInput,
        {
            "id": row["id"],
            "question": question,
            "candidates": normalized,
        },
    )


def run_question(
    question_id: str,
    mode: Mode,
    row: dict[str, object] | None,
    process: Processor,
) -> TraceRecord:
    trace: TraceRecord = {
        "id": question_id,
        "mode": mode,
        "predicted_type": None,
        "subquestions": [],
        "subanswers": [],
        "retrievals": [],
        "answer": None,
        "latency_ms": 0.0,
        "status": "ok",
        "reason": None,
    }


    start = perf_counter()
    try:
        if row is None:
            raise ValueError("requested ID is missing from the dataset")
        process(validate_question(row), trace)
        answer = trace["answer"]
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("processor did not produce an answer")
        trace["answer"] = answer.strip()
    except Exception as exc:
        trace["answer"] = None
        trace["status"] = "error"
        trace["reason"] = f"{type(exc).__name__}: {exc}"
    finally:
        trace["latency_ms"] = (perf_counter() - start) * 1000
    return trace
