"""Check paired CLI traces against the fixed HotpotQA smoke input or a subset."""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from effichainqa.classifier import load_classifier
from effichainqa.contracts import TraceRecord
from effichainqa.retriever import DEFAULT_TOP_K, retrieve
from effichainqa.runner import load_dataset, load_ids, validate_question


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_trace(path: Path, ids: list[str], mode: str) -> list[TraceRecord]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    require([row["id"] for row in rows] == ids, f"{path}: expected one record per ordered smoke ID")
    for row in rows:
        label = f"{mode}/{row['id']}"
        require(row.keys() == TraceRecord.__required_keys__, f"{label}: wrong trace fields")
        require(row["mode"] == mode, f"{label}: wrong trace mode")
        require(math.isfinite(row["latency_ms"]) and row["latency_ms"] > 0, f"{label}: invalid latency")
        require(row["status"] in {"ok", "fallback", "error"}, f"{label}: invalid status")
        if row["status"] == "error":
            require(row["answer"] is None and bool(row["reason"]), f"{label}: incomplete error trace")
        else:
            require(isinstance(row["answer"], str) and bool(row["answer"].strip()), f"{label}: empty answer")
        if row["status"] == "fallback":
            require(bool(row["reason"]), f"{label}: missing fallback reason")
    return rows


def verify(baseline_path: Path, recreate_path: Path, ids_path: Path | None = None) -> None:
    smoke = Path("data/hotpotqa")
    smoke_ids = load_ids(smoke / "smoke_ids.json")
    dataset = load_dataset(smoke / "smoke_input.jsonl")
    require(len(smoke_ids) == 10 and set(dataset) == set(smoke_ids), "expected the project's 10 smoke IDs")
    ids = load_ids(ids_path) if ids_path is not None else smoke_ids
    require(set(ids) <= set(smoke_ids), "expected a subset of smoke IDs")
    baseline_rows = read_trace(baseline_path, ids, "baseline")
    recreate_rows = read_trace(recreate_path, ids, "recreate")
    classify = load_classifier("artifacts/fina04/classifier.joblib")
    covered_routes = set()
    for base, multi in zip(baseline_rows, recreate_rows, strict=True):
        item = validate_question(dataset[base["id"]])
        question = item["question"]
        passages = retrieve(question, item["candidates"], DEFAULT_TOP_K)
        original = {"stage": "original", "query": question, "titles": [p["title"] for p in passages]}
        require(
            base["status"] == "ok" and base["retrievals"] == [original],
            f"{base['id']}: wrong baseline evidence or status",
        )
        require(
            base["predicted_type"] is None and not base["subquestions"] and not base["subanswers"],
            f"{base['id']}: unexpected baseline routing",
        )

        predicted = classify(question)
        require(multi["predicted_type"] == predicted, f"{base['id']}: wrong recreate route")
        reason = multi["reason"] or ""
        require("generation failed" not in reason, f"{base['id']}: decomposer runtime failed")

        if reason.startswith("decomposition fallback:"):
            require(
                multi["status"] == "fallback"
                and multi["retrievals"] == [original]
                and multi["answer"] == base["answer"],
                f"{base['id']}: fallback differs from the original-question baseline",
            )
        elif multi["status"] == "ok" and [step["stage"] for step in multi["retrievals"]] == [
            "hop1",
            "hop2",
            "original",
        ]:
            q1, q2, original_step = multi["retrievals"]
            require(q1["query"] != q2["query"], f"{base['id']}: identical hop queries")
            require("{bridge}" not in q2["query"], f"{base['id']}: unresolved bridge placeholder")
            require(
                multi["subquestions"] == [q1["query"], q2["query"]],
                f"{base['id']}: subquestions differ from hop queries",
            )
            require(original_step == original, f"{base['id']}: wrong original-question evidence")
            for hop in (q1, q2):
                hop_passages = retrieve(hop["query"], item["candidates"], DEFAULT_TOP_K)
                require(
                    hop["titles"] == [p["title"] for p in hop_passages],
                    f"{base['id']}: wrong {hop['stage']} evidence",
                )
            expected_answers = 1 if predicted == "bridge" else 2
            complete = (
                len(multi["subanswers"]) == expected_answers
                and all(answer and answer.strip() for answer in multi["subanswers"])
                and bool(q1["titles"] and q2["titles"])
            )
            if complete:
                covered_routes.add(predicted)
            elif ids_path is not None:
                raise ValueError(f"{base['id']}: expected both hops and their intermediate answers")
        elif ids_path is not None:
            raise ValueError(f"{base['id']}: expected a completed multi-hop trace")

        if ids_path is not None:
            require(multi["status"] == "ok", f"{base['id']}: expected ok status")

    require(covered_routes == {"bridge", "comparison"}, "expected a completed trace for each route")
    for mode, rows in (("baseline", baseline_rows), ("recreate", recreate_rows)):
        print(f"{mode}: {len(rows)} valid records, {dict(Counter(row['status'] for row in rows))}")
    print("Verified input contract, classifier routing, evidence, and original-question fallback.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--recreate", required=True, type=Path)
    parser.add_argument("--ids", type=Path, help="Require completed traces for a smoke subset containing both routes")
    args = parser.parse_args()
    verify(args.baseline, args.recreate, args.ids)
