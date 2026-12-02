"""Run two real bridge questions end-to-end and save a traceable report.

Each case supplies the q1/q2 pair produced for a bridge question; the script
executes hop1, substitutes a1 into the {bridge} placeholder, retrieves for the
filled q2 plus the original question, and calls the final reader.
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from effichainqa.bridge import apply_bridge_outcome, run_bridge
from effichainqa.reader import get_reader_metadata
from effichainqa.retriever import DEFAULT_TOP_K
from effichainqa.runner import load_dataset, run_question

DEFAULT_INPUT = ROOT / "data" / "hotpotqa" / "smoke_input.jsonl"
DEFAULT_OUTPUT = ROOT / "docs" / "bridge-smoke.json"
DEFAULT_TRACE_OUTPUT = ROOT / "outputs" / "bridge-smoke-traces.jsonl"

CASES = (
    {
        "id": "5a7db0915542990b8f503a30",
        "q1": "Who was Jakob Lukas Schabelitz associated with?",
        "q2": "Which German philosopher was {bridge} associated with?",
    },
    {
        "id": "5a8587dd5542997b5ce40000",
        "q1": (
            "Who were the Basham brothers that appeared with World Wrestling "
            "Entertainment (WWE)?"
        ),
        "q2": "Which program did {bridge} participate in in 2007?",
    },
)

REQUIRED_TRACE_FIELDS = (
    "id",
    "mode",
    "predicted_type",
    "subquestions",
    "subanswers",
    "retrievals",
    "answer",
    "latency_ms",
    "status",
    "reason",
)


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()


def build_metadata() -> dict[str, object]:
    reader = get_reader_metadata()
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "HEAD"),
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "python": sys.version.split()[0],
        "reader": reader,
        "retriever": {"top_k": DEFAULT_TOP_K, "algorithm": "BM25Okapi", "k1": 1.5, "b": 0.75},
        "decomposition_source": "precomputed bridge q1/q2 for the selected smoke cases",
    }


def check_assertions(outcome, trace) -> dict[str, bool]:
    filled = outcome.q2_filled
    hop2_step = next(
        (step for step in trace["retrievals"] if step["stage"] == "hop2"),
        None,
    )
    merged_titles = [p["title"] for p in outcome.merged_passages]
    return {
        "hop1_answer_present": bool(outcome.a1),
        "placeholder_removed": bool(filled) and "{bridge}" not in filled,
        "hop2_query_changed": bool(filled) and filled != outcome.q2_template,
        "hop2_query_recorded": bool(hop2_step) and hop2_step["query"] == filled,
        "evidence_merged_without_duplicates": len(merged_titles)
        == len(dict.fromkeys(merged_titles)),
        "final_answer_present": bool(outcome.answer),
        "trace_has_contract_fields": all(key in trace for key in REQUIRED_TRACE_FIELDS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify the bridge hop chain on real smoke questions."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--trace-output", type=Path, default=DEFAULT_TRACE_OUTPUT)
    args = parser.parse_args()

    dataset = load_dataset(args.input)
    metadata = build_metadata()

    cases = []
    traces = []
    for case in CASES:
        question_id = case["id"]
        row = dataset.get(question_id)
        if row is None:
            raise SystemExit(f"{question_id} is missing from {args.input}")

        captured = {}

        def process(item, trace):
            outcome = run_bridge(
                item["question"],
                case["q1"],
                case["q2"],
                item["candidates"],
            )
            captured["outcome"] = outcome
            apply_bridge_outcome(trace, outcome)
            if outcome.answer is None:
                raise ValueError(outcome.reason or "bridge produced no answer")

        trace = run_question(question_id, "recreate", row, process)
        outcome = captured["outcome"]
        assertions = check_assertions(outcome, trace)

        item = {
            "id": question_id,
            "question": row["question"],
            "q1": outcome.q1,
            "a1": outcome.a1,
            "q2_template": outcome.q2_template,
            "q2_filled": outcome.q2_filled,
            "status": outcome.status,
            "reason": outcome.reason,
            "answer": outcome.answer,
            "evidence_titles": outcome.to_dict()["evidence_titles"],
            "assertions": assertions,
            "assertions_passed": all(assertions.values()),
            "latency_ms": round(float(trace["latency_ms"]), 2),
            "trace": trace,
        }
        cases.append(item)
        traces.append(trace)

        print(
            f"[{question_id}] {outcome.status} latency={item['latency_ms']}ms "
            f"assertions={'PASS' if item['assertions_passed'] else 'FAIL'}",
            flush=True,
        )
        print(f"  Q : {row['question']}", flush=True)
        print(f"  q1: {outcome.q1}", flush=True)
        print(f"  a1: {outcome.a1}", flush=True)
        print(f"  q2: {outcome.q2_filled}", flush=True)
        print(f"  answer: {outcome.answer}", flush=True)
        for stage, titles in item["evidence_titles"].items():
            print(f"  evidence {stage}: {titles}", flush=True)
        if outcome.reason:
            print(f"  reason: {outcome.reason}", flush=True)

    summary = {
        "total": len(cases),
        "ok": sum(case["status"] == "ok" for case in cases),
        "fallback": sum(case["status"] == "fallback" for case in cases),
        "error": sum(case["status"] == "error" for case in cases),
        "assertions_passed": sum(case["assertions_passed"] for case in cases),
    }
    payload = {"metadata": metadata, "summary": summary, "cases": cases, "traces": traces}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    args.trace_output.parent.mkdir(parents=True, exist_ok=True)
    args.trace_output.write_text(
        "\n".join(json.dumps(trace, ensure_ascii=False) for trace in traces) + "\n",
        encoding="utf-8",
    )

    print("\nSummary:", json.dumps(summary))
    print(f"Wrote {args.output}")
    print(f"Wrote {args.trace_output}")

    if summary["assertions_passed"] != summary["total"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
