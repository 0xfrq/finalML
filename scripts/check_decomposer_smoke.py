import argparse
import json
import os
import re
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from effichainqa.decomposer import (
    Decomposer,
    DecomposerConfig,
    QwenGenerator,
)

DEFAULT_INPUT = ROOT / "data" / "hotpotqa" / "smoke_input.jsonl"
DEFAULT_GOLD = ROOT / "data" / "hotpotqa" / "smoke_gold.jsonl"
DEFAULT_OUTPUT = ROOT / "docs" / "decomposer-smoke.json"
TYPES = ("bridge", "comparison")

# Common title words that should not make a title "match" a sub-question.
GENERIC_WORDS = {
    "american", "album", "architecture", "author", "band", "building",
    "character", "church", "city", "club", "company", "county", "district",
    "episode", "film", "game", "government", "history", "hospital", "house",
    "island", "lake", "league", "music", "national", "park", "party", "prize",
    "river", "road", "school", "season", "series", "song", "station", "street",
    "style", "team", "united", "university", "war", "world", "writer",
}
WH_WORDS = {"who", "whom", "whose", "what", "which", "where", "when", "why", "how"}


def load_jsonl(path: Path) -> list[dict[str, object]]:
    rows = []
    with path.open(encoding="utf-8-sig") as source:
        for line_no, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            rows.append(row)
    return rows


def significant_tokens(text: str) -> set[str]:
    tokens = {
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) >= 4 and token not in GENERIC_WORDS
    }
    return tokens


def title_matches(question: str, title: str) -> bool:
    title_tokens = significant_tokens(title)
    if not title_tokens:
        return False
    return bool(significant_tokens(question) & title_tokens)


def is_wh_question(question: str) -> bool:
    words = set(re.findall(r"[a-z]+", question.lower()))
    return bool(words & WH_WORDS)


def review_flags(case: dict[str, object], gold: dict[str, object]) -> list[str]:
    if case["status"] != "ok":
        return ["fallback"]

    flags: list[str] = []
    q1 = str(case["q1"])
    q2 = str(case["q2"])
    facts = gold.get("supporting_facts")
    titles = (
        facts.get("title", []) if isinstance(facts, dict) else []
    )
    unique_titles = list(dict.fromkeys(str(title) for title in titles))

    if case["type"] == "comparison":
        matched1 = [title for title in unique_titles if title_matches(q1, title)]
        matched2 = [title for title in unique_titles if title_matches(q2, title)]
        if not matched1 or not matched2:
            flags.append("comparison_entities_not_matched")
        elif set(matched1) == set(matched2):
            flags.append("both_subquestions_match_same_entity")
        if not is_wh_question(q1) or not is_wh_question(q2):
            flags.append("comparison_not_wh")
    else:
        matched = [title for title in unique_titles if title_matches(q1, title)]
        if not matched:
            flags.append("bridge_entity_not_matched")
        if not is_wh_question(q2):
            flags.append("bridge_q2_not_wh")

    return flags


def select_cases(
    rows: list[dict[str, object]],
    gold_by_id: dict[str, dict[str, object]],
    per_type: int,
) -> list[dict[str, object]]:
    selected = []
    for question_type in TYPES:
        count = 0
        for row in rows:
            question_id = str(row.get("id", ""))
            gold = gold_by_id.get(question_id)
            if gold is None or gold.get("type") != question_type:
                continue
            selected.append({"input": row, "gold": gold})
            count += 1
            if count >= per_type:
                break
        if count < per_type:
            print(
                f"Warning: only {count} {question_type} cases available",
                file=sys.stderr,
            )
    return selected


def build_summary(cases: list[dict[str, object]]) -> dict[str, dict[str, int]]:
    summary = {}
    for question_type in TYPES:
        type_cases = [case for case in cases if case["type"] == question_type]
        summary[question_type] = {
            "total": len(type_cases),
            "ok": sum(case["status"] == "ok" for case in type_cases),
            "fallback": sum(case["status"] == "fallback" for case in type_cases),
            "review_flags": sum(
                bool(case.get("review", {}).get("flags")) for case in type_cases
            ),
            "attempts": sum(int(case["attempts"]) for case in type_cases),
        }
    return summary


def print_summary(summary: dict[str, dict[str, int]], output: Path) -> None:
    print("\nSummary:")
    for question_type in TYPES:
        item = summary[question_type]
        print(
            f"  {question_type}: {item['ok']}/{item['total']} ok, "
            f"{item['fallback']} fallback, "
            f"{item['review_flags']} review flags, "
            f"{item['attempts']} attempts"
        )
    print(f"Wrote {output}")


def recompute_review(output: Path, gold_path: Path) -> None:
    if not output.exists():
        raise SystemExit(f"{output} does not exist; run the smoke check first")
    payload = json.loads(output.read_text(encoding="utf-8"))
    gold_by_id = {str(row["id"]): row for row in load_jsonl(gold_path)}
    for case in payload.get("cases", []):
        gold = gold_by_id.get(str(case.get("id")))
        if gold is None:
            case["review"] = {"flags": ["missing_gold"]}
        else:
            case["review"] = {"flags": review_flags(case, gold)}
    payload["summary"] = build_summary(payload.get("cases", []))
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print_summary(payload["summary"], output)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the decomposer on 5 bridge and 5 comparison smoke cases."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--per-type", type=int, default=5)
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Do not download model files; use the Hugging Face cache only.",
    )
    parser.add_argument(
        "--recompute-review",
        action="store_true",
        help="Recompute review flags from an existing output file without the model.",
    )
    args = parser.parse_args()

    if args.recompute_review:
        recompute_review(args.output, args.gold)
        return
    if args.per_type <= 0:
        parser.error("--per-type must be positive")
    if args.local_files_only:
        os.environ["DECOMPOSER_LOCAL_FILES_ONLY"] = "1"

    rows = load_jsonl(args.input)
    gold_rows = load_jsonl(args.gold)
    gold_by_id = {str(row["id"]): row for row in gold_rows}
    selected = select_cases(rows, gold_by_id, args.per_type)
    if not selected:
        raise SystemExit("No matching smoke cases found")

    config = DecomposerConfig.load()
    print("Loading decomposer model...", flush=True)
    generator = QwenGenerator(config)
    generator.load()
    decomposer = Decomposer(generator, config)

    cases = []
    for item in selected:
        row = item["input"]
        gold = item["gold"]
        question = str(row["question"])
        question_type = str(gold["type"])
        start = perf_counter()
        result = decomposer.decompose_with_fallback(question, question_type)
        latency_ms = round((perf_counter() - start) * 1000, 2)
        case = {
            "id": row["id"],
            "type": question_type,
            "question": question,
            "status": result.status,
            "q1": result.q1,
            "q2": result.q2,
            "reason": result.reason,
            "first_error": result.first_error,
            "attempts": result.attempts,
            "raw_outputs": list(result.raw_outputs),
            "latency_ms": latency_ms,
            "review": {"flags": review_flags(
                {
                    "status": result.status,
                    "type": question_type,
                    "q1": result.q1,
                    "q2": result.q2,
                },
                gold,
            )},
        }
        cases.append(case)

        print(
            f"[{question_type}] {case['id']} {result.status} "
            f"attempts={result.attempts}",
            flush=True,
        )
        print(f"  Q : {question}", flush=True)
        print(f"  q1: {case['q1']}", flush=True)
        print(f"  q2: {case['q2']}", flush=True)
        if case["review"]["flags"]:
            print(
                f"  review: {', '.join(case['review']['flags'])}",
                flush=True,
            )
        if result.reason:
            print(f"  reason: {result.reason}", flush=True)

    summary = build_summary(cases)
    payload = {
        "metadata": config.metadata(),
        "summary": summary,
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print_summary(summary, args.output)


if __name__ == "__main__":
    main()
