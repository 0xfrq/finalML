import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from effichainqa.contracts import DecompositionError
from effichainqa.decomposer import Decomposer, DecomposerConfig, QwenGenerator

CASES = [
    (
        "bridge",
        "What party does the House of Commons representative for Congleton "
        "belong to?",
    ),
    (
        "comparison",
        "What occupations are shared by Maher Sabry and Til Schweiger?",
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check the decomposer against one bridge and one comparison case."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON file for metadata and generated sub-questions",
    )
    args = parser.parse_args()

    config = DecomposerConfig.load()
    generator = QwenGenerator(config)
    generator.load()
    decomposer = Decomposer(generator, config)
    results = {"metadata": config.metadata(), "cases": []}
    failed = False

    for question_type, question in CASES:
        start = perf_counter()
        try:
            q1, q2 = decomposer(question, question_type)
            case = {
                "type": question_type,
                "question": question,
                "q1": q1,
                "q2": q2,
                "latency_ms": round((perf_counter() - start) * 1000, 2),
            }
            print(f"[{question_type}] q1: {q1}")
            print(f"[{question_type}] q2: {q2}")
        except DecompositionError as exc:
            failed = True
            case = {
                "type": question_type,
                "question": question,
                "error": str(exc),
                "latency_ms": round((perf_counter() - start) * 1000, 2),
            }
            print(f"[{question_type}] ERROR: {exc}", file=sys.stderr)
        results["cases"].append(case)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(results, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {args.output}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
