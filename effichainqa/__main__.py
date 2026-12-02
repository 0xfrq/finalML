import argparse
import json
from pathlib import Path

from .contracts import QuestionInput, TraceRecord
from .runner import load_dataset, load_ids, run_question


def process_fixture(item: QuestionInput, trace: TraceRecord) -> None:
    if item["id"] != "example-bridge-01":
        raise ValueError("stub only supports example-bridge-01")

    titles = [passage["title"] for passage in item["candidates"]]

    if trace["mode"] == "recreate":
        q1 = "Where was Maya Rowan born?"
        q2 = "What country is {bridge} in?"
        bridge_answer = "Northport"
        trace["predicted_type"] = "bridge"
        trace["subquestions"] = [q1, q2]
        trace["subanswers"] = [bridge_answer]
        trace["retrievals"].extend([
            {"stage": "hop1", "query": q1, "titles": ["Maya Rowan"]},
                {
                    "stage": "hop2",
                    "query": q2.replace("{bridge}", bridge_answer),
                    "titles": ["Northport"],
                },
        ])
    trace["retrievals"].append(
        {"stage": "original", "query": item["question"], "titles": titles}
    )
    trace["answer"] = "Lydora"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the EffiChainQA pipeline.")
    parser.add_argument("--dataset", required=True, type=Path, help="Input JSONL")
    parser.add_argument("--ids", required=True, type=Path, help="JSON array of IDs")
    parser.add_argument("--mode", required=True, choices=("baseline", "recreate"))
    parser.add_argument("--output", required=True, type=Path, help="New trace JSONL")
    parser.add_argument("--stub", action="store_true", help="Use the fictional fixture")
    args = parser.parse_args()

    error_count = 0
    try:
        if args.stub:
            process = process_fixture
        else:
            from .reader import read
            from .retriever import retrieve

            if args.mode == "baseline":
                from .baseline import make_baseline_processor

                process = make_baseline_processor(retrieve=retrieve, read=read)
            else:
                from .classifier import load_classifier
                from .decomposer import decompose_with_fallback
                from .recreate import make_recreate_processor

                classifier_path = Path(__file__).resolve().parents[1] / "artifacts/fina04/classifier.joblib"
                process = make_recreate_processor(
                    classify=load_classifier(classifier_path),
                    decompose=decompose_with_fallback,
                    retrieve=retrieve,
                    read=read,
                )

        ids = load_ids(args.ids)
        dataset = load_dataset(args.dataset)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as target:
            for question_id in ids:
                trace = run_question(
                    question_id, args.mode, dataset.get(question_id), process
                )
                target.write(json.dumps(trace, ensure_ascii=False) + "\n")
                if trace["status"] == "error":
                    error_count += 1
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(f"Wrote {len(ids)} records to {args.output} ({error_count} errors)")


if __name__ == "__main__":
    main()
