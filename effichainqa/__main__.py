import argparse
import json
from contextlib import ExitStack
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
    parser.add_argument(
        "--ollama-qa-model",
        help="Use this local Ollama model for the reader and recreate decomposer",
    )
    parser.add_argument(
        "--ollama-evidence-selection", action="store_true",
        help="After both hops, compare the multi-hop answer with an original-evidence answer",
    )
    parser.add_argument("--decision-output", type=Path, help="New JSONL for evidence-selection decisions")
    args = parser.parse_args()
    if args.stub and args.ollama_qa_model:
        parser.error("--stub and --ollama-qa-model cannot be combined")
    if args.ollama_evidence_selection and (not args.ollama_qa_model or args.mode != "recreate"):
        parser.error("--ollama-evidence-selection requires an Ollama model and recreate mode")
    if args.decision_output and not args.ollama_evidence_selection:
        parser.error("--decision-output requires --ollama-evidence-selection")

    error_count = 0
    try:
        if args.stub:
            process = process_fixture
        else:
            from .retriever import retrieve

            if args.ollama_qa_model:
                from .ollama_reader import OllamaReader, make_ollama_decomposer

                read = OllamaReader(args.ollama_qa_model, select_with_evidence=args.ollama_evidence_selection)
            else:
                from .reader import read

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
                    decompose=(
                        make_ollama_decomposer(args.ollama_qa_model)
                        if args.ollama_qa_model else decompose_with_fallback
                    ),
                    retrieve=retrieve,
                    read=read,
                    read_final=read.read_final if args.ollama_qa_model else None,
                )

        ids = load_ids(args.ids)
        dataset = load_dataset(args.dataset)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with ExitStack() as stack:
            target = stack.enter_context(args.output.open("x", encoding="utf-8", newline="\n", buffering=1))
            decisions = None
            if args.decision_output:
                args.decision_output.parent.mkdir(parents=True, exist_ok=True)
                decisions = stack.enter_context(args.decision_output.open("x", encoding="utf-8", newline="\n"))
            for question_id in ids:
                if decisions is not None:
                    read.last_selection = None
                trace = run_question(
                    question_id, args.mode, dataset.get(question_id), process
                )
                target.write(json.dumps(trace, ensure_ascii=False) + "\n")
                if decisions is not None:
                    selection = read.last_selection or {
                        "decision": None, "original_answer": None, "multihop_answer": None,
                    }
                    decisions.write(json.dumps({"id": question_id, **selection}, ensure_ascii=False) + "\n")
                if trace["status"] == "error":
                    error_count += 1
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(f"Wrote {len(ids)} records to {args.output} ({error_count} errors)")


if __name__ == "__main__":
    main()
