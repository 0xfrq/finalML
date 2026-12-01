import argparse
import json
import re
import statistics
import string
from collections import Counter
from pathlib import Path


def normalize_answer(s: str) -> str:
    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text: str) -> str:
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def compute_exact(prediction: str, ground_truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def compute_f1(prediction: str, ground_truth: str) -> float:
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    zero_metric_tokens = {"yes", "no", "noanswer"}
    if (
        normalized_prediction in zero_metric_tokens
        or normalized_ground_truth in zero_metric_tokens
    ) and normalized_prediction != normalized_ground_truth:
        return 0.0

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()

    if not prediction_tokens or not ground_truth_tokens:
        return 0.0

    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    return (2 * precision * recall) / (precision + recall)


def load_records(file_path: str) -> list[dict]:
    path = Path(file_path)
    # utf-8-sig also accepts plain UTF-8 while tolerating a Windows BOM.
    raw = path.read_text(encoding="utf-8-sig").strip()
    if not raw:
        return []
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    data = json.loads(raw)
    if isinstance(data, dict):
        if "answer" in data and isinstance(data["answer"], dict):
            records = []
            for qid, ans in data["answer"].items():
                lat = data.get("latency_ms", {}).get(qid)
                failed = data.get("failed", {}).get(qid, False)
                records.append(
                    {
                        "_id": qid,
                        "prediction": ans,
                        "failed": failed,
                        "latency_ms": lat,
                    }
                )
            return records
        if "_id" in data or "id" in data:
            return [data]
        return [
            {"_id": k, **(v if isinstance(v, dict) else {"prediction": v})}
            for k, v in data.items()
        ]
    return data


def index_by_id(records: list[dict]) -> dict[str, dict]:
    indexed = {}
    for item in records:
        qid = item.get("_id") or item.get("id")
        if qid is not None:
            indexed[str(qid)] = item
    return indexed


def get_prediction(record: dict | None) -> str | None:
    """Return the answer from either a prediction record or a trace record."""
    if record is None:
        return None
    if "prediction" in record:
        return record["prediction"]
    return record.get("answer")


def is_empty_or_failed(record: dict | None) -> bool:
    if record is None:
        return True
    if bool(record.get("failed", False)):
        return True
    if str(record.get("status", "ok")).lower() in {"error", "failed"}:
        return True
    pred = get_prediction(record)
    if pred is None:
        return True
    if normalize_answer(str(pred)) == "":
        return True
    return False


def evaluate_mode(
    gold_map: dict[str, dict],
    pred_map: dict[str, dict],
    eval_ids: list[str],
) -> dict:
    buckets = {
        "overall": {"em": [], "f1": [], "failed": 0, "latencies": []},
    }

    for qid in eval_ids:
        gold_item = gold_map[qid]
        gold_answer = str(gold_item["answer"])
        qtype = str(gold_item.get("type") or "unknown").lower()

        pred_item = pred_map.get(qid)
        failed = is_empty_or_failed(pred_item)

        if failed:
            em = 0.0
            f1 = 0.0
        else:
            pred_text = str(get_prediction(pred_item))
            em = compute_exact(pred_text, gold_answer)
            f1 = compute_f1(pred_text, gold_answer)

        latency = None
        if pred_item is not None:
            raw_lat = pred_item.get("latency_ms", pred_item.get("latency"))
            if isinstance(raw_lat, (int, float)):
                latency = float(raw_lat)

        if qtype not in buckets:
            buckets[qtype] = {"em": [], "f1": [], "failed": 0, "latencies": []}

        target_groups = ["overall"] if qtype == "overall" else ["overall", qtype]

        for grp in target_groups:
            buckets[grp]["em"].append(em)
            buckets[grp]["f1"].append(f1)
            if failed:
                buckets[grp]["failed"] += 1
            if latency is not None:
                buckets[grp]["latencies"].append(latency)

    summary = {}
    for grp, stats in buckets.items():
        n = len(stats["em"])
        summary[grp] = {
            "n": n,
            "em": round((sum(stats["em"]) / n) * 100, 2) if n > 0 else 0.0,
            "f1": round((sum(stats["f1"]) / n) * 100, 2) if n > 0 else 0.0,
            "failed": stats["failed"],
            "median_latency_ms": (
                round(statistics.median(stats["latencies"]), 2)
                if stats["latencies"]
                else None
            ),
        }
    return summary


def format_markdown_table(results_by_mode: dict[str, dict]) -> str:
    headers = [
        "Mode",
        "Split",
        "N",
        "EM (%)",
        "F1 (%)",
        "Empty/Failed",
        "Median Latency (ms)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    preferred_splits = ["overall", "bridge", "comparison"]
    for mode_name, summary in results_by_mode.items():
        splits = [s for s in preferred_splits if s in summary]
        splits += [s for s in summary if s not in preferred_splits]
        for split in splits:
            row = summary[split]
            lat_str = (
                f"{row['median_latency_ms']:.2f}"
                if row["median_latency_ms"] is not None
                else "-"
            )
            lines.append(
                f"| {mode_name} | {split} | {row['n']} | "
                f"{row['em']:.2f} | {row['f1']:.2f} | "
                f"{row['failed']} | {lat_str} |"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="HotpotQA FinalML Scorer")
    parser.add_argument("--gold", required=True, help="Path to gold JSON/JSONL file")
    parser.add_argument(
        "--preds",
        nargs="+",
        required=True,
        help="Prediction files formatted as mode=path (e.g. baseline=pred_base.json recreate=pred_rec.json)",
    )
    parser.add_argument(
        "--intersection",
        action="store_true",
        help="Evaluate only on the intersection of completed IDs across all modes",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional path to save structured evaluation metrics as JSON",
    )
    args = parser.parse_args()

    gold_map = index_by_id(load_records(args.gold))
    mode_preds: dict[str, dict[str, dict]] = {}

    for spec in args.preds:
        if "=" in spec:
            mode_name, file_path = spec.split("=", 1)
        else:
            file_path = spec
            mode_name = Path(file_path).stem
        mode_preds[mode_name] = index_by_id(load_records(file_path))

    if args.intersection:
        common_ids = set(gold_map.keys())
        for pmap in mode_preds.values():
            completed = {
                qid for qid, rec in pmap.items() if not is_empty_or_failed(rec)
            }
            common_ids &= completed
        eval_ids = [qid for qid in gold_map.keys() if qid in common_ids]
    else:
        eval_ids = list(gold_map.keys())

    results = {}
    for mode_name, pmap in mode_preds.items():
        results[mode_name] = evaluate_mode(gold_map, pmap, eval_ids)

    print(format_markdown_table(results))

    if args.output_json:
        Path(args.output_json).write_text(
            json.dumps(
                {"evaluated_ids_count": len(eval_ids), "metrics": results},
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
