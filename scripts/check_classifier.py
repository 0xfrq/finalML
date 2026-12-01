import argparse
import json
from collections import Counter
from pathlib import Path

from effichainqa.classifier import LABELS, load_classifier
from effichainqa.data_loader import load_eval_input, load_gold

def main() -> None:
    parser = argparse.ArgumentParser(description="Check classifier on the 10 smoke IDs.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    classify = load_classifier(args.model)
    smoke = load_eval_input("smoke")
    gold = load_gold("smoke")

    ids = [item["id"] for item in smoke]
    if len(ids) != 10 or len(set(ids)) != 10 or set(ids) != set(gold):
        raise ValueError("Smoke input and gold must have the same 10 unique IDs")

    predictions = []
    for item in smoke:
        question_id = item["id"]
        question = item["question"]
        predicted_type = classify(question)
        gold_type = gold[question_id]["type"]

        predictions.append({
            "id": question_id,
            "question": question,
            "predicted_type": predicted_type,
            "gold_type": gold_type,
            "correct": predicted_type == gold_type
        })

        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="\n") as target:
            for row in predictions:
                target.write(json.dumps(row, ensure_ascii=False) + "\n")

    predicted_counts = Counter(row["predicted_type"] for row in predictions)
    distribution = {label: predicted_counts[label] for label in LABELS}
    correct = sum(row["correct"] for row in predictions)

    print(f"Predicted: {distribution}")
    print(f"Correct on smoke: {correct}/{len(predictions)}")

    for row in predictions:
        if not row["correct"]:
            print(
                f"Wrong ID {row['id']}: gold={row['gold_type']}, "
                f"predicted={row['predicted_type']}. {row['question']}"
            )

    print(f"Saved {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()