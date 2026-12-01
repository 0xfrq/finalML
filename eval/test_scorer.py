import json
import unittest
from pathlib import Path

# Expected values mirror the official HotpotQA evaluator
# (hotpotqa/hotpot/hotpot_evaluate_v1.py).
from scorer import (
    compute_exact,
    compute_f1,
    evaluate_mode,
    format_markdown_table,
    index_by_id,
    load_records,
    normalize_answer,
)

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


class TestHotpotQAScorer(unittest.TestCase):
    def test_normalization_exact_match(self):
        gold = "The University of California, Berkeley"
        pred = "university of california berkeley."
        self.assertEqual(normalize_answer(gold), "university of california berkeley")
        self.assertEqual(compute_exact(pred, gold), 1.0)
        self.assertEqual(compute_f1(pred, gold), 1.0)

    def test_partial_answer_f1(self):
        gold = "Barack Hussein Obama"
        pred = "Barack Obama"
        self.assertEqual(compute_exact(pred, gold), 0.0)
        self.assertAlmostEqual(compute_f1(pred, gold), 0.8, places=4)

    def test_yes_no_official_behavior(self):
        self.assertEqual(compute_exact("Yes!", "yes"), 1.0)
        self.assertEqual(compute_f1("Yes!", "yes"), 1.0)
        self.assertEqual(compute_exact("no", "yes"), 0.0)
        self.assertEqual(compute_f1("no", "yes"), 0.0)
        self.assertEqual(compute_f1("yes, they are", "yes"), 0.0)

    def test_empty_failed_and_missing_ids(self):
        gold_records = [
            {"_id": "q1", "answer": "The Eiffel Tower", "type": "bridge"},
            {"_id": "q2", "answer": "New York City", "type": "bridge"},
            {"_id": "q3", "answer": "yes", "type": "comparison"},
            {"_id": "q4", "answer": "1998", "type": "comparison"},
        ]
        pred_records = [
            {"_id": "q1", "prediction": "Eiffel Tower", "failed": False, "latency_ms": 100.0},
            {"_id": "q2", "prediction": "", "failed": False, "latency_ms": 200.0},
            {"_id": "q3", "prediction": "yes", "failed": True, "latency_ms": 300.0},
        ]

        gold_map = index_by_id(gold_records)
        pred_map = index_by_id(pred_records)
        summary = evaluate_mode(gold_map, pred_map, list(gold_map.keys()))

        self.assertEqual(summary["overall"]["n"], 4)
        self.assertEqual(summary["overall"]["em"], 25.0)
        self.assertEqual(summary["overall"]["f1"], 25.0)
        self.assertEqual(summary["overall"]["failed"], 3)
        self.assertEqual(summary["overall"]["median_latency_ms"], 200.0)

        self.assertEqual(summary["bridge"]["n"], 2)
        self.assertEqual(summary["bridge"]["em"], 50.0)
        self.assertEqual(summary["bridge"]["failed"], 1)
        self.assertEqual(summary["bridge"]["median_latency_ms"], 150.0)

        self.assertEqual(summary["comparison"]["n"], 2)
        self.assertEqual(summary["comparison"]["em"], 0.0)
        self.assertEqual(summary["comparison"]["failed"], 2)
        self.assertEqual(summary["comparison"]["median_latency_ms"], 300.0)

        table_md = format_markdown_table({"baseline": summary})
        self.assertIn("| baseline | overall | 4 | 25.00 | 25.00 | 3 | 200.00 |", table_md)

    def test_trace_records_use_answer_status_and_latency(self):
        gold_records = [
            {"_id": "q1", "answer": "Lydora", "type": "bridge"},
            {"_id": "q2", "answer": "yes", "type": "comparison"},
        ]
        trace_records = [
            {
                "id": "q1",
                "mode": "recreate",
                "answer": "Lydora",
                "status": "ok",
                "latency_ms": 12.5,
            },
            {
                "id": "q2",
                "mode": "recreate",
                "answer": "yes",
                "status": "error",
                "latency_ms": 50.0,
            },
        ]

        summary = evaluate_mode(
            index_by_id(gold_records),
            index_by_id(trace_records),
            ["q1", "q2"],
        )

        self.assertEqual(summary["overall"]["n"], 2)
        self.assertEqual(summary["overall"]["em"], 50.0)
        self.assertEqual(summary["overall"]["f1"], 50.0)
        self.assertEqual(summary["overall"]["failed"], 1)
        self.assertEqual(summary["overall"]["median_latency_ms"], 31.25)
        self.assertEqual(summary["bridge"]["em"], 100.0)
        self.assertEqual(summary["comparison"]["failed"], 1)

    def test_sample_fixtures_match_saved_report(self):
        gold_map = index_by_id(load_records(str(FIXTURES / "gold.example.jsonl")))
        pred_map = index_by_id(
            load_records(str(FIXTURES / "sample_preds_baseline.jsonl"))
        )
        summary = evaluate_mode(gold_map, pred_map, list(gold_map.keys()))
        report = json.loads(
            (FIXTURES / "sample_report.json").read_text(encoding="utf-8")
        )

        self.assertEqual(report["evaluated_ids_count"], len(gold_map))
        self.assertEqual(report["metrics"]["baseline"], summary)


if __name__ == "__main__":
    unittest.main()
