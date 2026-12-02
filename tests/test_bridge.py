import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from effichainqa.bridge import (
    apply_bridge_outcome,
    make_bridge_processor,
    merge_passages,
    normalize_bridge_answer,
    run_bridge,
)
from effichainqa.runner import run_question

Q1 = "Who were the Basham brothers that appeared with World Wrestling Entertainment?"
Q2 = "Which program did {bridge} participate in in 2007?"
QUESTION = (
    "What program did this Basham brother who appeared with World Wrestling "
    "Entertainment between 2002 and 2007 participate in 2007?"
)

PASSAGES = [
    {"title": "Basham brothers", "text": "The Basham brothers were Doug and Danny.", "score": 0.9},
    {"title": "WWE", "text": "World Wrestling Entertainment is a wrestling company.", "score": 0.8},
    {"title": "The Great American Bash", "text": "A pay-per-view event.", "score": 0.7},
    {"title": "Basham brothers", "text": "The Basham brothers were Doug and Danny.", "score": 0.9},
]


class FakeRetriever:
    def __init__(self, mapping):
        self.mapping = mapping
        self.calls = []

    def __call__(self, query, candidates, k=5):
        self.calls.append((query, k))
        return list(self.mapping.get(query, candidates[:k]))


class FakeReader:
    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def __call__(self, question, passages, hints=None):
        self.calls.append((question, list(passages), hints))
        return self.answers.get(question)


def empty_trace():
    return {
        "id": "x",
        "mode": "recreate",
        "predicted_type": None,
        "subquestions": [],
        "subanswers": [],
        "retrievals": [],
        "answer": None,
        "latency_ms": 0.0,
        "status": "ok",
        "reason": None,
    }


class TestBridgeHelpers(unittest.TestCase):
    def test_normalize_bridge_answer(self):
        self.assertEqual(normalize_bridge_answer("  Doug Basham "), "Doug Basham")
        self.assertIsNone(normalize_bridge_answer(None))
        self.assertIsNone(normalize_bridge_answer("   "))
        self.assertIsNone(normalize_bridge_answer("{bridge}"))

    def test_merge_passages_keeps_priority_and_drops_duplicates(self):
        hop2 = [PASSAGES[2]]
        hop1 = [PASSAGES[0], PASSAGES[1]]
        original = [PASSAGES[0], PASSAGES[3]]
        merged = merge_passages(hop2, hop1, original)

        self.assertEqual(
            [p["title"] for p in merged],
            ["The Great American Bash", "Basham brothers", "WWE"],
        )
        self.assertEqual(len(merged), 3)


class TestRunBridge(unittest.TestCase):
    def setUp(self):
        self.q2_filled = Q2.replace("{bridge}", "Doug Basham")

    def test_happy_path_substitutes_hop1_answer(self):
        retriever = FakeRetriever(
            {
                Q1: [PASSAGES[0], PASSAGES[1]],
                self.q2_filled: [PASSAGES[2]],
                QUESTION: [PASSAGES[1]],
            }
        )
        reader = FakeReader({Q1: "Doug Basham", QUESTION: "The Great American Bash"})

        outcome = run_bridge(
            QUESTION,
            Q1,
            Q2,
            PASSAGES,
            retrieve_fn=retriever,
            read_fn=reader,
            k=5,
        )

        self.assertEqual(outcome.status, "ok")
        self.assertIsNone(outcome.reason)
        self.assertEqual(outcome.a1, "Doug Basham")
        self.assertEqual(outcome.q2_filled, self.q2_filled)
        self.assertNotIn("{bridge}", outcome.q2_filled)
        self.assertNotEqual(outcome.q2_filled, Q2)
        self.assertEqual(outcome.answer, "The Great American Bash")
        self.assertEqual(outcome.hop2_query, self.q2_filled)

        self.assertEqual(
            [query for query, _ in retriever.calls],
            [Q1, self.q2_filled, QUESTION],
        )
        final_question, final_passages, hints = reader.calls[-1]
        self.assertEqual(final_question, QUESTION)
        self.assertEqual(hints, [{"question": Q1, "answer": "Doug Basham"}])
        self.assertEqual(
            [p["title"] for p in final_passages],
            ["The Great American Bash", "Basham brothers", "WWE"],
        )

    def test_custom_top_k_is_forwarded(self):
        retriever = FakeRetriever(
            {Q1: [PASSAGES[0]], self.q2_filled: [], QUESTION: []}
        )
        reader = FakeReader({Q1: "Doug Basham", QUESTION: "answer"})
        run_bridge(
            QUESTION, Q1, Q2, PASSAGES, retrieve_fn=retriever, read_fn=reader, k=3
        )
        self.assertTrue(all(k == 3 for _, k in retriever.calls))

    def test_unusable_hop1_answer_falls_back_to_original_question(self):
        retriever = FakeRetriever({Q1: [PASSAGES[0]], QUESTION: [PASSAGES[1]]})
        reader = FakeReader({Q1: None, QUESTION: "baseline answer"})

        outcome = run_bridge(
            QUESTION, Q1, Q2, PASSAGES, retrieve_fn=retriever, read_fn=reader
        )

        self.assertEqual(outcome.status, "fallback")
        self.assertIn("hop1", outcome.reason or "")
        self.assertIsNone(outcome.q2_filled)
        self.assertEqual(outcome.answer, "baseline answer")
        self.assertEqual([query for query, _ in retriever.calls], [Q1, QUESTION])
        self.assertFalse(reader.calls[-1][2])

    def test_blank_hop1_answer_falls_back(self):
        retriever = FakeRetriever({Q1: [], QUESTION: []})
        reader = FakeReader({Q1: "   ", QUESTION: "baseline answer"})
        outcome = run_bridge(
            QUESTION, Q1, Q2, PASSAGES, retrieve_fn=retriever, read_fn=reader
        )
        self.assertEqual(outcome.status, "fallback")
        self.assertIsNone(outcome.a1)

    def test_placeholder_leaking_into_hop1_answer_falls_back(self):
        retriever = FakeRetriever({Q1: [], QUESTION: []})
        reader = FakeReader({Q1: "{bridge}", QUESTION: "baseline answer"})
        outcome = run_bridge(
            QUESTION, Q1, Q2, PASSAGES, retrieve_fn=retriever, read_fn=reader
        )
        self.assertEqual(outcome.status, "fallback")
        self.assertIsNone(outcome.q2_filled)

    def test_q2_without_placeholder_falls_back(self):
        retriever = FakeRetriever({Q1: [], QUESTION: []})
        reader = FakeReader({Q1: "Doug Basham", QUESTION: "baseline answer"})
        outcome = run_bridge(
            QUESTION,
            Q1,
            "Which program did he participate in?",
            PASSAGES,
            retrieve_fn=retriever,
            read_fn=reader,
        )
        self.assertEqual(outcome.status, "fallback")
        self.assertIn("placeholder", outcome.reason or "")

    def test_final_reader_failure_is_an_error(self):
        retriever = FakeRetriever({Q1: [], self.q2_filled: [], QUESTION: []})
        reader = FakeReader({Q1: "Doug Basham", QUESTION: None})
        outcome = run_bridge(
            QUESTION, Q1, Q2, PASSAGES, retrieve_fn=retriever, read_fn=reader
        )
        self.assertEqual(outcome.status, "error")
        self.assertIsNone(outcome.answer)
        self.assertIn("final reader", outcome.reason or "")


class TestTraceAndRunner(unittest.TestCase):
    def _make_outcome(self):
        retriever = FakeRetriever(
            {
                Q1: [PASSAGES[0]],
                Q2.replace("{bridge}", "Doug Basham"): [PASSAGES[2]],
                QUESTION: [PASSAGES[1]],
            }
        )
        reader = FakeReader({Q1: "Doug Basham", QUESTION: "The Great American Bash"})
        return run_bridge(
            QUESTION, Q1, Q2, PASSAGES, retrieve_fn=retriever, read_fn=reader
        )

    def test_apply_outcome_records_trace_fields(self):
        trace = empty_trace()
        apply_bridge_outcome(trace, self._make_outcome())

        self.assertEqual(trace["predicted_type"], "bridge")
        self.assertEqual(
            trace["subquestions"],
            [Q1, Q2.replace("{bridge}", "Doug Basham")],
        )
        self.assertEqual(trace["subanswers"], ["Doug Basham"])
        self.assertEqual(
            [step["stage"] for step in trace["retrievals"]],
            ["hop1", "hop2", "original"],
        )
        self.assertEqual(trace["retrievals"][1]["query"], Q2.replace("{bridge}", "Doug Basham"))
        self.assertEqual(trace["answer"], "The Great American Bash")
        self.assertEqual(trace["status"], "ok")
        self.assertIsNone(trace["reason"])

    def test_apply_fallback_outcome_keeps_reason(self):
        retriever = FakeRetriever({Q1: [], QUESTION: []})
        reader = FakeReader({Q1: None, QUESTION: "baseline answer"})
        outcome = run_bridge(
            QUESTION, Q1, Q2, PASSAGES, retrieve_fn=retriever, read_fn=reader
        )
        trace = empty_trace()
        apply_bridge_outcome(trace, outcome)

        self.assertEqual(trace["status"], "fallback")
        self.assertIn("hop1", trace["reason"] or "")
        self.assertEqual(trace["subquestions"], [Q1, Q2])
        self.assertEqual(
            [step["stage"] for step in trace["retrievals"]],
            ["hop1", "original"],
        )

    def test_runner_accepts_dataset_rows_with_extra_candidate_keys(self):
        row = {
            "id": "case-1",
            "question": QUESTION,
            "candidates": [
                {**passage, "sentences": ["ignored"]} for passage in PASSAGES
            ],
        }
        retriever = FakeRetriever(
            {
                Q1: [PASSAGES[0]],
                Q2.replace("{bridge}", "Doug Basham"): [PASSAGES[2]],
                QUESTION: [PASSAGES[1]],
            }
        )
        reader = FakeReader({Q1: "Doug Basham", QUESTION: "The Great American Bash"})
        trace = run_question(
            "case-1",
            "recreate",
            row,
            make_bridge_processor(Q1, Q2, retrieve_fn=retriever, read_fn=reader),
        )

        self.assertEqual(trace["status"], "ok")
        self.assertEqual(trace["answer"], "The Great American Bash")
        self.assertEqual(trace["predicted_type"], "bridge")

    def test_runner_preserves_fallback_status_and_reason(self):
        row = {
            "id": "case-3",
            "question": QUESTION,
            "candidates": PASSAGES,
        }
        retriever = FakeRetriever({Q1: [], QUESTION: []})
        reader = FakeReader({Q1: None, QUESTION: "baseline answer"})
        trace = run_question(
            "case-3",
            "recreate",
            row,
            make_bridge_processor(Q1, Q2, retrieve_fn=retriever, read_fn=reader),
        )

        self.assertEqual(trace["status"], "fallback")
        self.assertIn("hop1", trace["reason"] or "")
        self.assertEqual(trace["answer"], "baseline answer")
        self.assertEqual(trace["subquestions"], [Q1, Q2])
        self.assertEqual(
            [step["stage"] for step in trace["retrievals"]],
            ["hop1", "original"],
        )

    def test_runner_marks_processor_failure_as_error(self):
        row = {
            "id": "case-2",
            "question": QUESTION,
            "candidates": PASSAGES,
        }
        retriever = FakeRetriever({Q1: [], Q2.replace("{bridge}", "Doug Basham"): [], QUESTION: []})
        reader = FakeReader({Q1: "Doug Basham", QUESTION: None})
        trace = run_question(
            "case-2",
            "recreate",
            row,
            make_bridge_processor(Q1, Q2, retrieve_fn=retriever, read_fn=reader),
        )
        self.assertEqual(trace["status"], "error")
        self.assertIn("final reader", trace["reason"] or "")


if __name__ == "__main__":
    unittest.main()
