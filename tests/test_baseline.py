import unittest
from unittest.mock import Mock

from effichainqa.baseline import make_baseline_processor
from effichainqa.retriever import DEFAULT_TOP_K
from effichainqa.runner import run_question


class TestBaseline(unittest.TestCase):
    def setUp(self):
        self.question = "Where was Maya Rowan born?"
        self.candidates = [
            {"title": "Maya Rowan", "text": "Maya Rowan was born in Northport.", "score": None},
            {"title": "Other", "text": "An unrelated passage.", "score": None},
        ]
        self.item = {"id": "item-01", "question": self.question, "candidates": self.candidates}
        self.evidence = [{**self.candidates[0], "score": 1.0}]
        self.retrieve = Mock(return_value=self.evidence)
        self.read = Mock(return_value="Northport")
        self.process = make_baseline_processor(retrieve=self.retrieve, read=self.read)

    def test_uses_original_question_once_with_shared_top_k(self):
        trace = run_question("item-01", "baseline", self.item, self.process)

        self.retrieve.assert_called_once_with(self.question, self.candidates, DEFAULT_TOP_K)
        self.read.assert_called_once_with(self.question, self.evidence, [])
        self.assertEqual(trace["answer"], "Northport")
        self.assertEqual(trace["status"], "ok")
        self.assertIsNone(trace["predicted_type"])
        self.assertEqual(trace["subquestions"], [])
        self.assertEqual(trace["subanswers"], [])
        self.assertEqual(
            trace["retrievals"],
            [{"stage": "original", "query": self.question, "titles": ["Maya Rowan"]}],
        )

    def test_empty_retrieval_is_recorded_without_calling_reader(self):
        self.retrieve.return_value = []
        trace = run_question("item-01", "baseline", self.item, self.process)

        self.read.assert_not_called()
        self.assertIsNone(trace["answer"])
        self.assertEqual(trace["status"], "error")
        self.assertIn("no evidence", trace["reason"])
        self.assertEqual(trace["retrievals"][0]["titles"], [])

    def test_empty_answer_preserves_evidence_and_records_failure(self):
        self.read.return_value = None
        trace = run_question("item-01", "baseline", self.item, self.process)

        self.assertIsNone(trace["answer"])
        self.assertEqual(trace["status"], "error")
        self.assertIn("no answer", trace["reason"])
        self.assertEqual(trace["retrievals"][0]["titles"], ["Maya Rowan"])
