import unittest
from unittest.mock import Mock

from effichainqa.decomposer import Decomposer, DecompositionResult
from effichainqa.recreate import make_recreate_processor
from effichainqa.retriever import DEFAULT_TOP_K
from effichainqa.runner import run_question


class TestRecreate(unittest.TestCase):
    def setUp(self):
        self.question = "Which city hosted the event that Maya Rowan attended?"
        self.q1 = "Which event did Maya Rowan attend?"
        self.q2 = "Which city hosted {bridge}?"
        self.passages = [{"title": "Evidence", "text": "Maya attended the Winter Fair.", "score": 1.0}]
        self.item = {"id": "example", "question": self.question, "candidates": self.passages}
        self.classify = Mock(return_value="bridge")
        self.decompose = Mock()
        self.retrieve = Mock(return_value=self.passages)
        self.read = Mock(return_value="Northport")

    def run_recreate(self):
        return run_question(
            self.item["id"],
            "recreate",
            self.item,
            make_recreate_processor(
                classify=self.classify,
                decompose=self.decompose,
                retrieve=self.retrieve,
                read=self.read,
            ),
        )

    def test_bridge_uses_classified_type_and_fills_second_query(self):
        self.decompose.return_value = DecompositionResult(
            "ok", self.question, "bridge", (self.q1, self.q2), None, 1
        )
        self.read.side_effect = ["the Winter Fair", "Northport"]
        trace = self.run_recreate()

        self.classify.assert_called_once_with(self.question)
        self.decompose.assert_called_once_with(self.question, "bridge")
        self.assertEqual(trace["status"], "ok")
        self.assertEqual(trace["predicted_type"], "bridge")
        self.assertEqual(trace["subanswers"], ["the Winter Fair"])
        self.assertEqual(
            [step["query"] for step in trace["retrievals"]],
            [self.q1, "Which city hosted the Winter Fair?", self.question],
        )
        self.assertEqual(trace["answer"], "Northport")

    def test_comparison_reads_both_independent_questions(self):
        self.classify.return_value = "comparison"
        q1 = "When was the Winter Fair founded?"
        q2 = "When was the Spring Fair founded?"
        self.decompose.return_value = DecompositionResult(
            "ok", self.question, "comparison", (q1, q2), None, 1
        )
        self.read.side_effect = ["1900", "1925", "the Winter Fair"]
        trace = self.run_recreate()

        self.decompose.assert_called_once_with(self.question, "comparison")
        self.assertEqual(trace["status"], "ok")
        self.assertEqual(trace["predicted_type"], "comparison")
        self.assertEqual(trace["subanswers"], ["1900", "1925"])
        self.assertEqual([step["query"] for step in trace["retrievals"]], [q1, q2, self.question])
        self.assertEqual(
            self.read.call_args.args[2],
            [{"question": q1, "answer": "1900"}, {"question": q2, "answer": "1925"}],
        )

    def test_invalid_decomposition_retries_once_and_uses_original_question(self):
        generate = Mock(return_value="invalid")
        self.decompose.side_effect = Decomposer(generate).decompose_with_fallback

        for question_type in ("bridge", "comparison"):
            with self.subTest(question_type=question_type):
                self.classify.return_value = question_type
                generate.reset_mock()
                self.retrieve.reset_mock()
                self.read.reset_mock()
                trace = self.run_recreate()

                self.assertEqual(trace["status"], "fallback")
                self.assertEqual(trace["predicted_type"], question_type)
                self.assertEqual(trace["subquestions"], [self.question])
                self.assertEqual(trace["answer"], "Northport")
                self.assertIn("attempt 2", trace["reason"])
                self.assertEqual(generate.call_count, 2)
                self.retrieve.assert_called_once_with(self.question, self.passages, DEFAULT_TOP_K)
                self.read.assert_called_once_with(self.question, self.passages, [])

    def test_failed_fallback_keeps_the_decomposition_reason(self):
        self.decompose.return_value = DecompositionResult(
            "fallback", self.question, "bridge", (self.question,), "invalid model output", 2
        )
        self.read.return_value = None
        trace = self.run_recreate()

        self.assertEqual(trace["status"], "error")
        self.assertIn("invalid model output", trace["reason"])
        self.assertIn("no answer", trace["reason"])

    def test_gold_fields_are_rejected_before_routing(self):
        self.item.update(answer="Northport", type="bridge", supporting_facts=[])
        trace = self.run_recreate()

        self.assertEqual(trace["status"], "error")
        self.classify.assert_not_called()
        self.decompose.assert_not_called()
        self.retrieve.assert_not_called()
