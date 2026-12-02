import unittest
from unittest.mock import patch

from effichainqa.decomposer import decompose_with_fallback


class TestStructuredDecomposition(unittest.TestCase):
    def test_relative_birthplace_uses_the_discovered_person(self):
        with patch("effichainqa.decomposer._get_default_decomposer") as model:
            result = decompose_with_fallback(
                "Where was the athlete born who broke Helena Cole's mile record?", "bridge"
            )
        self.assertEqual(
            result.subquestions,
            ("Who broke Helena Cole's mile record?", "Where was {bridge} born?"),
        )
        self.assertTrue(result.ok)
        model.assert_not_called()

    def test_apposition_preserves_entities_and_the_shared_predicate(self):
        result = decompose_with_fallback(
            "Which museum, the City Gallery or Valley History Museum, is known for exhibiting ceramics?",
            "comparison",
        )
        self.assertEqual(result.subquestions, (
            "Is City Gallery known for exhibiting ceramics?",
            "Is Valley History Museum known for exhibiting ceramics?",
        ))

    def test_formation_order_compares_the_same_attribute_independently(self):
        result = decompose_with_fallback(
            "Which team was formed first, Elm City Hikers or Pondside Club?", "comparison"
        )
        self.assertEqual(
            result.subquestions,
            ("When was Elm City Hikers formed?", "When was Pondside Club formed?"),
        )

    def test_unsupported_form_still_uses_the_model(self):
        with patch("effichainqa.decomposer._get_default_decomposer") as model:
            question = "Which country is the capital where Helena Cole worked in?"
            result = decompose_with_fallback(question, "bridge")
        model.return_value.decompose_with_fallback.assert_called_once_with(question, "bridge")
        self.assertIs(result, model.return_value.decompose_with_fallback.return_value)
