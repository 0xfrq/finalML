import unittest
from unittest.mock import Mock

from effichainqa.ollama_reader import MAX_EVIDENCE_CHARS, OllamaReader, _bounded_evidence, select_answer


class OllamaReaderTest(unittest.TestCase):
    def test_final_reader_receives_evidence_and_tentative_hint(self):
        reader = OllamaReader("test-model")
        reader.generate = Mock(return_value='Answer: **Northport**\n')

        answer = reader(
            "Where is Rowan from?",
            [{"title": "Rowan", "text": "Rowan was born in Northport.", "score": None}],
            [{"question": "Where was Rowan born?", "answer": "Northport"}],
        )

        self.assertEqual(answer, "Northport")
        system, user = reader.generate.call_args.args[0]
        self.assertIn("verify them against the passages", system["content"])
        self.assertIn("[Rowan] Rowan was born in Northport.", user["content"])
        self.assertIn("Where was Rowan born? -> Northport", user["content"])

    def test_empty_evidence_skips_generation(self):
        reader = OllamaReader("test-model")
        reader.generate = Mock()

        self.assertIsNone(reader("Where is Rowan from?", []))
        reader.generate.assert_not_called()

    def test_final_reader_preserves_original_evidence_before_new_hop_passages(self):
        reader = OllamaReader("test-model")
        reader.generate = Mock(return_value="Northport")
        original = {"title": "Rowan", "text": "Rowan was born in Northport.", "score": 0.1}
        hop = {"title": "Northport", "text": "Northport is a city.", "score": 0.2}

        answer = reader.read_final(
            "Where is Rowan from?",
            [hop, {**original, "score": 0.5}],
            [{"question": "Where was Rowan born?", "answer": "Northport"}],
            [original],
        )

        self.assertEqual(answer, "Northport")
        prompt = reader.generate.call_args.args[0][1]["content"]
        self.assertEqual(prompt.count("[Rowan]"), 1)
        self.assertLess(prompt.index("[Rowan]"), prompt.index("[Northport]"))

    def test_evidence_respects_shared_limit(self):
        passages = [
            {"title": f"Title {i}", "text": "word " * 1000, "score": None}
            for i in range(10)
        ]
        result = _bounded_evidence(passages)

        self.assertLessEqual(len(result), MAX_EVIDENCE_CHARS)
        self.assertTrue(result.startswith("[Title 0] word"))
        self.assertNotIn("[Title 9]", result)

    def test_evidence_selector_keeps_a_supported_original_answer(self):
        self.assertEqual(
            select_answer("Northport", "Westport", "Rowan was born in Northport.", "Westport exists."),
            ("Northport", "original_selected"),
        )

    def test_evidence_selector_can_use_new_hop_evidence(self):
        self.assertEqual(
            select_answer("Unknown", "Northport", "Rowan was a sailor.", "Rowan lived in Northport."),
            ("Northport", "hop_supported"),
        )
