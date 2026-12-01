import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from effichainqa.contracts import DecompositionError
from effichainqa.decomposer import (
    Decomposer,
    DecomposerConfig,
    build_messages,
    decomposer_metadata,
    parse_decomposition,
)


class FakeGenerator:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.messages: list[dict[str, str]] | None = None

    def __call__(self, messages: list[dict[str, str]]) -> str:
        self.messages = messages
        return self.reply


class TestDecomposer(unittest.TestCase):
    def setUp(self) -> None:
        self.config = DecomposerConfig.load()

    def test_bridge_json_with_code_fence(self):
        generator = FakeGenerator(
            '```json\n{"q1": "Who represents Congleton in the House of Commons?", '
            '"q2": "What party does {bridge} belong to?"}\n```'
        )
        q1, q2 = Decomposer(generator, self.config)(
            "What party does the House of Commons representative for "
            "Congleton belong to?",
            "bridge",
        )

        self.assertEqual(q1, "Who represents Congleton in the House of Commons?")
        self.assertEqual(q2, "What party does {bridge} belong to?")
        self.assertEqual(q2.count("{bridge}"), 1)
        self.assertIsNotNone(generator.messages)
        self.assertIn("intermediate entity", generator.messages[1]["content"])
        self.assertIn("{bridge}", generator.messages[1]["content"])
        self.assertIn("Q1:", generator.messages[1]["content"])

    def test_comparison_json(self):
        generator = FakeGenerator(
            json.dumps(
                {
                    "q1": "What occupations does Maher Sabry have?",
                    "q2": "What occupations does Til Schweiger have?",
                }
            )
        )
        q1, q2 = Decomposer(generator, self.config)(
            "What occupations are shared by Maher Sabry and Til Schweiger?",
            "comparison",
        )

        self.assertEqual(q1, "What occupations does Maher Sabry have?")
        self.assertEqual(q2, "What occupations does Til Schweiger have?")
        self.assertNotIn("{bridge}", q1 + q2)
        self.assertIsNotNone(generator.messages)
        self.assertIn("same attribute", generator.messages[1]["content"])
        self.assertNotIn("{bridge}", generator.messages[1]["content"])

    def test_labelled_fallback(self):
        q1, q2 = parse_decomposition(
            "Q1: Where was Maya Rowan born?\n"
            "Q2: What country is {bridge} in?",
            "bridge",
        )
        self.assertEqual(q1, "Where was Maya Rowan born?")
        self.assertEqual(q2, "What country is {bridge} in?")

    def test_uppercase_json_keys_and_separators(self):
        q1, q2 = parse_decomposition(
            '{"Q1": "Where was Maya Rowan born?", '
            '"Q2": "What country is {bridge} in?"}',
            "bridge",
        )
        self.assertEqual(q1, "Where was Maya Rowan born?")
        self.assertEqual(q2, "What country is {bridge} in?")

        q1, q2 = parse_decomposition(
            "Q1. Where was Maya Rowan born?\nQ2. What country is {bridge} in?",
            "bridge",
        )
        self.assertEqual(q1, "Where was Maya Rowan born?")
        self.assertEqual(q2, "What country is {bridge} in?")

    def test_malformed_output_is_rejected(self):
        with self.assertRaises(DecompositionError):
            parse_decomposition("I cannot decompose this question.", "bridge")

    def test_bridge_requires_placeholder(self):
        with self.assertRaises(DecompositionError):
            parse_decomposition(
                '{"q1": "Who represents Congleton?", '
                '"q2": "What party does Fiona Bruce belong to?"}',
                "bridge",
            )

    def test_bridge_rejects_placeholder_in_q1(self):
        with self.assertRaises(DecompositionError):
            parse_decomposition(
                '{"q1": "Who is {bridge}?", '
                '"q2": "What party does {bridge} belong to?"}',
                "bridge",
            )

    def test_bridge_requires_exactly_one_placeholder(self):
        with self.assertRaises(DecompositionError):
            parse_decomposition(
                '{"q1": "Who represents Congleton?", '
                '"q2": "What party does {bridge} and {bridge} belong to?"}',
                "bridge",
            )

    def test_placeholder_spellings_are_normalized(self):
        q1, q2 = parse_decomposition(
            '{"q1": "Who represents Congleton?", '
            '"q2": "What party does [BRIDGE] belong to?"}',
            "bridge",
        )
        self.assertEqual(q1, "Who represents Congleton?")
        self.assertEqual(q2, "What party does {bridge} belong to?")

    def test_generator_errors_become_decomposition_errors(self):
        def broken_generator(messages: list[dict[str, str]]) -> str:
            raise RuntimeError("model unavailable")

        with self.assertRaises(DecompositionError):
            Decomposer(broken_generator, self.config)(
                "Who represents Congleton?", "bridge"
            )

    def test_comparison_rejects_placeholder(self):
        with self.assertRaises(DecompositionError):
            parse_decomposition(
                '{"q1": "What is {bridge}?", "q2": "What is Ed Wood?"}',
                "comparison",
            )

    def test_empty_and_duplicate_questions_are_rejected(self):
        with self.assertRaises(DecompositionError):
            parse_decomposition(
                '{"q1": "", "q2": "What party does {bridge} belong to?"}',
                "bridge",
            )
        with self.assertRaises(DecompositionError):
            parse_decomposition(
                '{"q1": "What is X?", "q2": "What is X?"}',
                "comparison",
            )

    def test_invalid_type_is_rejected(self):
        with self.assertRaises(DecompositionError):
            parse_decomposition('{"q1": "A?", "q2": "B?"}', "other")

    def test_metadata_contains_model_and_prompt_versions(self):
        metadata = self.config.metadata()
        self.assertEqual(metadata["model_id"], "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(
            metadata["model_revision"],
            "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        )
        self.assertEqual(metadata["prompt_version"]["bridge"], "v1")
        self.assertEqual(metadata["prompt_version"]["comparison"], "v1")
        self.assertEqual(metadata["dtype"], "auto")

    def test_decomposer_metadata_helper(self):
        metadata = decomposer_metadata()
        self.assertEqual(metadata["model_id"], "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(metadata["prompt_version"]["bridge"], "v1")

    def test_build_messages_rejects_empty_question(self):
        with self.assertRaises(DecompositionError):
            build_messages("   ", "bridge", self.config)


if __name__ == "__main__":
    unittest.main()
