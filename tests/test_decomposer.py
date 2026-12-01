import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from effichainqa.contracts import DecompositionError
from effichainqa.decomposer import (
    Decomposer,
    DecomposerConfig,
    apply_decomposition_result,
    build_messages,
    build_repair_messages,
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


class SequenceGenerator:
    def __init__(self, replies: list[str | Exception]) -> None:
        self.replies = list(replies)
        self.calls = 0
        self.history: list[list[dict[str, str]]] = []

    def __call__(self, messages: list[dict[str, str]]) -> str:
        self.calls += 1
        self.history.append(messages)
        if not self.replies:
            raise AssertionError("generator ran out of replies")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


VALID_BRIDGE = (
    '{"q1": "Who represents Congleton in the House of Commons?", '
    '"q2": "What party does {bridge} belong to?"}'
)
INVALID_BRIDGE = (
    '{"q1": "Who represents Congleton in the House of Commons?", '
    '"q2": "What party does Fiona Bruce belong to?"}'
)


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
        self.assertEqual(metadata["repair_prompt_version"], "v1")
        self.assertEqual(metadata["dtype"], "auto")

    def test_decomposer_metadata_helper(self):
        metadata = decomposer_metadata()
        self.assertEqual(metadata["model_id"], "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(metadata["prompt_version"]["bridge"], "v1")

    def test_build_messages_rejects_empty_question(self):
        with self.assertRaises(DecompositionError):
            build_messages("   ", "bridge", self.config)

    def test_valid_result_has_ok_status_and_one_attempt(self):
        generator = SequenceGenerator([VALID_BRIDGE])
        result = Decomposer(generator, self.config).decompose_with_fallback(
            "What party does the House of Commons representative for "
            "Congleton belong to?",
            "bridge",
        )

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.attempts, 1)
        self.assertEqual(result.q1, "Who represents Congleton in the House of Commons?")
        self.assertEqual(result.q2, "What party does {bridge} belong to?")
        self.assertIsNone(result.reason)
        self.assertEqual(generator.calls, 1)

    def test_retry_recovers_after_invalid_output(self):
        generator = SequenceGenerator([INVALID_BRIDGE, VALID_BRIDGE])
        result = Decomposer(generator, self.config).decompose_with_fallback(
            "What party does the House of Commons representative for "
            "Congleton belong to?",
            "bridge",
        )

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.attempts, 2)
        self.assertEqual(generator.calls, 2)
        self.assertIn("{bridge}", result.first_error or "")
        self.assertEqual(len(generator.history[1]), 4)
        repair_message = generator.history[1][-1]["content"]
        self.assertIn("previous answer was invalid", repair_message.lower())
        self.assertIn("placeholder", repair_message)
        self.assertIn("Fiona Bruce", repair_message)

    def test_retry_exhausted_returns_fallback(self):
        generator = SequenceGenerator([INVALID_BRIDGE, INVALID_BRIDGE])
        question = (
            "What party does the House of Commons representative for "
            "Congleton belong to?"
        )
        result = Decomposer(generator, self.config).decompose_with_fallback(
            question, "bridge"
        )

        self.assertEqual(result.status, "fallback")
        self.assertEqual(result.attempts, 2)
        self.assertEqual(result.subquestions, (question,))
        self.assertIsNotNone(result.reason)
        self.assertIn("attempt 1", result.reason or "")
        self.assertIn("attempt 2", result.reason or "")
        self.assertEqual(generator.calls, 2)

    def test_generation_error_returns_fallback_without_retry(self):
        generator = SequenceGenerator([RuntimeError("model unavailable")])
        question = "Who represents Congleton?"
        result = Decomposer(generator, self.config).decompose_with_fallback(
            question, "bridge"
        )

        self.assertEqual(result.status, "fallback")
        self.assertEqual(result.attempts, 1)
        self.assertEqual(result.subquestions, (question,))
        self.assertIn("model unavailable", result.reason or "")
        self.assertEqual(generator.calls, 1)

    def test_apply_decomposition_result_to_trace(self):
        trace = {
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
        result = Decomposer(
            SequenceGenerator([VALID_BRIDGE]), self.config
        ).decompose_with_fallback(
            "What party does the House of Commons representative for "
            "Congleton belong to?",
            "bridge",
        )
        apply_decomposition_result(trace, result)
        self.assertEqual(trace["status"], "ok")
        self.assertEqual(trace["predicted_type"], "bridge")
        self.assertEqual(trace["subquestions"], [result.q1, result.q2])
        self.assertIsNone(trace["reason"])

        fallback = Decomposer(
            SequenceGenerator([INVALID_BRIDGE, INVALID_BRIDGE]), self.config
        ).decompose_with_fallback("Who represents Congleton?", "bridge")
        apply_decomposition_result(trace, fallback)
        self.assertEqual(trace["status"], "fallback")
        self.assertEqual(trace["subquestions"], ["Who represents Congleton?"])
        self.assertIn("attempt 1", trace["reason"] or "")

    def test_comparison_result_can_be_forwarded(self):
        generator = SequenceGenerator([
            json.dumps(
                {
                    "q1": "What occupations does Maher Sabry have?",
                    "q2": "What occupations does Til Schweiger have?",
                }
            )
        ])
        result = Decomposer(generator, self.config).decompose_with_fallback(
            "What occupations are shared by Maher Sabry and Til Schweiger?",
            "comparison",
        )
        self.assertEqual(result.status, "ok")
        self.assertEqual(
            result.subquestions,
            (
                "What occupations does Maher Sabry have?",
                "What occupations does Til Schweiger have?",
            ),
        )
        self.assertNotIn("{bridge}", " ".join(result.subquestions))

    def test_comparison_retry_exhausted_returns_fallback(self):
        invalid = (
            '{"q1": "What is {bridge}?", '
            '"q2": "What is the same attribute of {bridge}?"}'
        )
        generator = SequenceGenerator([invalid, invalid])
        question = "What occupations are shared by A and B?"
        result = Decomposer(generator, self.config).decompose_with_fallback(
            question, "comparison"
        )
        self.assertEqual(result.status, "fallback")
        self.assertEqual(result.subquestions, (question,))
        self.assertIn("attempt 2", result.reason or "")

    def test_comparison_trace_records_ok(self):
        trace = {
            "id": "y",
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
        result = Decomposer(
            SequenceGenerator([
                '{"q1": "What is the nationality of X?", '
                '"q2": "What is the nationality of Y?"}'
            ]),
            self.config,
        ).decompose_with_fallback(
            "Are X and Y of the same nationality?", "comparison"
        )
        apply_decomposition_result(trace, result)
        self.assertEqual(trace["status"], "ok")
        self.assertEqual(trace["predicted_type"], "comparison")
        self.assertEqual(
            trace["subquestions"],
            ["What is the nationality of X?", "What is the nationality of Y?"],
        )
        self.assertIsNone(trace["reason"])

    def test_comparison_question_marks_are_normalized(self):
        q1, q2 = parse_decomposition(
            '{"q1": "What is the nationality of X", '
            '"q2": "What is the nationality of Y"}',
            "comparison",
        )
        self.assertTrue(q1.endswith("?"))
        self.assertTrue(q2.endswith("?"))

    def test_comparison_rejects_overlapping_questions(self):
        with self.assertRaises(DecompositionError):
            parse_decomposition(
                '{"q1": "What is X?", "q2": "What is X? And what is Y?"}',
                "comparison",
            )

    def test_bridge_rejects_statement_q2(self):
        with self.assertRaises(DecompositionError):
            parse_decomposition(
                '{"q1": "Who was Jakob Lukas Schabelitz associated with?", '
                '"q2": "{bridge} was an associate of a German philosopher."}',
                "bridge",
            )

    def test_bridge_accepts_wh_q2(self):
        q1, q2 = parse_decomposition(
            '{"q1": "Who was Jakob Lukas Schabelitz associated with?", '
            '"q2": "Which German philosopher was {bridge} associated with?"}',
            "bridge",
        )
        self.assertEqual(
            q1, "Who was Jakob Lukas Schabelitz associated with?"
        )
        self.assertEqual(
            q2, "Which German philosopher was {bridge} associated with?"
        )

    def test_comparison_rejects_repeated_entity_pair(self):
        question = "Which band was formed first, Circus Diablo or Magic Dirt?"
        with self.assertRaises(DecompositionError):
            parse_decomposition(
                '{"q1": "Which band was formed earlier, Circus Diablo or '
                'Magic Dirt?", "q2": "Which band was formed later, Circus '
                'Diablo or Magic Dirt?"}',
                "comparison",
                question,
            )

    def test_comparison_rejects_missing_entity(self):
        question = (
            "Which cocktail's name describes how the drink looks, "
            "Blue Hawaii or Baby Guinness?"
        )
        with self.assertRaises(DecompositionError):
            parse_decomposition(
                '{"q1": "What is the name of the cocktail that describes how '
                'it looks?", "q2": "What is the name of the cocktail that '
                'describes how it tastes?"}',
                "comparison",
                question,
            )

    def test_comparison_accepts_distinct_entities(self):
        question = "Which author lived longer, Nelson Algren or Nathanael West?"
        q1, q2 = parse_decomposition(
            '{"q1": "How long did Nelson Algren live?", '
            '"q2": "How long did Nathanael West live?"}',
            "comparison",
            question,
        )
        self.assertEqual(q1, "How long did Nelson Algren live?")
        self.assertEqual(q2, "How long did Nathanael West live?")

    def test_comparison_accepts_yes_no_question_with_mark(self):
        q1, q2 = parse_decomposition(
            '{"q1": "Is X American?", "q2": "Is Y American?"}',
            "comparison",
            "Are X and Y of the same nationality?",
        )
        self.assertEqual((q1, q2), ("Is X American?", "Is Y American?"))

    def test_output_repeating_original_question_is_rejected(self):
        question = (
            "What party does the House of Commons representative for "
            "Congleton belong to?"
        )
        with self.assertRaises(DecompositionError):
            parse_decomposition(
                '{"q1": "'
                + question
                + '", "q2": "What party does {bridge} belong to?"}',
                "bridge",
                question,
            )

    def test_bridge_placeholder_only_is_rejected(self):
        with self.assertRaises(DecompositionError):
            parse_decomposition(
                '{"q1": "Who represents Congleton?", "q2": "{bridge}?"}',
                "bridge",
            )

    def test_repair_messages_include_reason_and_previous_output(self):
        messages = build_repair_messages(
            "Who represents Congleton?",
            "bridge",
            INVALID_BRIDGE,
            "q2 must contain the {bridge} placeholder exactly once",
            self.config,
        )
        self.assertEqual(messages[-2]["role"], "assistant")
        self.assertIn("Fiona Bruce", messages[-2]["content"])
        self.assertEqual(messages[-1]["role"], "user")
        self.assertIn("placeholder", messages[-1]["content"])
        self.assertIn("{bridge}", messages[-1]["content"])


if __name__ == "__main__":
    unittest.main()
