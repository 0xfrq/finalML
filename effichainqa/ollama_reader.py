"""An opt-in evidence reader backed by a local Ollama model."""

import re
from functools import partial

from .comparison import DecomposeWithFallback
from .contracts import Hint, Passage
from .decomposer import Decomposer, DecomposerConfig, decompose_with_fallback
from .ollama_decomposer import OllamaGenerator

CONTEXT_TOKENS = 3072
MAX_EVIDENCE_CHARS = 5200
MAX_PASSAGE_CHARS = 1040
MAX_HOP_EVIDENCE_CHARS = 1400
MAX_ANSWER_TOKENS = 32
DECOMPOSITION_SCHEMA = {
    "type": "object",
    "properties": {"q1": {"type": "string"}, "q2": {"type": "string"}},
    "required": ["q1", "q2"],
    "additionalProperties": False,
}

READER_INSTRUCTIONS = (
    "Answer the English question with the shortest precise answer. Use the evidence passages "
    "and join facts across them when necessary. The passages may include distractors. "
    "Intermediate answers, if present, are tentative clues; verify them against the passages. "
    "For a yes/no question answer only yes or no. For a question with named choices, return "
    "the name as it appears in the question. Use the most specific supported name, date, place, "
    "number, or phrase. If evidence is incomplete, give the most likely answer. Output the answer "
    "alone, with no explanation, label, citation, or Markdown."
)


def _bounded_evidence(passages: list[Passage], limit_chars: int = MAX_EVIDENCE_CHARS) -> str:
    evidence = []
    remaining = limit_chars
    for passage in passages:
        title = " ".join(passage["title"].split())
        text = " ".join(passage["text"].split())
        if not text:
            continue
        prefix = f"[{title}] "
        limit = min(MAX_PASSAGE_CHARS, remaining - len(prefix) - 1)
        if limit <= 0:
            break
        excerpt = text[:limit]
        if len(text) > limit and " " in excerpt:
            excerpt = excerpt.rsplit(" ", 1)[0]
        evidence.append(prefix + excerpt)
        remaining -= len(evidence[-1]) + 1
    return "\n".join(evidence)


def _clean_answer(text: str) -> str | None:
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if first.lower().startswith("answer:"):
        first = first[len("answer:"):].strip()
    cleaned = first.strip('`*"').strip()
    return cleaned or None


def _words(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def _supported(answer: str, evidence: str) -> bool:
    words = _words(answer)
    if not words or words in {"yes", "no", "none", "unknown"} or len(words.split()) > 16:
        return False
    return f" {words} " in f" {_words(evidence)} "


def select_answer(
    direct: str | None, multihop: str | None, original: str, additional: str
) -> tuple[str | None, str]:
    if direct is None:
        return multihop, "hop_only"
    if multihop is None:
        return direct, "original_only"
    if _words(direct) == _words(multihop):
        return multihop, "agreement"
    if _supported(multihop, additional) and not _supported(direct, original):
        return multihop, "hop_supported"
    return direct, "original_selected"


class OllamaReader:
    def __init__(self, model: str, *, select_with_evidence: bool = False) -> None:
        self.generate = OllamaGenerator(
            model, max_new_tokens=MAX_ANSWER_TOKENS, context_tokens=CONTEXT_TOKENS
        )
        self.select_with_evidence = select_with_evidence
        self.last_selection: dict[str, str | None] | None = None

    def __call__(
        self, question: str, passages: list[Passage], hints: list[Hint] | None = None
    ) -> str | None:
        return self._read(question, _bounded_evidence(passages), hints)

    def read_final(
        self, question: str, merged: list[Passage], hints: list[Hint], original: list[Passage]
    ) -> str | None:
        original_keys = {(p["title"], p["text"]) for p in original}
        additional = [p for p in merged if (p["title"], p["text"]) not in original_keys]
        original_evidence = _bounded_evidence(original)
        hop_evidence = _bounded_evidence(additional, MAX_HOP_EVIDENCE_CHARS)
        evidence = original_evidence
        if hop_evidence:
            evidence += f"\n\nAdditional passages from the subquestions:\n{hop_evidence}"
        multihop = self._read(question, evidence, hints)
        if not self.select_with_evidence:
            return multihop
        direct = self._read(question, original_evidence, None)
        answer, decision = select_answer(direct, multihop, original_evidence, hop_evidence)
        self.last_selection = {
            "decision": decision, "original_answer": direct, "multihop_answer": multihop,
        }
        return answer

    def _read(self, question: str, evidence: str, hints: list[Hint] | None) -> str | None:
        if not question.strip() or not evidence:
            return None
        clue_text = "\n".join(
            f"{hint['question']} -> {hint['answer']}" for hint in (hints or [])
        )
        prompt = f"Passages:\n{evidence}\n\nQuestion: {question}"
        if clue_text:
            prompt += (
                f"\n\nTentative intermediate answers:\n{clue_text}\n\n"
                "Check the exact wording of the original question. Use the additional material "
                "only when it helps answer that question. If the first passages suffice, use those. "
                "Return the answer to the original question alone."
            )
        messages = [
            {"role": "system", "content": READER_INSTRUCTIONS},
            {"role": "user", "content": prompt},
        ]
        return _clean_answer(self.generate(messages))


def make_ollama_decomposer(model: str) -> DecomposeWithFallback:
    config = DecomposerConfig.load()
    generate = OllamaGenerator(
        model,
        max_new_tokens=config.max_new_tokens,
        context_tokens=CONTEXT_TOKENS,
        response_schema=DECOMPOSITION_SCHEMA,
    )

    def generate_pair(messages: list[dict[str, str]]) -> str:
        instructions = "Return a JSON object with string fields q1 and q2 for the two subquestions."
        messages = [*messages[:-1], {**messages[-1], "content": messages[-1]["content"] + "\n" + instructions}]
        return generate(messages)

    return partial(
        decompose_with_fallback, fallback_decomposer=Decomposer(generate_pair, config)
    )
