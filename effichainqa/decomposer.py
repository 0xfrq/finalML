from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .contracts import (
    DecompositionError,
    DecompositionStatus,
    QuestionType,
    TraceRecord,
)
from .structured_decomposition import propose

CONFIG_PATH = Path(__file__).with_name("decomposer_config.json")
PROMPT_DIR = Path(__file__).with_name("prompts")
SYSTEM_PROMPT = (
    "You are a precise question decomposer. Follow the requested output format "
    "exactly. Do not add explanations."
)
BRIDGE_PLACEHOLDER = "{bridge}"
_PLACEHOLDER_VARIANTS = re.compile(r"\{\s*bridge\s*\}|\[\s*bridge\s*\]|<\s*bridge\s*>", re.IGNORECASE)
VALID_TYPES = ("bridge", "comparison")
MAX_ATTEMPTS = 2
MAX_QUESTION_CHARS = 400
WH_WORDS = frozenset(
    {"who", "whom", "whose", "what", "which", "where", "when", "why", "how"}
)
AUX_WORDS = frozenset(
    {
        "am", "is", "are", "was", "were", "be", "been", "being",
        "do", "does", "did", "have", "has", "had",
        "can", "could", "will", "would", "shall", "should",
        "may", "might", "must",
    }
)
# Capitalised words that are too common to identify a comparison entity.
ENTITY_STOPWORDS = WH_WORDS | AUX_WORDS | frozenset(
    {
        "the", "a", "an", "and", "or", "of", "in", "on", "at", "to", "for",
        "from", "by", "with", "as", "that", "this", "these", "those", "it",
        "its", "he", "she", "they", "we", "you", "i", "his", "her", "their",
        "mr", "mrs", "ms", "dr", "sir", "lady", "king", "queen", "president",
        "american", "british", "english", "french", "german", "chinese",
        "japanese", "indian", "national", "united",
    }
)
FORMAT_HINTS = {
    "bridge": (
        "Required bridge format:\n"
        "Q1: <wh-question without {bridge}>\n"
        "Q2: <wh-question with the literal token {bridge} exactly once>\n"
        "Both lines must start with Who/What/Which/Where/When/Why/How and "
        "end with '?'."
    ),
    "comparison": (
        "Required comparison format:\n"
        "Q1: <wh-question about the first entity>\n"
        "Q2: <wh-question about the second entity>\n"
        "Both questions must be independent, name their entity, not mention "
        "the other entity, and not use {bridge}."
    ),
}


class Generator(Protocol):
    def __call__(self, messages: list[dict[str, str]]) -> str: ...


@dataclass(frozen=True)
class DecomposerConfig:
    model_id: str
    model_revision: str
    prompt_version: dict[str, str]
    max_new_tokens: int = 128
    do_sample: bool = False
    device: str = "cpu"
    dtype: str = "auto"
    repair_prompt_version: str = "v1"

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> "DecomposerConfig":
        data = json.loads(path.read_text(encoding="utf-8"))
        prompt_version = data.get("prompt_version")
        if not isinstance(prompt_version, dict):
            raise ValueError(f"{path}: prompt_version must be an object")
        for question_type in VALID_TYPES:
            version = prompt_version.get(question_type)
            if not isinstance(version, str) or not version.strip():
                raise ValueError(f"{path}: prompt_version.{question_type} is required")
        repair_version = data.get("repair_prompt_version", "v1")
        if not isinstance(repair_version, str) or not repair_version.strip():
            raise ValueError(f"{path}: repair_prompt_version must be a string")
        return cls(
            model_id=str(data["model_id"]),
            model_revision=str(data["model_revision"]),
            prompt_version=dict(prompt_version),
            max_new_tokens=int(data.get("max_new_tokens", 128)),
            do_sample=bool(data.get("do_sample", False)),
            device=str(os.getenv("DECOMPOSER_DEVICE", "").strip() or data.get("device", "cpu")),
            dtype=str(data.get("dtype", "auto")),
            repair_prompt_version=repair_version,
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "prompt_version": dict(self.prompt_version),
            "repair_prompt_version": self.repair_prompt_version,
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "device": self.device,
            "dtype": self.dtype,
        }


def _require_type(question_type: str) -> None:
    if question_type not in VALID_TYPES:
        raise DecompositionError(
            f"unsupported question type {question_type!r}; expected one of {VALID_TYPES}"
        )


def build_messages(
    question: str,
    question_type: QuestionType,
    config: DecomposerConfig | None = None,
) -> list[dict[str, str]]:
    """Build the chat messages for one decomposition request."""
    _require_type(question_type)
    if not isinstance(question, str) or not question.strip():
        raise DecompositionError("question must be a non-empty string")

    config = config or DecomposerConfig.load()
    version = config.prompt_version[question_type]
    prompt_path = PROMPT_DIR / f"decompose_{question_type}.{version}.txt"
    template = prompt_path.read_text(encoding="utf-8")
    if "{question}" not in template:
        raise DecompositionError(f"{prompt_path}: missing {{question}} placeholder")

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": template.replace("{question}", question.strip()),
        },
    ]


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    candidates = [raw.strip()]
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        candidates.append(raw[start : end + 1])

    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(value, dict):
            return value
    return None


def _extract_labelled_questions(raw: str) -> tuple[Any, Any] | None:
    q1_match = re.search(
        r"\bQ1\s*[:：.\-]\s*(.*?)(?=\n\s*Q2\s*[:：.\-]|\Z)",
        raw,
        flags=re.IGNORECASE | re.DOTALL,
    )
    q2_match = re.search(
        r"\bQ2\s*[:：.\-]\s*(.*)",
        raw,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if q1_match is None or q2_match is None:
        return None
    return q1_match.group(1), q2_match.group(1)


def _field(payload: dict[str, Any], *names: str) -> Any:
    lowered = {str(key).strip().lower(): value for key, value in payload.items()}
    for name in names:
        if name in lowered:
            return lowered[name]
    return None


def _clean_question(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise DecompositionError(f"{name} must be a string")
    question = " ".join(value.split()).strip()
    if not question:
        raise DecompositionError(f"{name} must not be empty")
    if len(question) > MAX_QUESTION_CHARS:
        raise DecompositionError(
            f"{name} is longer than {MAX_QUESTION_CHARS} characters"
        )
    if (
        len(question) >= 2
        and question[0] == question[-1]
        and question[0] in "\"'"
    ):
        question = question[1:-1].strip()
        if not question:
            raise DecompositionError(f"{name} must not be empty")
    if not question.endswith("?"):
        question = question.rstrip(" .;:") + "?"
    return question


def _normalize_placeholder(question: str) -> str:
    """Accept common placeholder spellings but always emit ``{bridge}``."""
    return _PLACEHOLDER_VARIANTS.sub(BRIDGE_PLACEHOLDER, question)


_CAPITALISED_PHRASE = re.compile(
    r"[A-Z][A-Za-z0-9'’.-]*(?:\s+[A-Z][A-Za-z0-9'’.-]*)*"
)


def _entity_tokens(text: str) -> set[str]:
    """Return lowercase tokens from capitalised phrases in ``text``.

    This is deliberately a heuristic: it finds the names that the model must
    carry over from the original comparison question. Lowercase-only questions
    simply produce an empty set and skip the entity check.
    """
    tokens: set[str] = set()
    for phrase in _CAPITALISED_PHRASE.findall(text):
        for token in re.findall(r"[a-z0-9]+", phrase.casefold()):
            if len(token) >= 2 and token not in ENTITY_STOPWORDS:
                tokens.add(token)
    return tokens


def _first_word_after_placeholder(text: str) -> str:
    remainder = _PLACEHOLDER_VARIANTS.sub(" ", text).strip().lstrip("\"'“‘")
    match = re.match(r"([A-Za-z]+)", remainder)
    return match.group(1).casefold() if match else ""


def _ends_with_question_mark(value: object) -> bool:
    return (
        isinstance(value, str)
        and value.strip().rstrip("\"'”’").endswith("?")
    )


def _has_wh_word(text: str) -> bool:
    return any(
        token in WH_WORDS for token in re.findall(r"[a-z]+", text.casefold())
    )


def _validate_question_form(
    raw_value: object,
    cleaned: str,
    name: str,
    *,
    require_wh: bool,
) -> None:
    """Reject statements that were only made to look like questions."""
    if _has_wh_word(cleaned):
        return
    if (
        not require_wh
        and _first_word_after_placeholder(cleaned) in AUX_WORDS
        and _ends_with_question_mark(raw_value)
    ):
        return
    expected = "a wh-question" if require_wh else "a question"
    raise DecompositionError(
        f"{name} must be {expected} containing a question word "
        f"(who/what/which/where/when/why/how); got {cleaned!r}"
    )


def parse_decomposition(
    raw: str,
    question_type: QuestionType,
    question: str | None = None,
) -> tuple[str, str]:
    """Parse and validate the model output for one question type."""
    _require_type(question_type)
    if not isinstance(raw, str) or not raw.strip():
        raise DecompositionError("model returned an empty response")

    payload = _extract_json_object(raw)
    if payload is not None:
        q1_raw = _field(payload, "q1", "question1")
        q2_raw = _field(payload, "q2", "question2")
    else:
        labelled = _extract_labelled_questions(raw)
        if labelled is None:
            raise DecompositionError(
                f"could not parse two sub-questions from model output: {raw!r}"
            )
        q1_raw, q2_raw = labelled

    q1 = _normalize_placeholder(_clean_question(q1_raw, "q1"))
    q2 = _normalize_placeholder(_clean_question(q2_raw, "q2"))

    if q1.casefold() == q2.casefold():
        raise DecompositionError("q1 and q2 must be different questions")

    if question is not None:
        original = " ".join(question.split()).strip()
        if not original.endswith("?"):
            original = original.rstrip(" .;:") + "?"
        original = original.casefold()
        if q1.casefold() == original or q2.casefold() == original:
            raise DecompositionError(
                "sub-questions must not repeat the original question"
            )

    if question_type == "bridge":
        if BRIDGE_PLACEHOLDER in q1:
            raise DecompositionError("q1 must not contain the {bridge} placeholder")
        if q2.count(BRIDGE_PLACEHOLDER) != 1:
            raise DecompositionError(
                "q2 must contain the {bridge} placeholder exactly once"
            )
        remainder = re.sub(r"\{bridge\}", " ", q2).strip(" ?.,;:")
        if not remainder:
            raise DecompositionError(
                "q2 must ask something besides the {bridge} placeholder"
            )
        _validate_question_form(q1_raw, q1, "q1", require_wh=False)
        _validate_question_form(q2_raw, q2, "q2", require_wh=True)
    else:
        if BRIDGE_PLACEHOLDER in q1 or BRIDGE_PLACEHOLDER in q2:
            raise DecompositionError("comparison questions must not use {bridge}")
        if q1.casefold() in q2.casefold() or q2.casefold() in q1.casefold():
            raise DecompositionError(
                "comparison sub-questions must be independent, not overlapping"
            )
        _validate_question_form(q1_raw, q1, "q1", require_wh=False)
        _validate_question_form(q2_raw, q2, "q2", require_wh=False)

        if question is not None:
            original_entities = _entity_tokens(question)
            if original_entities:
                q1_entities = _entity_tokens(q1) & original_entities
                q2_entities = _entity_tokens(q2) & original_entities
                if not q1_entities or not q2_entities:
                    raise DecompositionError(
                        "each comparison sub-question must name an entity from "
                        "the original question"
                    )
                if q1_entities == q2_entities:
                    raise DecompositionError(
                        "comparison sub-questions must target different entities"
                    )

    return q1, q2


def build_repair_messages(
    question: str,
    question_type: QuestionType,
    previous: str,
    reason: str,
    config: DecomposerConfig | None = None,
) -> list[dict[str, str]]:
    """Build a second-attempt prompt that asks the model to fix invalid output."""
    _require_type(question_type)
    config = config or DecomposerConfig.load()
    prompt_path = (
        PROMPT_DIR / f"repair.{config.repair_prompt_version}.txt"
    )
    template = prompt_path.read_text(encoding="utf-8")
    for placeholder in ("{reason}", "{previous}", "{format_hint}"):
        if placeholder not in template:
            raise DecompositionError(
                f"{prompt_path}: missing {placeholder} placeholder"
            )

    messages = build_messages(question, question_type, config)
    messages.append({"role": "assistant", "content": previous.strip() or "(no output)"})
    messages.append(
        {
            "role": "user",
            "content": (
                template.replace("{reason}", reason)
                .replace("{previous}", previous.strip() or "(no output)")
                .replace("{format_hint}", FORMAT_HINTS[question_type])
            ),
        }
    )
    return messages


@dataclass(frozen=True)
class DecompositionResult:
    """Outcome of a decomposition attempt, including fallback metadata."""

    status: DecompositionStatus
    question: str
    question_type: QuestionType
    subquestions: tuple[str, ...]
    reason: str | None
    attempts: int
    first_error: str | None = None
    raw_outputs: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def q1(self) -> str | None:
        return self.subquestions[0] if self.ok else None

    @property
    def q2(self) -> str | None:
        return self.subquestions[1] if self.ok and len(self.subquestions) > 1 else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "question": self.question,
            "type": self.question_type,
            "subquestions": list(self.subquestions),
            "q1": self.q1,
            "q2": self.q2,
            "reason": self.reason,
            "attempts": self.attempts,
            "first_error": self.first_error,
            "raw_outputs": list(self.raw_outputs),
        }


class Decomposer:
    """Adapter around a chat generator with validation, retry, and fallback."""

    def __init__(
        self,
        generate: Generator,
        config: DecomposerConfig | None = None,
    ) -> None:
        self.config = config or DecomposerConfig.load()
        self._generate = generate

    @property
    def metadata(self) -> dict[str, Any]:
        return self.config.metadata()

    def _fallback(
        self,
        question: str,
        question_type: QuestionType,
        details: str,
        attempts: int,
        first_error: str | None,
        raw_outputs: list[str],
    ) -> DecompositionResult:
        reason = f"decomposition fallback: {details}"
        return DecompositionResult(
            status="fallback",
            question=question,
            question_type=question_type,
            subquestions=(question,),
            reason=reason,
            attempts=attempts,
            first_error=first_error,
            raw_outputs=tuple(raw_outputs),
        )

    def decompose_with_fallback(
        self, question: str, question_type: QuestionType
    ) -> DecompositionResult:
        """Run up to two attempts and return a result that downstream can trace."""
        _require_type(question_type)
        if not isinstance(question, str) or not question.strip():
            raise DecompositionError("question must be a non-empty string")
        question = " ".join(question.split())

        raw_outputs: list[str] = []
        first_error: str | None = None
        messages = build_messages(question, question_type, self.config)

        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                raw = self._generate(messages)
            except Exception as exc:
                details = (
                    f"generation failed on attempt {attempt}: "
                    f"{type(exc).__name__}: {exc}"
                )
                if first_error is not None:
                    details = f"attempt 1: {first_error}; {details}"
                return self._fallback(
                    question,
                    question_type,
                    details,
                    attempt,
                    first_error,
                    raw_outputs,
                )

            raw_outputs.append(raw)
            try:
                q1, q2 = parse_decomposition(raw, question_type, question)
            except DecompositionError as exc:
                error = str(exc)
                if first_error is None:
                    first_error = error
                if attempt == MAX_ATTEMPTS:
                    details = f"attempt 1: {first_error}; attempt {attempt}: {error}"
                    return self._fallback(
                        question,
                        question_type,
                        details,
                        attempt,
                        first_error,
                        raw_outputs,
                    )
                messages = build_repair_messages(
                    question,
                    question_type,
                    raw,
                    error,
                    self.config,
                )
                continue

            return DecompositionResult(
                status="ok",
                question=question,
                question_type=question_type,
                subquestions=(q1, q2),
                reason=None,
                attempts=attempt,
                first_error=first_error,
                raw_outputs=tuple(raw_outputs),
            )

        raise AssertionError("unreachable decomposition state")

    def __call__(
        self, question: str, question_type: QuestionType
    ) -> tuple[str, str]:
        """Strict wrapper: return the pair or raise when fallback is needed."""
        result = self.decompose_with_fallback(question, question_type)
        if not result.ok:
            raise DecompositionError(result.reason or "decomposition failed")
        assert result.q1 is not None and result.q2 is not None
        return result.q1, result.q2


def apply_decomposition_result(
    trace: TraceRecord, result: DecompositionResult
) -> None:
    """Write a result to a trace, including the fallback reason."""
    trace["predicted_type"] = result.question_type
    trace["subquestions"] = list(result.subquestions)
    trace["status"] = result.status
    trace["reason"] = result.reason


class QwenGenerator:
    """Lazy CPU/GPU generator for the configured Hugging Face chat model."""

    def __init__(self, config: DecomposerConfig) -> None:
        self.config = config
        self._tokenizer: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._lock = threading.Lock()

    def _load(self) -> None:
        if self._model is not None:
            return

        with self._lock:
            if self._model is not None:
                return

            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                raise DecompositionError(
                    "torch and transformers are required for QwenGenerator; "
                    "install them with 'pip install -r requirements.txt'"
                ) from exc

            local_files_only = os.getenv("DECOMPOSER_LOCAL_FILES_ONLY", "0") == "1"
            dtype_name = self.config.dtype.strip().lower()
            if dtype_name == "auto":
                torch_dtype: Any = "auto"
            else:
                torch_dtype = getattr(torch, dtype_name, None)
                if torch_dtype is None:
                    raise DecompositionError(
                        f"unsupported dtype {self.config.dtype!r}; "
                        "use auto, float32, bfloat16, or float16"
                    )

            self._tokenizer = AutoTokenizer.from_pretrained(
                self.config.model_id,
                revision=self.config.model_revision,
                local_files_only=local_files_only,
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self.config.model_id,
                revision=self.config.model_revision,
                dtype=torch_dtype,
                low_cpu_mem_usage=True,
                local_files_only=local_files_only,
            )
            self._model.to(self.config.device)
            self._model.eval()
            self._torch = torch

            if self._tokenizer.pad_token_id is None:
                self._tokenizer.pad_token_id = self._tokenizer.eos_token_id

    def load(self) -> None:
        """Load the tokenizer and model eagerly."""
        self._load()

    def __call__(self, messages: list[dict[str, str]]) -> str:
        self._load()
        prompt = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded = self._tokenizer(prompt, return_tensors="pt")
        device = self.config.device
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)

        with self._torch.inference_mode():
            output_ids = self._model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=self.config.do_sample,
                pad_token_id=self._tokenizer.eos_token_id,
            )

        new_tokens = output_ids[0, input_ids.shape[1] :]
        return self._tokenizer.decode(
            new_tokens, skip_special_tokens=True
        ).strip()


def decomposer_metadata() -> dict[str, Any]:
    """Return the configured model and prompt versions without loading weights."""
    metadata = DecomposerConfig.load().metadata()
    metadata["structured_first"] = True
    if model := os.getenv("DECOMPOSER_OLLAMA_MODEL", "").strip():
        metadata["ollama_model"] = model
    return metadata


_default_decomposer: Decomposer | None = None
_default_lock = threading.Lock()


def _get_default_decomposer() -> Decomposer:
    global _default_decomposer
    if _default_decomposer is None:
        with _default_lock:
            if _default_decomposer is None:
                config = DecomposerConfig.load()
                model = os.getenv("DECOMPOSER_OLLAMA_MODEL", "").strip()
                if model:
                    from .ollama_decomposer import OllamaGenerator

                    generate = OllamaGenerator(model, max_new_tokens=config.max_new_tokens)
                else:
                    generate = QwenGenerator(config)
                _default_decomposer = Decomposer(generate, config)
    return _default_decomposer


def decompose(question: str, question_type: QuestionType) -> tuple[str, str]:
    """Strictly decompose one question, raising when fallback is required."""
    result = decompose_with_fallback(question, question_type)
    if not result.ok:
        raise DecompositionError(result.reason or "decomposition failed")
    q1, q2 = result.subquestions
    return q1, q2


def decompose_with_fallback(
    question: str,
    question_type: QuestionType,
    *,
    fallback_decomposer: Decomposer | None = None,
) -> DecompositionResult:
    """Validate a question-only rewrite or call the configured rewriter."""
    _require_type(question_type)
    if not isinstance(question, str) or not question.strip():
        raise DecompositionError("question must be a non-empty string")
    question = " ".join(question.split())
    proposal = propose(question, question_type)
    if proposal is not None:
        raw = json.dumps({"q1": proposal[0], "q2": proposal[1]})
        try:
            pair = parse_decomposition(raw, question_type, question)
        except DecompositionError:
            pass
        else:
            return DecompositionResult("ok", question, question_type, pair, None, 0)
    decomposer = fallback_decomposer or _get_default_decomposer()
    return decomposer.decompose_with_fallback(question, question_type)


def reset_default_decomposer() -> None:
    """Reset the lazy singleton (useful for tests and long-running processes)."""
    global _default_decomposer
    with _default_lock:
        _default_decomposer = None
