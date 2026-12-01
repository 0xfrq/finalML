from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .contracts import DecompositionError, QuestionType

CONFIG_PATH = Path(__file__).with_name("decomposer_config.json")
PROMPT_DIR = Path(__file__).with_name("prompts")
SYSTEM_PROMPT = (
    "You are a precise question decomposer. Follow the requested output format "
    "exactly. Do not add explanations."
)
BRIDGE_PLACEHOLDER = "{bridge}"
_PLACEHOLDER_VARIANTS = re.compile(r"\{\s*bridge\s*\}|\[\s*bridge\s*\]|<\s*bridge\s*>", re.IGNORECASE)
VALID_TYPES = ("bridge", "comparison")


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
        return cls(
            model_id=str(data["model_id"]),
            model_revision=str(data["model_revision"]),
            prompt_version=dict(prompt_version),
            max_new_tokens=int(data.get("max_new_tokens", 128)),
            do_sample=bool(data.get("do_sample", False)),
            device=str(data.get("device", "cpu")),
            dtype=str(data.get("dtype", "auto")),
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "prompt_version": dict(self.prompt_version),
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
    question = " ".join(value.split())
    if not question:
        raise DecompositionError(f"{name} must not be empty")
    return question


def _normalize_placeholder(question: str) -> str:
    """Accept common placeholder spellings but always emit ``{bridge}``."""
    return _PLACEHOLDER_VARIANTS.sub(BRIDGE_PLACEHOLDER, question)


def parse_decomposition(raw: str, question_type: QuestionType) -> tuple[str, str]:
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

    if question_type == "bridge":
        if BRIDGE_PLACEHOLDER in q1:
            raise DecompositionError("q1 must not contain the {bridge} placeholder")
        if q2.count(BRIDGE_PLACEHOLDER) != 1:
            raise DecompositionError(
                "q2 must contain the {bridge} placeholder exactly once"
            )
    elif BRIDGE_PLACEHOLDER in q1 or BRIDGE_PLACEHOLDER in q2:
        raise DecompositionError("comparison questions must not use {bridge}")

    return q1, q2


class Decomposer:
    """Adapter around a chat generator with strict HotpotQA output validation."""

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

    def __call__(
        self, question: str, question_type: QuestionType
    ) -> tuple[str, str]:
        messages = build_messages(question, question_type, self.config)
        try:
            raw = self._generate(messages)
        except DecompositionError:
            raise
        except Exception as exc:
            raise DecompositionError(
                f"generation failed: {type(exc).__name__}: {exc}"
            ) from exc
        return parse_decomposition(raw, question_type)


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
    return DecomposerConfig.load().metadata()


_default_decomposer: Decomposer | None = None
_default_lock = threading.Lock()


def decompose(question: str, question_type: QuestionType) -> tuple[str, str]:
    """Decompose one question with the configured instruction model."""
    global _default_decomposer
    if _default_decomposer is None:
        with _default_lock:
            if _default_decomposer is None:
                config = DecomposerConfig.load()
                _default_decomposer = Decomposer(QwenGenerator(config), config)
    return _default_decomposer(question, question_type)


def reset_default_decomposer() -> None:
    """Reset the lazy singleton (useful for tests and long-running processes)."""
    global _default_decomposer
    with _default_lock:
        _default_decomposer = None
