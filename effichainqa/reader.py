from typing import Any

import torch
import transformers
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from effichainqa.contracts import Hint, Passage

MODEL_NAME = "google/flan-t5-small"
MODEL_REVISION = "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab"
MAX_CONTEXT_TOKENS = 400
MAX_INPUT_TOKENS = 512
MAX_NEW_TOKENS = 16
NUM_BEAMS = 1
DO_SAMPLE = False

READER_CONFIG: dict[str, Any] = {
    "model_name": MODEL_NAME,
    "model_revision": MODEL_REVISION,
    "max_context_tokens": MAX_CONTEXT_TOKENS,
    "max_input_tokens": MAX_INPUT_TOKENS,
    "max_new_tokens": MAX_NEW_TOKENS,
    "num_beams": NUM_BEAMS,
    "do_sample": DO_SAMPLE,
}

_TOKENIZER: Any = None
_MODEL: Any = None
_DEVICE: str | None = None


def _load_reader() -> tuple[Any, Any, str]:
    """Memuat tokenizer dan model sekali saja dalam mode eval."""
    global _TOKENIZER, _MODEL, _DEVICE
    if _TOKENIZER is not None and _MODEL is not None and _DEVICE is not None:
        return _TOKENIZER, _MODEL, _DEVICE

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    model.to(device)
    model.eval()

    _TOKENIZER = tokenizer
    _MODEL = model
    _DEVICE = device
    return _TOKENIZER, _MODEL, _DEVICE

def get_reader_metadata() -> dict[str, Any]:
    """Mengembalikan konfigurasi model, revisi/versi, dan  parameter inferensi."""
    _, model, device = _load_reader()
    return {
        **READER_CONFIG,
        "device": device,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }

def _normalize_passages(passages: list[Passage] | None) -> list[tuple[str, str]]:
    """Membersihkan dan mendeduplikasi passage; mengabaikan passage tanpa teks bukti"""
    if not passages:
        return []

    cleaned: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in passages:
        if isinstance(item, dict):
            title = str(item.get("title", "") or "").strip()
            text = str(item.get("text", "") or "").strip()
        else:
            title = str(getattr(item, "title", "") or "").strip()
            text = str(getattr(item, "text", "") or "").strip()

        if not text:
            continue

        key = (title, text)
        if key not in seen:
            seen.add(key)
            cleaned.append(key)

    return cleaned

def _build_bounded_context(
        valid_passages: list[tuple[str, str]],
        tokenizer: Any,
        max_context_tokens: int = MAX_CONTEXT_TOKENS,
) -> str:
    """Memotong khusus blok konteks ke batas token yang sama di setiap mode evaluasi."""
    lines = [
        f"[{title}] {text}" if title else text
        for title, text in valid_passages
    ]
    raw_context = "\n".join(lines)
    token_ids = tokenizer.encode(
        raw_context,
        add_special_tokens=False,
        truncation=True,
        max_length=max_context_tokens,
    )
    return tokenizer.decode(token_ids, skip_special_tokens=True).strip()

def _normalize_hints(hints: list[Hint] | None) -> list[tuple[str, str]]:
    """Mengambil pasangan (question, answer) dari hint yang valid dan tidak kosong."""
    if not hints:
        return []

    valid_hints: list[tuple[str, str]] = []
    for h in hints:
        if not isinstance(h, dict):
            continue
        q = str(h.get("question", "") or "").strip()
        a = str(h.get("answer", "") or "").strip()
        if q and a:
            valid_hints.append((q, a))
    return valid_hints

def _build_prompt(
        question: str,
        bounded_context: str,
        hints: list[Hint] | None = None,
) -> str:
    """Menyusun prompt instruksi agar model menghasilkan jawaban singkat berbasis bukti."""
    parts = [
        "Read the context and answer the question with a short, exact phrase.",
        f"Context:\n{bounded_context}",
    ]

    valid_hints = _normalize_hints(hints)
    if valid_hints:
        hint_lines = "\n".join(f"- {q} => {a}" for q, a in valid_hints)
        parts.append(f"Supporting hints:\n{hint_lines}")

    parts.append(f"Question: {question.strip()}\nAnswer:")
    return "\n\n".join(parts)


_EMPTY_MARKERS = {"", "unanswerable", "unknown", "n/a"}


def _clean_answer(raw_answer: str) -> str | None:
    """Membersihkan keluaran dekoder dan mengubah keluaran kosong menjadi None."""
    cleaned = " ".join((raw_answer or "").split()).strip()
    if cleaned.lower().startswith("answer:"):
        cleaned = cleaned[len("answer:") :].strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'"}:
        cleaned = cleaned[1:-1].strip()
    if cleaned.lower() in _EMPTY_MARKERS:
        return None
    return cleaned


def read(
    question: str,
    passages: list[Passage],
    hints: list[Hint] | None = None,
) -> str | None:
    """
    Membaca passage dan hint untuk menghasilkan jawaban singkat atas pertanyaan.
    Mengembalikan None secara konsisten jika pertanyaan atau bukti kosong/gagal.
    """
    if not question or not str(question).strip():
        return None

    valid_passages = _normalize_passages(passages)
    if not valid_passages:
        return None

    tokenizer, model, device = _load_reader()
    bounded_context = _build_bounded_context(valid_passages, tokenizer, MAX_CONTEXT_TOKENS)
    if not bounded_context:
        return None

    prompt = _build_prompt(str(question), bounded_context, hints)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_TOKENS,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            num_beams=NUM_BEAMS,
            do_sample=DO_SAMPLE,
        )

    raw_answer = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return _clean_answer(raw_answer)
