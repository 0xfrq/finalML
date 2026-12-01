import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from effichainqa.contracts import Hint, Passage, Read
from effichainqa.data_loader import load_eval_input, load_gold
from effichainqa.reader import (
    DO_SAMPLE,
    MAX_CONTEXT_TOKENS,
    MAX_INPUT_TOKENS,
    MAX_NEW_TOKENS,
    MODEL_NAME,
    MODEL_REVISION,
    NUM_BEAMS,
    _build_bounded_context,
    _build_prompt,
    _load_reader,
    _normalize_passages,
    get_reader_metadata,
    read,
)
from effichainqa.retriever import DEFAULT_TOP_K, retrieve


def _interleave_passages(p1: list[Passage], p2: list[Passage]) -> list[Passage]:
    """Menggabungkan dua daftar passage secara selang-seling agar kedua entitas masuk kuota token."""
    return [p for pair in zip(p1, p2) for p in pair] + p1[len(p2) :] + p2[len(p1) :]


def test_contract_and_metadata() -> None:
    reader_fn: Read = read
    assert callable(reader_fn)

    meta = get_reader_metadata()
    assert meta["model_name"] == MODEL_NAME == "google/flan-t5-small"
    assert meta["model_revision"] == MODEL_REVISION == "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab"
    assert meta["max_context_tokens"] == MAX_CONTEXT_TOKENS == 400
    assert meta["max_input_tokens"] == MAX_INPUT_TOKENS == 512
    assert meta["max_new_tokens"] == MAX_NEW_TOKENS == 16
    assert meta["num_beams"] == NUM_BEAMS == 1
    assert meta["do_sample"] is DO_SAMPLE is False
    assert meta["device"] in {"cpu", "cuda"}
    assert isinstance(meta["torch_version"], str) and len(meta["torch_version"]) > 0
    assert isinstance(meta["transformers_version"], str) and len(meta["transformers_version"]) > 0

    print(f"[OK] Kontrak Read & metadata valid: {meta}")


def test_no_evidence_and_empty_inputs() -> None:
    # 1. Daftar passage kosong -> wajib mengembalikan None secara konsisten
    assert read("Who directed Inception?", [], []) is None
    assert read("Who directed Inception?", [], None) is None

    # 2. Passage tanpa teks bukti valid -> wajib mengembalikan None
    empty_passages: list[Passage] = [
        {"title": "", "text": "   ", "score": None},
        {"title": "OnlyTitle", "text": "", "score": 0.5},
    ]
    assert read("Who directed Inception?", empty_passages, []) is None

    # 3. Pertanyaan kosong -> wajib mengembalikan None
    valid_passage: list[Passage] = [
        {
            "title": "Inception",
            "text": "Inception is a 2010 science fiction film written and directed by Christopher Nolan.",
            "score": 1.0,
        }
    ]
    assert read("   ", valid_passage, []) is None

    # 4. Passage distraktor yang tidak relevan -> tidak crash, konsisten, dan mengikuti kontrak str | None
    unrelated: list[Passage] = [
        {
            "title": "Banana",
            "text": "Bananas are elongated edible fruits produced by herbaceous flowering plants.",
            "score": 0.0,
        }
    ]
    d1 = read("What year was the Eiffel Tower demolished?", unrelated, [])
    d2 = read("What year was the Eiffel Tower demolished?", unrelated, [])
    assert d1 == d2
    assert d1 is None or (isinstance(d1, str) and len(d1.split()) <= MAX_NEW_TOKENS)

    print(f"[OK] Uji tanpa bukti & input kosong lolos (distractor output={d1!r}).")


def test_context_token_cap_consistency() -> None:
    tokenizer, _, _ = _load_reader()

    long_passages: list[Passage] = [
        {"title": "Doc A", "text": "alpha " * 600, "score": 2.0},
        {"title": "Doc B", "text": "beta " * 600, "score": 1.0},
    ]
    normalized = _normalize_passages(long_passages)
    bounded_context = _build_bounded_context(normalized, tokenizer, MAX_CONTEXT_TOKENS)

    ctx_tokens = tokenizer.encode(bounded_context, add_special_tokens=False)
    assert len(ctx_tokens) <= MAX_CONTEXT_TOKENS, (
        f"Konteks melebihi batas: {len(ctx_tokens)} > {MAX_CONTEXT_TOKENS}"
    )

    question = "Which entity is mentioned in the context?"
    hints: list[Hint] = [
        {"question": "What is entity one?", "answer": "Alpha"},
        {"question": "What is entity two?", "answer": "Beta"},
    ]

    prompt_baseline = _build_prompt(question, bounded_context, [])
    prompt_recreate = _build_prompt(question, bounded_context, hints)

    # Kedua mode menerima potongan konteks yang identik
    assert bounded_context in prompt_baseline
    assert bounded_context in prompt_recreate

    # Setelah tokenisasi max_length=MAX_INPUT_TOKENS, pertanyaan & penutup Answer: tetap utuh
    for mode_name, prompt in (("baseline", prompt_baseline), ("recreate", prompt_recreate)):
        enc = tokenizer.encode(prompt, truncation=True, max_length=MAX_INPUT_TOKENS)
        assert len(enc) <= MAX_INPUT_TOKENS
        decoded = tokenizer.decode(enc, skip_special_tokens=True)
        assert f"Question: {question}" in decoded, f"Question terpotong pada mode {mode_name}!"
        assert decoded.rstrip().endswith("Answer:"), f"Penutup Answer: terpotong pada mode {mode_name}!"

    print(
        f"[OK] Batas token konteks konsisten ({len(ctx_tokens)}/{MAX_CONTEXT_TOKENS} token) "
        f"tanpa memotong Question/Hints pada mode baseline maupun recreate."
    )


def test_bridge_and_comparison_examples() -> None:
    smoke_inputs = {x["id"]: x for x in load_eval_input("smoke")}
    smoke_gold = load_gold("smoke")

    # 1. Contoh tipe BRIDGE (5a7db0915542990b8f503a30, gold: "Karl Marx")
    bridge_id = "5a7db0915542990b8f503a30"
    b = smoke_inputs[bridge_id]
    b_passages = retrieve(b["question"], b["candidates"], k=DEFAULT_TOP_K)

    b_no_hint_1 = read(b["question"], b_passages, [])
    b_no_hint_2 = read(b["question"], b_passages, [])
    assert isinstance(b_no_hint_1, str) and len(b_no_hint_1) > 0
    assert len(b_no_hint_1.split()) <= MAX_NEW_TOKENS
    assert b_no_hint_1 == b_no_hint_2

    b_hints: list[Hint] = [
        {
            "question": "Who was Jakob Lukas Schabelitz a friend and associate of?",
            "answer": "Karl Marx and Frederick Engels",
        }
    ]
    b_with_hint_1 = read(b["question"], b_passages, b_hints)
    b_with_hint_2 = read(b["question"], b_passages, b_hints)
    assert isinstance(b_with_hint_1, str) and len(b_with_hint_1) > 0
    assert len(b_with_hint_1.split()) <= MAX_NEW_TOKENS
    assert b_with_hint_1 == b_with_hint_2

    print(
        f"[OK] [bridge    ] {bridge_id} | gold={smoke_gold[bridge_id]['answer']!r} | "
        f"no-hint={b_no_hint_1!r} | with-hint={b_with_hint_1!r}"
    )

    # 2. Contoh tipe COMPARISON (2 sampel smoke dengan jalur subpertanyaan independen + interleaving)
    comparison_cases = [
        (
            "5abf08985542997719eab625",
            "When was Circus Diablo formed?",
            "When was Magic Dirt formed?",
        ),
        (
            "5a711ef85542994082a3e5ac",
            "What is the Psychiatric Institute of Washington known for?",
            "What is Howard University Hospital known for?",
        ),
    ]

    for comp_id, sub_q1, sub_q2 in comparison_cases:
        c = smoke_inputs[comp_id]
        p1 = retrieve(sub_q1, c["candidates"], k=DEFAULT_TOP_K)
        p2 = retrieve(sub_q2, c["candidates"], k=DEFAULT_TOP_K)

        a1 = read(sub_q1, p1, [])
        a2 = read(sub_q2, p2, [])

        interleaved = _interleave_passages(p1, p2)
        c_hints: list[Hint] = [
            {"question": sq, "answer": sa}
            for sq, sa in ((sub_q1, a1), (sub_q2, a2))
            if sa is not None
        ]

        c_ans_1 = read(c["question"], interleaved, c_hints)
        c_ans_2 = read(c["question"], interleaved, c_hints)
        assert isinstance(c_ans_1, str) and len(c_ans_1) > 0
        assert len(c_ans_1.split()) <= MAX_NEW_TOKENS
        assert c_ans_1 == c_ans_2

        print(
            f"[OK] [comparison] {comp_id} | gold={smoke_gold[comp_id]['answer']!r} | "
            f"subanswers=({a1!r}, {a2!r}) | final={c_ans_1!r}"
        )


if __name__ == "__main__":
    test_contract_and_metadata()
    test_no_evidence_and_empty_inputs()
    test_context_token_cap_consistency()
    test_bridge_and_comparison_examples()
    print("\n[OK] Semua pengujian Reader (FINA-14) lolos.")
