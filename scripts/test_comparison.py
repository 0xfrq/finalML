import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from effichainqa.comparison import (
    build_comparison_hints,
    has_branch_evidence,
    make_comparison_processor,
    merge_comparison_passages,
    process_comparison,
)
from effichainqa.contracts import Passage, QuestionInput
from effichainqa.data_loader import load_eval_input, load_gold
from effichainqa.decomposer import DecompositionResult
from effichainqa.runner import run_question
from eval.scorer import (
    evaluate_mode,
    format_markdown_table,
    is_empty_or_failed,
    normalize_answer,
)


def _to_question_input(raw: dict) -> QuestionInput:
    return {
        "id": raw["id"],
        "question": raw["question"],
        "candidates": [
            {"title": p["title"], "text": p["text"], "score": p["score"]}
            for p in raw["candidates"]
        ],
    }


def test_merge_dedup_and_hints() -> None:
    r_q1: list[Passage] = [
        {"title": "Ent1_Top", "text": "Entity 1 born in 1859.", "score": 3.2},
        {"title": "Shared", "text": "Shared background text.", "score": 1.5},
    ]
    r_q2: list[Passage] = [
        {"title": "Ent2_Top", "text": "Entity 2 born in 1933.", "score": 3.0},
        {"title": "Shared", "text": "Shared background text.", "score": 1.4},
    ]
    r_q: list[Passage] = [
        {"title": "Ent1_Top", "text": "Entity 1 born in 1859.", "score": 2.8},
        {"title": "Orig_Extra", "text": "Comparison context.", "score": 1.1},
    ]

    merged = merge_comparison_passages(r_q1, r_q2, r_q)
    titles = [p["title"] for p in merged]
    assert titles == ["Ent1_Top", "Ent2_Top", "Shared", "Orig_Extra"], (
        f"Urutan interleaving + dedup tidak sesuai: {titles}"
    )

    hints = build_comparison_hints(("Q1?", "Q2?"), ("1859", None))
    assert hints == [{"question": "Q1?", "answer": "1859"}]
    assert not has_branch_evidence([{"title": "Zero", "text": "irrelevant", "score": 0.0}])

    print(f"[OK] Interleaving, deduplikasi [R_subQs; R_Q], dan pembentukan hint lolos: {titles}")


def test_missing_branch_evidence_and_fallback() -> None:
    item: QuestionInput = {
        "id": "synthetic-missing-branch",
        "question": "Who was born first, Arthur Conan Doyle or Unknown Person?",
        "candidates": [
            {
                "title": "Arthur Conan Doyle",
                "text": "Arthur Conan Doyle was born on 22 May 1859 in Edinburgh.",
                "score": None,
            }
        ],
    }

    # Kasus 1: Cabang 2 menggunakan kueri tanpa satu pun kata yang cocok (skor BM25 = 0.0)
    def stub_one_missing(q: str, qtype: str) -> DecompositionResult:
        return DecompositionResult(
            status="ok",
            question=q,
            question_type="comparison",
            subquestions=("Arthur Conan Doyle born?", "zzzzxxxxqqqq12345?"),
            reason=None,
            attempts=1,
        )

    proc_one = make_comparison_processor(decompose_fn=stub_one_missing)
    trace_one = run_question(item["id"], "recreate", item, proc_one)

    assert trace_one["status"] == "ok"
    assert trace_one["subanswers"][0] is not None
    assert trace_one["subanswers"][1] is None
    assert trace_one["retrievals"][1]["stage"] == "hop2"
    assert trace_one["retrievals"][1]["titles"] == []
    assert "missing_evidence" in (trace_one["reason"] or "")
    assert "hop2" in (trace_one["reason"] or "")
    assert isinstance(trace_one["answer"], str) and len(trace_one["answer"]) > 0

    # Kasus 2: Kedua cabang kekurangan bukti -> status fallback ke R_Q
    def stub_both_missing(q: str, qtype: str) -> DecompositionResult:
        return DecompositionResult(
            status="ok",
            question=q,
            question_type="comparison",
            subquestions=("aaaa1111?", "bbbb2222?"),
            reason=None,
            attempts=1,
        )

    proc_both = make_comparison_processor(decompose_fn=stub_both_missing)
    trace_both = run_question(item["id"], "recreate", item, proc_both)
    assert trace_both["status"] == "fallback"
    assert "hop1,hop2" in (trace_both["reason"] or "")
    assert isinstance(trace_both["answer"], str) and len(trace_both["answer"]) > 0

    # Kasus 3: Decomposer gagal (status="fallback") -> jalan single-pass original
    def stub_decomp_fallback(q: str, qtype: str) -> DecompositionResult:
        return DecompositionResult(
            status="fallback",
            question=q,
            question_type="comparison",
            subquestions=(q,),
            reason="decomposition fallback: invalid output",
            attempts=2,
        )

    proc_fb = make_comparison_processor(decompose_fn=stub_decomp_fallback)
    trace_fb = run_question(item["id"], "recreate", item, proc_fb)
    assert trace_fb["status"] == "fallback"
    assert [r["stage"] for r in trace_fb["retrievals"]] == ["original"]
    assert isinstance(trace_fb["answer"], str) and len(trace_fb["answer"]) > 0

    print(
        f"[OK] Pencatatan kekurangan bukti lolos | 1-cabang reason={trace_one['reason']!r} | "
        f"2-cabang status={trace_both['status']!r}"
    )


def test_two_smoke_questions_and_scorer(use_live_decomposer: bool = False) -> None:
    smoke_rows = {x["id"]: _to_question_input(x) for x in load_eval_input("smoke")}
    smoke_gold = load_gold("smoke")

    subquestion_map = {
        "5abf08985542997719eab625": (
            "When was Circus Diablo formed?",
            "When was Magic Dirt formed?",
        ),
        "5a711ef85542994082a3e5ac": (
            "What is the Psychiatric Institute of Washington known for?",
            "What is Howard University Hospital known for?",
        ),
    }

    if use_live_decomposer:
        processor = process_comparison
    else:
        id_by_question = {smoke_rows[qid]["question"]: qid for qid in subquestion_map}

        def stub_decompose(q: str, qtype: str) -> DecompositionResult:
            qid = id_by_question[q]
            return DecompositionResult(
                status="ok",
                question=q,
                question_type="comparison",
                subquestions=subquestion_map[qid],
                reason=None,
                attempts=1,
            )

        processor = make_comparison_processor(decompose_fn=stub_decompose)

    traces: dict[str, dict] = {}
    differs_from_both_subanswers = False

    for qid in subquestion_map:
        item = smoke_rows[qid]
        trace = run_question(qid, "recreate", item, processor)
        traces[qid] = trace

        # Verifikasi kedua cabang terlihat lengkap di trace
        assert trace["predicted_type"] == "comparison"
        assert len(trace["subquestions"]) == 2
        assert len(trace["subanswers"]) == 2
        assert [r["stage"] for r in trace["retrievals"]] == ["hop1", "hop2", "original"]
        assert all(len(r["titles"]) > 0 for r in trace["retrievals"])
        assert not is_empty_or_failed(trace), f"Trace tidak siap dinilai: {trace}"

        final_norm = normalize_answer(trace["answer"] or "")
        sub_norms = {normalize_answer(sa or "") for sa in trace["subanswers"]}
        if final_norm not in sub_norms:
            differs_from_both_subanswers = True

        print(
            f"[OK] Soal {qid} | gold={smoke_gold[qid]['answer']!r}\n"
            f"     subquestions={trace['subquestions']}\n"
            f"     subanswers={trace['subanswers']} | final_answer={trace['answer']!r}\n"
            f"     retrieval_stages={[(r['stage'], len(r['titles'])) for r in trace['retrievals']]}"
        )

    # Wajib mencakup kasus jawaban akhir berbeda dari kedua subjawaban (Poin 3 FINA-8)
    assert differs_from_both_subanswers, (
        "Harus ada minimal satu kasus uji yang jawaban akhirnya berbeda dari kedua subjawaban!"
    )

    # Verifikasi siap dinilai oleh eval/scorer.py
    summary = evaluate_mode(smoke_gold, traces, list(subquestion_map.keys()))
    assert summary["overall"]["n"] == 2
    assert summary["overall"]["failed"] == 0
    print("\nHasil penilaian eval/scorer.py:")
    print(format_markdown_table({"recreate_comparison": summary}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test RecomposeNet Comparison Path (FINA-8)")
    parser.add_argument(
        "--live-decomposer",
        action="store_true",
        help="Jalankan juga dengan model Qwen2.5-1.5B-Instruct dari effichainqa.decomposer",
    )
    args = parser.parse_args()

    test_merge_dedup_and_hints()
    test_missing_branch_evidence_and_fallback()
    test_two_smoke_questions_and_scorer(use_live_decomposer=args.live_decomposer)
    print("\n[OK] Semua pengujian RecomposeNet Comparison (FINA-8) lolos.")
