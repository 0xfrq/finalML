from collections.abc import Callable

from .contracts import (
    Hint,
    Passage,
    QuestionInput,
    QuestionType,
    Read,
    ReadWithOriginal,
    Retrieve,
    TraceRecord,
)
from .decomposer import (
    DecompositionResult,
    apply_decomposition_result,
    decompose_with_fallback,
)
from .reader import read
from .retriever import DEFAULT_TOP_K, retrieve
from .runner import Processor

DecomposeWithFallback = Callable[[str, QuestionType], DecompositionResult]

def has_branch_evidence(passages: list[Passage] | None) -> bool:
    """Memeriksa apakah hasil retrieve cabang memiliki teks bukti dan skor positif."""
    if not passages:
        return False

    non_empty = [
        p for p in passages
        if isinstance(p, dict) and str(p.get("text", "") or "").strip()
    ]
    if not non_empty:
        return False

    scores = [p.get("score") for p in non_empty]
    if all(isinstance(s, (int, float)) for s in scores):
        return any(float(s) > 0.0 for s in scores if s is not None)
    return True

def merge_comparison_passages(
        r_q1: list[Passage],
        r_q2: list[Passage],
        r_q: list[Passage],
) -> list[Passage]:
    """
    Menggabungkan bukti [R_subQs; R_Q] sesuai Bagian 3.3.2 paper EffiChainQA:
    - Interleaving r_q1 & r_q2 yang memiliki bukti valid agar kedua entitas seimbang
    - Menambahkan r_q (pertanyaan asli) di belakangnya
    - Menghapus duplikat berdasarkan (title, text) dengan mempertahankan urutan
    """
    b1 = r_q1 if has_branch_evidence(r_q1) else []
    b2 = r_q2 if has_branch_evidence(r_q2) else []
    orig = r_q if has_branch_evidence(r_q) else []

    interleaved = (
        [p for pair in zip(b1, b2) for p in pair]
        + b1[len(b2):]
        + b2[len(b1):]
    )
    ordered = interleaved + orig
    if not ordered:
        ordered = (
            [p for pair in zip(r_q1, r_q2) for p in pair]
            + r_q1[len(r_q2):]
            + r_q2[len(r_q1):]
            + r_q
        )

    merged: list[Passage] = []
    seen: set[tuple[str, str]] = set()
    for p in ordered:
        title = str(p.get("title", "") or "").strip()
        text = str(p.get("text", "") or "").strip()
        if not text:
            continue
        key = (title, text)
        if key not in seen:
            seen.add(key)
            merged.append(p)
    return merged

def build_comparison_hints(
        subquestions: tuple[str, str],
        subanswers: tuple[str | None, str | None],
) -> list[Hint]:
    """Membentuk sub-A' = [sub-Q; sub-A] hanya dari cabang yang memiliki jawaban valid."""
    hints: list[Hint] = []
    for sq, sa in zip(subquestions, subanswers):
        q_clean = str(sq or "").strip()
        a_clean = str(sa or "").strip() if sa is not None else ""
        if q_clean and a_clean:
            hints.append({"question": q_clean, "answer": a_clean})
    return hints

def run_comparison_subquestions(
        item: QuestionInput,
        subquestions: tuple[str, str],
        trace: TraceRecord,
        *,
        retrieve_fn: Retrieve = retrieve,
        read_fn: Read = read,
        read_final_fn: ReadWithOriginal | None = None,
        top_k: int = DEFAULT_TOP_K,
) -> TraceRecord:
    """
    Menjalankan RecomposeNet jalur comparison:
    1. Retrieve & read independen untuk q1 (hop1) dan q2 (hop2).
    2. Bentuk hint [sub-Q; sub-A], gabungkan & deduplikasi [R_subQs; R_Q],
       catat bila ada cabang kekurangan bukti, lalu panggil reader akhir pada Q.
    """
    question = item["question"]
    candidates = item["candidates"]
    q1, q2 = subquestions

    trace["predicted_type"] = "comparison"
    trace["subquestions"] = [q1, q2]

    r_q1 = retrieve_fn(q1, candidates, top_k)
    b1_ok = has_branch_evidence(r_q1)
    a1 = read_fn(q1, r_q1, []) if b1_ok else None

    r_q2 = retrieve_fn(q2, candidates, top_k)
    b2_ok = has_branch_evidence(r_q2)
    a2 = read_fn(q2, r_q2, []) if b2_ok else None

    r_q = retrieve_fn(question, candidates, top_k)
    orig_ok = has_branch_evidence(r_q)

    trace["subanswers"] = [a1, a2]
    trace["retrievals"].extend(
        [
            {
                "stage": "hop1",
                "query": q1,
                "titles": [p["title"] for p in r_q1] if b1_ok else [],
            },
            {
                "stage": "hop2",
                "query": q2,
                "titles": [p["title"] for p in r_q2] if b2_ok else [],
            },
            {
                "stage": "original",
                "query": question,
                "titles": [p["title"] for p in r_q] if orig_ok else [],
            }
        ]
    )

    missing_branches: list[str] = []
    if not b1_ok or a1 is None:
        missing_branches.append("hop1")
    if not b2_ok or a2 is None:
        missing_branches.append("hop2")

    if missing_branches:
        note = f"missing_evidence: {','.join(missing_branches)}"
        trace["reason"] = f"{trace['reason']}; {note}" if trace["reason"] else note
        if len(missing_branches) == 2:
            trace["status"] = "fallback"

    hints = build_comparison_hints((q1, q2), (a1, a2))
    merged_passages = merge_comparison_passages(r_q1, r_q2, r_q)
    if read_final_fn is None:
        trace["answer"] = read_fn(question, merged_passages, hints)
    else:
        trace["answer"] = read_final_fn(question, merged_passages, hints, r_q)
    return trace

def make_comparison_processor(
        *,
        decompose_fn: DecomposeWithFallback = decompose_with_fallback,
        retrieve_fn: Retrieve = retrieve,
        read_fn: Read = read,
        top_k: int = DEFAULT_TOP_K,
) -> Processor:
    """Membuat Processor jalur comparison yang kompatibel dengan runner.run_question()."""
    def _process(item: QuestionInput, trace: TraceRecord) -> None:
        question = item["question"]
        result = decompose_fn(question, "comparison")
        apply_decomposition_result(trace, result)

        if result.ok and result.q1 is not None and result.q2 is not None:
            run_comparison_subquestions(
                item,
                (result.q1, result.q2),
                trace,
                retrieve_fn=retrieve_fn,
                read_fn=read_fn,
                top_k=top_k,
            )
            return

        r_q = retrieve_fn(question, item["candidates"], top_k)
        orig_ok = has_branch_evidence(r_q)
        trace["subanswers"] = []
        trace["retrievals"].append(
            {
                "stage": "original",
                "query": question,
                "titles": [p["title"] for p in r_q] if orig_ok else [],
            }
        )
        trace["answer"] = read_fn(question, r_q, []) if orig_ok else None

    return _process

process_comparison: Processor = make_comparison_processor()
