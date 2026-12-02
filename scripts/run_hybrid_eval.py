"""FINA-17 Hybrid Retrieval evaluation and recreate-comparison runner.

Supports two actions:
1. ``smoke-and-retrieval`` (default):
   - Pre-warms and saves candidate embeddings for smoke (10 IDs) and eval (100 IDs).
   - Measures Gold Supporting-Fact Title Recall@5 (BM25 vs Dense MiniLM vs Hybrid RRF)
     on both smoke and eval splits.
   - Measures single-pass Baseline (BM25) vs Baseline+Hybrid (RRF) on smoke (10 IDs)
     using the exact same FLAN-T5-small reader and DEFAULT_TOP_K=5.
   - Measures controlled multi-hop Recreate (BM25) vs Hybrid (RRF) on 4 verified smoke
     decompositions (2 bridge from docs/bridge-smoke.json + 2 comparison from
     scripts/test_comparison.py).
   - Writes structured results to ``docs/hybrid-smoke.json``.

2. ``full-multihop`` (ready to run after FINA-16 smoke passes and queued after FINA-11):
   - Runs full end-to-end multi-hop ``hybrid`` (classifier + Qwen2.5-1.5B decomposer +
     bridge/comparison RecomposeNet + Hybrid RRF retriever + FLAN-T5-small reader)
     on any split/IDs, writing a ``TraceRecord`` JSONL file.
   - Optionally compares directly against a ``--recreate-trace`` JSONL on the exact same
     IDs via ``eval/scorer.py`` and records EM/F1/latency deltas.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from effichainqa.baseline import make_baseline_processor
from effichainqa.bridge import apply_bridge_outcome, run_bridge
from effichainqa.comparison import (
    has_branch_evidence,
    make_comparison_processor,
    run_comparison_subquestions,
)
from effichainqa.contracts import Passage, QuestionInput, Retrieve, TraceRecord
from effichainqa.data_loader import load_eval_input, load_gold
from effichainqa.decomposer import (
    DecompositionResult,
    apply_decomposition_result,
    decompose_with_fallback,
)
from effichainqa.hybrid_retriever import (
    DEFAULT_CACHE_PATH,
    HybridRetriever,
    get_default_hybrid_retriever,
)
from effichainqa.reader import _load_reader, get_reader_metadata, read
from effichainqa.retriever import DEFAULT_TOP_K, retrieve as bm25_retrieve
from effichainqa.runner import Processor, load_dataset, load_ids, run_question
from eval.scorer import (
    evaluate_mode,
    format_markdown_table,
    index_by_id,
    is_empty_or_failed,
    load_records,
)

CLASSIFIER_PATH = ROOT_DIR / "artifacts" / "fina04" / "classifier.joblib"
FINA04_SMOKE_PREDS = ROOT_DIR / "outputs" / "fina04-smoke.jsonl"
BRIDGE_SMOKE_JSON = ROOT_DIR / "docs" / "bridge-smoke.json"
FINA09_BASELINE_SMOKE = ROOT_DIR / "outputs" / "fina09-baseline-smoke.jsonl"


def _load_smoke_classifier():
    """Load FINA-4 classifier via joblib if available, else use recorded outputs/fina04-smoke.jsonl."""
    try:
        from effichainqa.classifier import load_classifier

        return load_classifier(CLASSIFIER_PATH), "artifacts/fina04/classifier.joblib"
    except Exception:
        rows = load_records(str(FINA04_SMOKE_PREDS))
        pred_by_question = {row["question"]: row["predicted_type"] for row in rows}

        def _classify_from_file(question: str):
            if question not in pred_by_question:
                raise KeyError(f"Question not found in {FINA04_SMOKE_PREDS}: {question}")
            return pred_by_question[question]

        return _classify_from_file, "outputs/fina04-smoke.jsonl"


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")


def _compute_recall_at_k(
    split: str,
    retriever_fn: Retrieve,
    k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    items = load_eval_input(split)
    gold_map = load_gold(split)
    hits_by_type = {"overall": [0, 0], "bridge": [0, 0], "comparison": [0, 0]}
    full_hit_by_type = {"overall": [0, 0], "bridge": [0, 0], "comparison": [0, 0]}
    latencies_ms: list[float] = []

    for item in items:
        qid = item["id"]
        gold = gold_map[qid]
        qtype = str(gold["type"]).lower()
        gold_titles = set(gold["supporting_facts"]["title"])

        start = perf_counter()
        top_passages = retriever_fn(item["question"], item["candidates"], k)
        latencies_ms.append((perf_counter() - start) * 1000)

        retrieved_titles = {p["title"] for p in top_passages}
        matched = len(gold_titles & retrieved_titles)
        total = len(gold_titles)
        both_found = 1 if matched == total and total > 0 else 0

        for grp in ("overall", qtype):
            if grp in hits_by_type:
                hits_by_type[grp][0] += matched
                hits_by_type[grp][1] += total
                full_hit_by_type[grp][0] += both_found
                full_hit_by_type[grp][1] += 1

    latencies_ms.sort()
    mid = len(latencies_ms) // 2
    median_ms = (
        latencies_ms[mid]
        if len(latencies_ms) % 2 == 1
        else (latencies_ms[mid - 1] + latencies_ms[mid]) / 2.0
    )

    out: dict[str, Any] = {
        "n_questions": len(items),
        "k": k,
        "median_retrieve_ms": round(median_ms, 2),
        "splits": {},
    }
    for grp in ("overall", "bridge", "comparison"):
        h, t = hits_by_type[grp]
        fh, ft = full_hit_by_type[grp]
        out["splits"][grp] = {
            "hits": h,
            "total_gold_titles": t,
            "recall_at_k_pct": round((h / t) * 100, 2) if t > 0 else 0.0,
            "all_gold_found": fh,
            "n_questions": ft,
            "all_gold_found_pct": round((fh / ft) * 100, 2) if ft > 0 else 0.0,
        }
    return out


def _compute_deltas(base_summary: dict[str, Any], cand_summary: dict[str, Any]) -> dict[str, Any]:
    deltas: dict[str, Any] = {}
    for split in ("overall", "bridge", "comparison"):
        if split in base_summary and split in cand_summary:
            b = base_summary[split]
            c = cand_summary[split]
            b_lat = b.get("median_latency_ms")
            c_lat = c.get("median_latency_ms")
            lat_delta = (
                round(c_lat - b_lat, 2)
                if isinstance(b_lat, (int, float)) and isinstance(c_lat, (int, float))
                else None
            )
            deltas[split] = {
                "delta_em": round(c["em"] - b["em"], 2),
                "delta_f1": round(c["f1"] - b["f1"], 2),
                "delta_failed": c["failed"] - b["failed"],
                "delta_median_latency_ms": lat_delta,
            }
    return deltas


def make_full_multihop_processor(
    *,
    classify_fn,
    retrieve_fn: Retrieve,
    decompose_fn=decompose_with_fallback,
    read_fn=read,
    top_k: int = DEFAULT_TOP_K,
) -> Processor:
    """Full EffiChainQA orchestrator processor (classifier + decomposer + bridge/comparison)."""

    def _process(item: QuestionInput, trace: TraceRecord) -> None:
        question = item["question"]
        qtype = classify_fn(question)
        result = decompose_fn(question, qtype)
        apply_decomposition_result(trace, result)

        if result.ok and result.q1 is not None and result.q2 is not None:
            if qtype == "bridge":
                outcome = run_bridge(
                    question,
                    result.q1,
                    result.q2,
                    item["candidates"],
                    retrieve_fn=retrieve_fn,
                    read_fn=read_fn,
                    k=top_k,
                )
                apply_bridge_outcome(trace, outcome)
                if outcome.answer is None:
                    raise ValueError(outcome.reason or "bridge produced no answer")
                return

            run_comparison_subquestions(
                item,
                (result.q1, result.q2),
                trace,
                retrieve_fn=retrieve_fn,
                read_fn=read_fn,
                top_k=top_k,
            )
            return

        # Decomposer fallback -> single-pass on original question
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


def run_smoke_and_retrieval(report_path: Path) -> None:
    hybrid = get_default_hybrid_retriever(DEFAULT_CACHE_PATH)

    print("[1/5] Memuat encoder MiniLM & melakukan pre-warm cache kandidat (smoke + eval)...")
    t0 = perf_counter()
    hybrid._load_encoder()
    encoder_load_ms = round((perf_counter() - t0) * 1000, 2)

    all_candidates: list[Passage] = []
    for split in ("smoke", "eval"):
        for item in load_eval_input(split):
            all_candidates.extend(item["candidates"])

    t_pre = perf_counter()
    newly_cached = hybrid.prewarm_candidates(all_candidates, batch_size=32, save=True)
    prewarm_ms = round((perf_counter() - t_pre) * 1000, 2)
    print(
        f"      Encoder siap ({encoder_load_ms} ms) | newly_cached={newly_cached} "
        f"| total_cache={hybrid.cache_stats()['entries']} | prewarm={prewarm_ms} ms"
    )

    # 2. Retrieval Gold Supporting-Fact Recall@5 on smoke (10) & eval (100)
    print("[2/5] Menghitung Gold Supporting-Fact Title Recall@5 (BM25 vs Dense vs Hybrid RRF)...")
    recall_results: dict[str, Any] = {}
    for split in ("smoke", "eval"):
        hybrid.reset_cache_counters()
        bm25_rec = _compute_recall_at_k(split, bm25_retrieve, k=DEFAULT_TOP_K)
        dense_rec = _compute_recall_at_k(split, hybrid.retrieve_dense, k=DEFAULT_TOP_K)
        hybrid.reset_cache_counters()
        hybrid_rec = _compute_recall_at_k(split, hybrid.retrieve, k=DEFAULT_TOP_K)
        recall_results[split] = {
            "bm25": bm25_rec,
            "dense_minilm": dense_rec,
            "hybrid_rrf": hybrid_rec,
            "hybrid_cache_stats": hybrid.cache_stats(),
        }
        print(
            f"      [{split:5}] Recall@5 overall: "
            f"BM25={bm25_rec['splits']['overall']['recall_at_k_pct']:.2f}% "
            f"| Dense={dense_rec['splits']['overall']['recall_at_k_pct']:.2f}% "
            f"| Hybrid={hybrid_rec['splits']['overall']['recall_at_k_pct']:.2f}% "
            f"(all_gold_found: BM25={bm25_rec['splits']['overall']['all_gold_found_pct']:.1f}% -> "
            f"Hybrid={hybrid_rec['splits']['overall']['all_gold_found_pct']:.1f}%)"
        )

    # Pre-warm FLAN-T5-small reader once so back-to-back latency is fair
    print("[3/5] Memuat reader FLAN-T5-small & menjalankan Baseline BM25 vs Hybrid pada 10 soal smoke...")
    _load_reader()
    smoke_ids = load_ids(ROOT_DIR / "data" / "hotpotqa" / "smoke_ids.json")
    smoke_dataset = load_dataset(ROOT_DIR / "data" / "hotpotqa" / "smoke_input.jsonl")
    smoke_gold = load_gold("smoke")

    base_bm25_proc = make_baseline_processor(retrieve=bm25_retrieve, read=read)
    base_hybrid_proc = make_baseline_processor(retrieve=hybrid.retrieve, read=read)

    hybrid.reset_cache_counters()
    bm25_smoke_traces = [
        run_question(qid, "baseline", smoke_dataset.get(qid), base_bm25_proc)
        for qid in smoke_ids
    ]
    hybrid_smoke_traces = [
        run_question(qid, "hybrid", smoke_dataset.get(qid), base_hybrid_proc)
        for qid in smoke_ids
    ]
    smoke_cache_stats = hybrid.cache_stats()

    bm25_out = ROOT_DIR / "outputs" / "fina17-baseline-bm25-smoke.jsonl"
    hybrid_out = ROOT_DIR / "outputs" / "fina17-baseline-hybrid-smoke.jsonl"
    _write_jsonl(bm25_out, bm25_smoke_traces)
    _write_jsonl(hybrid_out, hybrid_smoke_traces)

    baseline_eval = {
        "baseline_bm25_warm": evaluate_mode(smoke_gold, index_by_id(bm25_smoke_traces), smoke_ids),
        "baseline_hybrid_warm": evaluate_mode(smoke_gold, index_by_id(hybrid_smoke_traces), smoke_ids),
    }
    if FINA09_BASELINE_SMOKE.exists():
        fina09_map = index_by_id(load_records(str(FINA09_BASELINE_SMOKE)))
        baseline_eval["fina09_baseline_ref"] = evaluate_mode(smoke_gold, fina09_map, smoke_ids)

    print(format_markdown_table(baseline_eval))

    # 4. Controlled Multi-Hop Recreate (BM25) vs Hybrid (RRF) on 4 verified smoke cases
    print("[4/5] Menjalankan perbandingan terkontrol Multi-Hop Recreate vs Hybrid pada 4 soal smoke terverifikasi...")
    classify, classifier_source = _load_smoke_classifier()
    bridge_data = json.loads(BRIDGE_SMOKE_JSON.read_text(encoding="utf-8"))
    verified_decomps: dict[str, tuple[str, str]] = {
        case["id"]: (case["q1"], case["q2_template"]) for case in bridge_data["cases"]
    }
    verified_decomps.update(
        {
            "5abf08985542997719eab625": (
                "When was Circus Diablo formed?",
                "When was Magic Dirt formed?",
            ),
            "5a711ef85542994082a3e5ac": (
                "What is the Psychiatric Institute of Washington known for?",
                "What is Howard University Hospital known for?",
            ),
        }
    )
    verified_ids = list(verified_decomps.keys())
    id_by_question = {smoke_dataset[qid]["question"]: qid for qid in verified_ids}

    def verified_decompose(question: str, qtype: str) -> DecompositionResult:
        qid = id_by_question[question]
        return DecompositionResult(
            status="ok",
            question=question,
            question_type=qtype,  # type: ignore[arg-type]
            subquestions=verified_decomps[qid],
            reason=None,
            attempts=1,
        )

    recreate_4_proc = make_full_multihop_processor(
        classify_fn=classify,
        retrieve_fn=bm25_retrieve,
        decompose_fn=verified_decompose,
        read_fn=read,
        top_k=DEFAULT_TOP_K,
    )
    hybrid_4_proc = make_full_multihop_processor(
        classify_fn=classify,
        retrieve_fn=hybrid.retrieve,
        decompose_fn=verified_decompose,
        read_fn=read,
        top_k=DEFAULT_TOP_K,
    )

    hybrid.reset_cache_counters()
    recreate_4_traces = [
        run_question(qid, "recreate", smoke_dataset.get(qid), recreate_4_proc)
        for qid in verified_ids
    ]
    hybrid_4_traces = [
        run_question(qid, "hybrid", smoke_dataset.get(qid), hybrid_4_proc)
        for qid in verified_ids
    ]
    multihop_4_cache_stats = hybrid.cache_stats()

    _write_jsonl(ROOT_DIR / "outputs" / "fina17-multihop-recreate-4ids.jsonl", recreate_4_traces)
    _write_jsonl(ROOT_DIR / "outputs" / "fina17-multihop-hybrid-4ids.jsonl", hybrid_4_traces)

    multihop_4_eval = {
        "recreate_4ids_bm25": evaluate_mode(smoke_gold, index_by_id(recreate_4_traces), verified_ids),
        "hybrid_4ids_rrf": evaluate_mode(smoke_gold, index_by_id(hybrid_4_traces), verified_ids),
    }
    print(format_markdown_table(multihop_4_eval))

    # 5. Save structured JSON summary for docs/hybrid-smoke.json & Yogi (FINA-12)
    print(f"[5/5] Menyimpan laporan terstruktur ke {report_path}...")
    report = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "task": "FINA-17",
            "hybrid_retriever": hybrid.metadata(),
            "reader": get_reader_metadata(),
            "classifier_source": classifier_source,
            "decomposer_config": "effichainqa/decomposer_config.json",
            "encoder_load_ms": encoder_load_ms,
            "candidate_prewarm_ms": prewarm_ms,
            "newly_cached_candidates": newly_cached,
        },
        "retrieval_recall_at_5": recall_results,
        "smoke_single_pass_comparison": {
            "ids": smoke_ids,
            "metrics": baseline_eval,
            "delta_hybrid_vs_bm25_warm": _compute_deltas(
                baseline_eval["baseline_bm25_warm"],
                baseline_eval["baseline_hybrid_warm"],
            ),
            "cache_stats": smoke_cache_stats,
        },
        "smoke_multihop_4ids_controlled": {
            "ids": verified_ids,
            "decomposition_source": "docs/bridge-smoke.json (2 bridge) + scripts/test_comparison.py (2 comparison)",
            "metrics": multihop_4_eval,
            "delta_hybrid_vs_recreate": _compute_deltas(
                multihop_4_eval["recreate_4ids_bm25"],
                multihop_4_eval["hybrid_4ids_rrf"],
            ),
            "cache_stats": multihop_4_cache_stats,
            "per_id_answers": [
                {
                    "id": qid,
                    "type": smoke_gold[qid]["type"],
                    "gold": smoke_gold[qid]["answer"],
                    "recreate_bm25": r["answer"],
                    "hybrid_rrf": h["answer"],
                    "recreate_latency_ms": round(r["latency_ms"], 2),
                    "hybrid_latency_ms": round(h["latency_ms"], 2),
                }
                for qid, r, h in zip(verified_ids, recreate_4_traces, hybrid_4_traces)
            ],
        },
        "full_benchmark_status": {
            "status": "queued_waiting_for_fina16_and_fina11",
            "reason": (
                "FINA-10 (recreate CLI), FINA-16 (recreate smoke gate), dan FINA-11 "
                "(benchmark utama 100 soal) belum masuk ke main saat pengukuran ini dijalankan. "
                "Sesuai urutan kerja FINA-17, run penuh multi-hop 100 soal diantrekan setelah "
                "FINA-16 lulus dan FINA-11 selesai agar angka latensi tetap konsisten."
            ),
            "next_command_after_fina11": (
                "python scripts/run_hybrid_eval.py --action full-multihop "
                "--dataset data/hotpotqa/eval_input.jsonl "
                "--ids data/hotpotqa/eval_ids.json "
                "--gold data/hotpotqa/eval_gold.jsonl "
                "--output outputs/fina17-hybrid-eval.jsonl "
                "--recreate-trace <path-to-fina11-recreate-eval.jsonl> "
                "--report-json docs/hybrid-vs-recreate-eval.json"
            ),
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[OK] Selesai! Laporan tersimpan.")


def run_full_multihop(args: argparse.Namespace) -> None:
    from effichainqa.classifier import load_classifier

    hybrid = get_default_hybrid_retriever(DEFAULT_CACHE_PATH)
    classify = load_classifier(CLASSIFIER_PATH)
    ids = load_ids(args.ids)
    dataset = load_dataset(args.dataset)

    # Pre-warm candidate embeddings before measuring hybrid inference latency
    all_candidates: list[Passage] = []
    for qid in ids:
        row = dataset.get(qid)
        if row and isinstance(row.get("candidates"), list):
            all_candidates.extend(row["candidates"])
    hybrid.prewarm_candidates(all_candidates, batch_size=32, save=True)
    hybrid.reset_cache_counters()

    proc = make_full_multihop_processor(
        classify_fn=classify,
        retrieve_fn=hybrid.retrieve,
        decompose_fn=decompose_with_fallback,
        read_fn=read,
        top_k=DEFAULT_TOP_K,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    traces: list[dict[str, Any]] = []
    error_count = 0
    with args.output.open("x", encoding="utf-8", newline="\n") as target:
        for qid in ids:
            trace = run_question(qid, "hybrid", dataset.get(qid), proc)
            traces.append(trace)
            target.write(json.dumps(trace, ensure_ascii=False) + "\n")
            if trace["status"] == "error":
                error_count += 1
    hybrid.save_cache()
    print(f"Wrote {len(traces)} hybrid traces to {args.output} ({error_count} errors)")

    if args.gold:
        gold_map = index_by_id(load_records(str(args.gold)))
        hybrid_map = index_by_id(traces)
        eval_ids = [qid for qid in ids if qid in gold_map]

        results: dict[str, Any] = {}
        deltas: dict[str, Any] | None = None
        if args.recreate_trace:
            recreate_map = index_by_id(load_records(str(args.recreate_trace)))
            if args.intersection:
                eval_ids = [
                    qid
                    for qid in eval_ids
                    if not is_empty_or_failed(recreate_map.get(qid))
                    and not is_empty_or_failed(hybrid_map.get(qid))
                ]
            results["recreate"] = evaluate_mode(gold_map, recreate_map, eval_ids)
            results["hybrid"] = evaluate_mode(gold_map, hybrid_map, eval_ids)
            deltas = _compute_deltas(results["recreate"], results["hybrid"])
        else:
            results["hybrid"] = evaluate_mode(gold_map, hybrid_map, eval_ids)

        print(format_markdown_table(results))
        if args.report_json:
            payload = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "evaluated_ids_count": len(eval_ids),
                "intersection_only": bool(args.intersection),
                "hybrid_config": hybrid.metadata(),
                "metrics": results,
                "delta_hybrid_vs_recreate": deltas,
            }
            args.report_json.parent.mkdir(parents=True, exist_ok=True)
            args.report_json.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(f"Saved comparison report to {args.report_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description="FINA-17 Hybrid Retrieval evaluation runner")
    parser.add_argument(
        "--action",
        choices=("smoke-and-retrieval", "full-multihop"),
        default="smoke-and-retrieval",
    )
    parser.add_argument("--dataset", type=Path, default=ROOT_DIR / "data" / "hotpotqa" / "eval_input.jsonl")
    parser.add_argument("--ids", type=Path, default=ROOT_DIR / "data" / "hotpotqa" / "eval_ids.json")
    parser.add_argument("--gold", type=Path, default=ROOT_DIR / "data" / "hotpotqa" / "eval_gold.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "outputs" / "fina17-hybrid-eval.jsonl")
    parser.add_argument("--recreate-trace", type=Path, default=None)
    parser.add_argument("--intersection", action="store_true")
    parser.add_argument("--report-json", type=Path, default=ROOT_DIR / "docs" / "hybrid-smoke.json")
    args = parser.parse_args()

    if args.action == "smoke-and-retrieval":
        run_smoke_and_retrieval(args.report_json)
    else:
        run_full_multihop(args)


if __name__ == "__main__":
    main()
