"""FINA-11: Benchmark baseline vs recreate on the 100 locked HotpotQA eval IDs.

Runs both ``baseline`` (single-pass BM25 + FLAN-T5-small) and ``recreate``
(classifier + Qwen2.5-1.5B decomposer + bridge/comparison RecomposeNet + BM25 +
FLAN-T5-small) on ``data/hotpotqa/eval_ids.json``, saves per-ID trace JSONLs,
prediction JSONLs, full metadata/device/commit info, scorer tables, and per-ID
change analysis to ``docs/fina11-benchmark.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

EVAL_INPUT = ROOT_DIR / "data" / "hotpotqa" / "eval_input.jsonl"
EVAL_IDS = ROOT_DIR / "data" / "hotpotqa" / "eval_ids.json"
EVAL_GOLD = ROOT_DIR / "data" / "hotpotqa" / "eval_gold.jsonl"
CLASSIFIER_PATH = ROOT_DIR / "artifacts" / "fina04" / "classifier.joblib"

BASELINE_TRACE_OUT = ROOT_DIR / "outputs" / "fina11-baseline-eval.jsonl"
RECREATE_TRACE_OUT = ROOT_DIR / "outputs" / "fina11-recreate-eval.jsonl"
BASELINE_PREDS_OUT = ROOT_DIR / "outputs" / "fina11-preds-baseline.jsonl"
RECREATE_PREDS_OUT = ROOT_DIR / "outputs" / "fina11-preds-recreate.jsonl"
REPORT_JSON_OUT = ROOT_DIR / "docs" / "fina11-benchmark.json"


def _git_info() -> dict[str, Any]:
    def _run(args: list[str]) -> str | None:
        try:
            proc = subprocess.run(
                args,
                cwd=str(ROOT_DIR),
                capture_output=True,
                text=True,
                check=True,
            )
            return proc.stdout.strip()
        except Exception:
            return None

    status_out = _run(["git", "status", "--porcelain"])
    return {
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "short_commit": _run(["git", "rev-parse", "--short", "HEAD"]),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(status_out) if status_out is not None else None,
    }


def _hardware_info(torch_mod: Any) -> dict[str, Any]:
    cuda_available = bool(torch_mod.cuda.is_available())
    gpu_name = torch_mod.cuda.get_device_name(0) if cuda_available else None
    vram_mb = (
        round(torch_mod.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1)
        if cuda_available
        else None
    )
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
        "cuda_available": cuda_available,
        "cuda_version": getattr(torch_mod.version, "cuda", None),
        "gpu_name": gpu_name,
        "gpu_vram_mb": vram_mb,
    }


def _load_existing_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _write_preds_from_traces(traces: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as target:
        for row in traces:
            failed = (
                row.get("status") == "error"
                or row.get("answer") is None
                or not str(row.get("answer", "")).strip()
            )
            pred_row = {
                "_id": row["id"],
                "prediction": "" if row.get("answer") is None else str(row["answer"]),
                "failed": failed,
                "status": row.get("status"),
                "latency_ms": round(float(row.get("latency_ms", 0.0)), 4),
            }
            target.write(json.dumps(pred_row, ensure_ascii=False) + "\n")


def _categorize_fallback_reason(reason: str | None) -> str:
    if not reason:
        return "none"
    low = reason.lower()
    if "q2 must be a wh-question" in low:
        return "bridge_q2_not_wh"
    if "placeholder" in low:
        return "bridge_placeholder_error"
    if "target different entities" in low:
        return "comparison_same_entity"
    if "must name an entity" in low:
        return "comparison_missing_entity"
    if "hop1 reader returned no usable answer" in low:
        return "bridge_hop1_empty"
    if "missing_evidence" in low:
        return "comparison_missing_evidence"
    if "generation failed" in low:
        return "decomposer_generation_error"
    if "decomposition fallback" in low:
        return "decomposition_other"
    return "other"


def _compute_deltas(base: dict[str, Any], rec: dict[str, Any]) -> dict[str, Any]:
    deltas: dict[str, Any] = {}
    for split in ("overall", "bridge", "comparison"):
        if split in base and split in rec:
            b, r = base[split], rec[split]
            b_lat = b.get("median_latency_ms")
            r_lat = r.get("median_latency_ms")
            deltas[split] = {
                "delta_em": round(r["em"] - b["em"], 2),
                "delta_f1": round(r["f1"] - b["f1"], 2),
                "delta_failed": r["failed"] - b["failed"],
                "delta_median_latency_ms": (
                    round(r_lat - b_lat, 2)
                    if isinstance(b_lat, (int, float)) and isinstance(r_lat, (int, float))
                    else None
                ),
            }
    return deltas


def _run_mode_incremental(
    mode: str,
    ids: list[str],
    dataset: dict[str, dict[str, object]],
    process: Any,
    output_path: Path,
    *,
    resume: bool,
    deadline_monotonic: float | None,
    log_every: int = 5,
) -> tuple[list[dict[str, Any]], bool]:
    from effichainqa.runner import run_question

    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing = _load_existing_jsonl(output_path) if resume else []
    done_ids = [row["id"] for row in existing]
    if existing and done_ids != ids[: len(done_ids)]:
        raise ValueError(
            f"{output_path}: existing prefix IDs do not match locked eval_ids.json"
        )

    traces = list(existing)
    start_idx = len(traces)
    file_mode = "a" if (resume and start_idx > 0) else "w"
    completed_all = True

    with output_path.open(file_mode, encoding="utf-8", newline="\n") as target:
        for idx in range(start_idx, len(ids)):
            if deadline_monotonic is not None and perf_counter() >= deadline_monotonic:
                print(
                    f"[{mode}] Time budget reached after {idx}/{len(ids)} questions; "
                    "stopping cleanly for partial intersection report."
                )
                completed_all = False
                break

            qid = ids[idx]
            trace = run_question(qid, mode, dataset.get(qid), process)  # type: ignore[arg-type]
            traces.append(trace)
            target.write(json.dumps(trace, ensure_ascii=False) + "\n")
            target.flush()

            done_now = idx + 1
            if done_now == 1 or done_now % log_every == 0 or done_now == len(ids):
                print(
                    f"[{mode:8}] {done_now:3d}/{len(ids)} | id={qid} | "
                    f"type={trace['predicted_type']} | status={trace['status']:8} | "
                    f"lat={trace['latency_ms']:.1f} ms | ans={trace['answer']!r}",
                    flush=True,
                )

    return traces, completed_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FINA-11 100-question benchmark.")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--resume", action="store_true", help="Resume from existing trace prefix")
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument("--time-budget-minutes", type=float, default=None)
    parser.add_argument("--baseline-out", type=Path, default=BASELINE_TRACE_OUT)
    parser.add_argument("--recreate-out", type=Path, default=RECREATE_TRACE_OUT)
    parser.add_argument("--report-json", type=Path, default=REPORT_JSON_OUT)
    args = parser.parse_args()

    import joblib
    import sklearn
    import torch
    import transformers

    chosen_device = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    os.environ["DECOMPOSER_DEVICE"] = chosen_device

    from effichainqa.baseline import make_baseline_processor
    from effichainqa.classifier import load_classifier
    from effichainqa.decomposer import (
        _get_default_decomposer,
        decompose_with_fallback,
        decomposer_metadata,
        reset_default_decomposer,
    )
    from effichainqa.reader import _load_reader, get_reader_metadata, read
    from effichainqa.recreate import make_recreate_processor
    from effichainqa.retriever import DEFAULT_TOP_K, retrieve
    from effichainqa.runner import load_dataset, load_ids
    from eval.scorer import (
        compute_exact,
        compute_f1,
        evaluate_mode,
        format_markdown_table,
        index_by_id,
        is_empty_or_failed,
        load_records,
    )

    reset_default_decomposer()

    ids = load_ids(EVAL_IDS)
    if args.max_questions is not None:
        ids = ids[: args.max_questions]
    dataset = load_dataset(EVAL_INPUT)
    gold_map = index_by_id(load_records(str(EVAL_GOLD)))

    print(
        f"[FINA-11] Starting benchmark on {len(ids)} locked IDs | "
        f"device={chosen_device} | torch={torch.__version__} | cuda={torch.cuda.is_available()}",
        flush=True,
    )

    # Eagerly load all models before timing questions so question #1 latency is clean
    t_load = perf_counter()
    classify = load_classifier(CLASSIFIER_PATH)
    _load_reader()
    t_reader_ms = round((perf_counter() - t_load) * 1000, 2)

    t_dec = perf_counter()
    default_decomposer = _get_default_decomposer()
    default_decomposer._generate.load()  # type: ignore[attr-defined]
    t_decomposer_ms = round((perf_counter() - t_dec) * 1000, 2)
    print(
        f"[FINA-11] Models ready | classifier+reader={t_reader_ms} ms | "
        f"decomposer({decomposer_metadata()['device']})={t_decomposer_ms} ms",
        flush=True,
    )

    deadline = (
        perf_counter() + args.time_budget_minutes * 60.0
        if args.time_budget_minutes is not None
        else None
    )

    baseline_proc = make_baseline_processor(retrieve=retrieve, read=read)
    recreate_proc = make_recreate_processor(
        classify=classify,
        decompose=decompose_with_fallback,
        retrieve=retrieve,
        read=read,
    )

    # 1. Run baseline on all locked IDs
    t_b0 = perf_counter()
    baseline_traces, base_complete = _run_mode_incremental(
        "baseline",
        ids,
        dataset,
        baseline_proc,
        args.baseline_out,
        resume=args.resume,
        deadline_monotonic=None,
        log_every=20,
    )
    baseline_wall_s = round(perf_counter() - t_b0, 2)
    _write_preds_from_traces(baseline_traces, BASELINE_PREDS_OUT)

    # 2. Run recreate on all locked IDs
    t_r0 = perf_counter()
    recreate_traces, rec_complete = _run_mode_incremental(
        "recreate",
        ids,
        dataset,
        recreate_proc,
        args.recreate_out,
        resume=args.resume,
        deadline_monotonic=deadline,
        log_every=5,
    )
    recreate_wall_s = round(perf_counter() - t_r0, 2)
    _write_preds_from_traces(recreate_traces, RECREATE_PREDS_OUT)

    # 3. Verify ID identity before computing deltas
    base_ids = [row["id"] for row in baseline_traces]
    rec_ids = [row["id"] for row in recreate_traces]
    rec_id_set = set(rec_ids)
    base_id_set = set(base_ids)

    exact_match_locked = (base_ids == ids) and (rec_ids == ids)
    common_ids = [qid for qid in ids if qid in base_id_set and qid in rec_id_set]
    if not common_ids:
        raise RuntimeError("No overlapping IDs completed between baseline and recreate")

    base_map = index_by_id(baseline_traces)
    rec_map = index_by_id(recreate_traces)

    # Verify ordered ID alignment on common_ids
    assert [base_map[qid]["id"] for qid in common_ids] == [rec_map[qid]["id"] for qid in common_ids]

    base_summary = evaluate_mode(gold_map, base_map, common_ids)
    rec_summary = evaluate_mode(gold_map, rec_map, common_ids)
    deltas = _compute_deltas(base_summary, rec_summary)

    # Intersection of non-failed IDs across both modes (equivalent to scorer --intersection)
    non_failed_common = [
        qid
        for qid in common_ids
        if not is_empty_or_failed(base_map.get(qid)) and not is_empty_or_failed(rec_map.get(qid))
    ]
    intersection_metrics = {
        "baseline": evaluate_mode(gold_map, base_map, non_failed_common),
        "recreate": evaluate_mode(gold_map, rec_map, non_failed_common),
    }

    # 4. Route, fallback, and per-ID change diagnostics
    clf_correct = {"overall": [0, 0], "bridge": [0, 0], "comparison": [0, 0]}
    status_by_type: dict[str, Counter[str]] = {
        "overall": Counter(),
        "bridge": Counter(),
        "comparison": Counter(),
    }
    fallback_categories: Counter[str] = Counter()
    changed_cases: list[dict[str, Any]] = []
    outcome_counts: Counter[str] = Counter()

    for qid in common_ids:
        g = gold_map[qid]
        g_type = str(g["type"]).lower()
        g_ans = str(g["answer"])
        b_row = base_map[qid]
        r_row = rec_map[qid]

        if r_row["predicted_type"] == g_type:
            clf_correct["overall"][0] += 1
            clf_correct[g_type][0] += 1
        clf_correct["overall"][1] += 1
        clf_correct[g_type][1] += 1

        r_status = str(r_row["status"])
        status_by_type["overall"][r_status] += 1
        status_by_type[g_type][r_status] += 1
        if r_status != "ok":
            fallback_categories[_categorize_fallback_reason(r_row.get("reason"))] += 1

        b_em = 0.0 if is_empty_or_failed(b_row) else compute_exact(str(b_row["answer"]), g_ans)
        r_em = 0.0 if is_empty_or_failed(r_row) else compute_exact(str(r_row["answer"]), g_ans)
        b_f1 = 0.0 if is_empty_or_failed(b_row) else compute_f1(str(b_row["answer"]), g_ans)
        r_f1 = 0.0 if is_empty_or_failed(r_row) else compute_f1(str(r_row["answer"]), g_ans)

        if r_em > b_em or (r_em == b_em and r_f1 > b_f1):
            change_label = "improved"
        elif r_em < b_em or (r_em == b_em and r_f1 < b_f1):
            change_label = "regressed"
        elif (b_row["answer"] or "").strip() != (r_row["answer"] or "").strip():
            change_label = "changed_same_score"
        else:
            change_label = "identical_answer"

        outcome_counts[change_label] += 1
        if change_label != "identical_answer":
            changed_cases.append(
                {
                    "id": qid,
                    "change": change_label,
                    "gold_type": g_type,
                    "predicted_type": r_row["predicted_type"],
                    "question": dataset[qid]["question"],
                    "gold_answer": g_ans,
                    "baseline_answer": b_row["answer"],
                    "recreate_answer": r_row["answer"],
                    "baseline_em": b_em,
                    "recreate_em": r_em,
                    "baseline_f1": round(b_f1, 4),
                    "recreate_f1": round(r_f1, 4),
                    "recreate_status": r_status,
                    "subquestions": r_row["subquestions"],
                    "subanswers": r_row["subanswers"],
                    "reason": r_row["reason"],
                }
            )

    report = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "task": "FINA-11",
            "git": _git_info(),
            "hardware": _hardware_info(torch),
            "packages": {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "scikit_learn": sklearn.__version__,
                "joblib": joblib.__version__,
            },
            "configs": {
                "retriever": {"algorithm": "BM25Okapi", "top_k": DEFAULT_TOP_K, "k1": 1.5, "b": 0.75},
                "reader": get_reader_metadata(),
                "decomposer": decomposer_metadata(),
                "classifier": "artifacts/fina04/classifier.joblib",
            },
            "timings": {
                "classifier_plus_reader_load_ms": t_reader_ms,
                "decomposer_load_ms": t_decomposer_ms,
                "baseline_wall_s": baseline_wall_s,
                "recreate_wall_s": recreate_wall_s,
            },
            "artifacts": {
                "baseline_trace": "outputs/fina11-baseline-eval.jsonl",
                "recreate_trace": "outputs/fina11-recreate-eval.jsonl",
                "baseline_preds": "outputs/fina11-preds-baseline.jsonl",
                "recreate_preds": "outputs/fina11-preds-recreate.jsonl",
            },
        },
        "id_verification": {
            "locked_ids_file": "data/hotpotqa/eval_ids.json",
            "locked_total": len(ids),
            "baseline_completed": len(baseline_traces),
            "recreate_completed": len(recreate_traces),
            "common_evaluated_count": len(common_ids),
            "non_failed_intersection_count": len(non_failed_common),
            "exact_id_and_order_match": exact_match_locked,
            "is_partial": not (base_complete and rec_complete and exact_match_locked),
        },
        "metrics": {
            "baseline": base_summary,
            "recreate": rec_summary,
        },
        "delta_recreate_vs_baseline": deltas,
        "intersection_metrics": intersection_metrics,
        "diagnostics": {
            "classifier_accuracy": {
                k: {
                    "correct": v[0],
                    "total": v[1],
                    "accuracy_pct": round((v[0] / v[1]) * 100, 2) if v[1] else 0.0,
                }
                for k, v in clf_correct.items()
            },
            "recreate_status_by_gold_type": {
                k: dict(v) for k, v in status_by_type.items()
            },
            "fallback_reason_categories": dict(fallback_categories),
            "per_id_change_summary": dict(outcome_counts),
            "changed_cases": changed_cases,
        },
    }

    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\n=== FINA-11 Benchmark Table (baseline vs recreate) ===")
    print(format_markdown_table({"baseline": base_summary, "recreate": rec_summary}))
    print(f"\nID verification: exact_match={exact_match_locked} | evaluated={len(common_ids)}/{len(ids)}")
    print("Deltas (recreate - baseline):", json.dumps(deltas))
    print("Recreate status:", {k: dict(v) for k, v in status_by_type.items()})
    print("Per-ID change summary:", dict(outcome_counts))
    print(f"Saved full benchmark report to {args.report_json}")


if __name__ == "__main__":
    main()
