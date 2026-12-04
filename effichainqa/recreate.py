"""Route an original question through the shared EffiChainQA components."""

from .baseline import make_baseline_processor
from .bridge import apply_bridge_outcome, run_bridge
from .comparison import DecomposeWithFallback, run_comparison_subquestions
from .contracts import Classify, QuestionInput, Read, ReadWithOriginal, Retrieve, TraceRecord
from .decomposer import apply_decomposition_result
from .runner import Processor


def make_recreate_processor(
    *,
    classify: Classify,
    decompose: DecomposeWithFallback,
    retrieve: Retrieve,
    read: Read,
    read_final: ReadWithOriginal | None = None,
) -> Processor:
    baseline = make_baseline_processor(retrieve=retrieve, read=read)

    def process(item: QuestionInput, trace: TraceRecord) -> None:
        question = item["question"]
        predicted_type = classify(question)
        trace["predicted_type"] = predicted_type
        result = decompose(question, predicted_type)
        if result.question_type != predicted_type:
            raise ValueError("decomposer result type does not match the classifier")
        apply_decomposition_result(trace, result)

        if not result.ok:
            try:
                baseline(item, trace)
            except Exception as exc:
                raise ValueError(f"{result.reason}; original-question fallback failed: {exc}") from exc
            return

        q1, q2 = result.subquestions
        if predicted_type == "bridge":
            outcome = run_bridge(
                question, q1, q2, item["candidates"],
                retrieve_fn=retrieve, read_fn=read, read_final_fn=read_final,
            )
            apply_bridge_outcome(trace, outcome)
        else:
            run_comparison_subquestions(
                item, (q1, q2), trace,
                retrieve_fn=retrieve, read_fn=read, read_final_fn=read_final,
            )

        if trace["answer"] is None:
            raise ValueError(trace["reason"] or f"{predicted_type} reader returned no answer")

    return process
