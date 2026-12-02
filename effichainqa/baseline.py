"""Single-pass baseline for the shared EffiChainQA runner."""

from .contracts import QuestionInput, Read, Retrieve, TraceRecord
from .retriever import DEFAULT_TOP_K
from .runner import Processor


def make_baseline_processor(*, retrieve: Retrieve, read: Read) -> Processor:
    """Retrieve once and read the original question without intermediate hints."""

    def process(item: QuestionInput, trace: TraceRecord) -> None:
        question = item["question"]
        passages = retrieve(question, item["candidates"], DEFAULT_TOP_K)
        trace["retrievals"].append(
            {"stage": "original", "query": question, "titles": [p["title"] for p in passages]}
        )

        if not passages:
            raise ValueError("baseline retriever returned no evidence")

        answer = read(question, passages, [])
        if answer is None:
            raise ValueError("baseline reader returned no answer")
        trace["answer"] = answer

    return process
