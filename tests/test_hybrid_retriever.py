import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from effichainqa.baseline import make_baseline_processor
from effichainqa.bridge import run_bridge
from effichainqa.contracts import Passage, Retrieve
from effichainqa.decomposer import DecompositionResult
from effichainqa.hybrid_retriever import HybridRetriever
from effichainqa.retriever import DEFAULT_TOP_K
from effichainqa.runner import run_question


def _make_fake_encoder(vocab: dict[str, list[float]]):
    calls: list[list[str]] = []

    def encode(texts: list[str]) -> list[list[float]]:
        calls.append(list(texts))
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            vec = [0.0, 0.0, 0.0, 0.0]
            for keyword, weights in vocab.items():
                if keyword in lowered:
                    vec = [a + b for a, b in zip(vec, weights)]
            vectors.append(vec)
        return vectors

    return encode, calls


class TestHybridRetriever(unittest.TestCase):
    def test_contract_and_edge_cases(self):
        encode, _ = _make_fake_encoder({"alpha": [1.0, 0.0, 0.0, 0.0]})
        retriever = HybridRetriever(cache_path=None, encode_fn=encode)
        fn: Retrieve = retriever.retrieve
        self.assertTrue(callable(fn))

        self.assertEqual(retriever.retrieve("alpha", [], k=DEFAULT_TOP_K), [])
        self.assertEqual(
            retriever.retrieve(
                "alpha", [{"title": "A", "text": "alpha", "score": None}], k=0
            ),
            [],
        )

        # Duplicate passages are removed and empty query returns deterministic 0.0 scores
        dups: list[Passage] = [
            {"title": "A", "text": "alpha fact", "score": None},
            {"title": "A", "text": "alpha fact", "score": None},
            {"title": "B", "text": "beta fact", "score": None},
        ]
        res_empty_q = retriever.retrieve("   ", dups, k=5)
        self.assertEqual(len(res_empty_q), 2)
        self.assertTrue(all(p["score"] == 0.0 for p in res_empty_q))
        self.assertEqual(set(res_empty_q[0].keys()), {"title", "text", "score"})

    def test_rrf_fuses_bm25_and_dense_and_recovers_semantic_match(self):
        # Query mentions "physician" + "paris"; Doc C has both semantic & lexical signal
        vocab = {
            "physician": [1.0, 0.0, 0.0, 0.0],
            "doctor": [0.95, 0.0, 0.0, 0.0],
            "paris": [0.0, 1.0, 0.0, 0.0],
            "france": [0.0, 0.9, 0.0, 0.0],
            "football": [0.0, 0.0, 1.0, 0.0],
        }
        encode, _ = _make_fake_encoder(vocab)
        retriever = HybridRetriever(cache_path=None, encode_fn=encode, rrf_k=60)

        candidates: list[Passage] = [
            # BM25 #1 due to repeated "paris", weak dense match for "physician"
            {"title": "Paris Guide", "text": "Paris Paris Paris football stadium.", "score": None},
            # Pure semantic match: zero exact words, strong dense similarity
            {"title": "Dr Marie", "text": "A renowned doctor who worked in France.", "score": None},
            # Strong in BOTH BM25 (#2) and Dense (#1)
            {"title": "Dr Louis", "text": "A famous physician and doctor in Paris, France.", "score": None},
        ]
        results = retriever.retrieve("Who was the physician in Paris?", candidates, k=3)
        self.assertEqual([r["title"] for r in results], ["Dr Louis", "Dr Marie", "Paris Guide"])
        self.assertGreater(results[0]["score"], results[1]["score"])
        self.assertGreater(results[1]["score"], results[2]["score"])

        # Pure semantic query (zero BM25 lexical overlap, high dense cosine)
        sem_results = retriever.retrieve("doctor france", candidates[:2], k=2)
        self.assertEqual(sem_results[0]["title"], "Dr Marie")
        self.assertGreater(sem_results[0]["score"], 0.0)

        # Completely unrelated gibberish -> zero score (preserves missing-evidence guard)
        gib_results = retriever.retrieve("zzzzxxxxqqqq12345", candidates, k=2)
        self.assertTrue(all(p["score"] == 0.0 for p in gib_results))

    def test_candidate_embedding_cache_memory_and_disk_persistence(self):
        vocab = {
            "alpha": [1.0, 0.0, 0.0, 0.0],
            "beta": [0.0, 1.0, 0.0, 0.0],
            "gamma": [0.0, 0.0, 1.0, 0.0],
        }
        encode, calls = _make_fake_encoder(vocab)
        candidates: list[Passage] = [
            {"title": "Doc1", "text": "alpha info", "score": None},
            {"title": "Doc2", "text": "beta info", "score": None},
            {"title": "Doc3", "text": "gamma info", "score": None},
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            # Use safetensors when torch/safetensors are installed, else json fallback
            try:
                import safetensors.torch  # noqa: F401
                import torch  # noqa: F401

                cache_file = Path(tmpdir) / "emb_cache.safetensors"
            except ImportError:
                cache_file = Path(tmpdir) / "emb_cache.json"

            retriever = HybridRetriever(cache_path=cache_file, encode_fn=encode)
            retriever.retrieve("alpha", candidates, k=2)
            stats1 = retriever.cache_stats()
            self.assertEqual(stats1["misses"], 3)
            self.assertEqual(stats1["hits"], 0)
            self.assertEqual(stats1["entries"], 3)
            self.assertEqual(len(calls), 2)  # 1 batch for 3 candidates + 1 for query

            # Second query on same candidates must reuse all 3 cached candidate embeddings
            retriever.retrieve("beta", candidates, k=2)
            stats2 = retriever.cache_stats()
            self.assertEqual(stats2["misses"], 3)
            self.assertEqual(stats2["hits"], 3)
            self.assertEqual(len(calls), 3)  # only the new query was encoded
            self.assertEqual(calls[-1], ["beta"])

            # Persist to disk and reload into a brand-new HybridRetriever instance
            saved = retriever.save_cache()
            self.assertIsNotNone(saved)
            self.assertTrue(cache_file.exists())

            encode2, calls2 = _make_fake_encoder(vocab)
            reloaded = HybridRetriever(cache_path=cache_file, encode_fn=encode2)
            self.assertEqual(reloaded.cache_stats()["entries"], 3)
            reloaded.retrieve("gamma", candidates, k=2)
            self.assertEqual(reloaded.cache_stats()["hits"], 3)
            self.assertEqual(reloaded.cache_stats()["misses"], 0)
            self.assertEqual(len(calls2), 1)  # only the query was encoded

    def test_drop_in_compatibility_with_baseline_bridge_and_comparison(self):
        vocab = {
            "maya": [1.0, 0.0, 0.0, 0.0],
            "northport": [0.0, 1.0, 0.0, 0.0],
            "lydora": [0.0, 0.0, 1.0, 0.0],
        }
        encode, _ = _make_fake_encoder(vocab)
        retriever = HybridRetriever(cache_path=None, encode_fn=encode)
        candidates: list[Passage] = [
            {"title": "Maya Rowan", "text": "Maya Rowan was born in Northport.", "score": None},
            {"title": "Northport", "text": "Northport is a city in Lydora.", "score": None},
        ]
        item = {
            "id": "hybrid-test-01",
            "question": "In what country is the city where Maya Rowan was born?",
            "candidates": candidates,
        }

        # 1. Baseline processor with mode="hybrid"
        base_proc = make_baseline_processor(
            retrieve=retriever.retrieve,
            read=Mock(return_value="Lydora"),
        )
        base_trace = run_question(item["id"], "hybrid", item, base_proc)
        self.assertEqual(base_trace["mode"], "hybrid")
        self.assertEqual(base_trace["status"], "ok")
        self.assertEqual(base_trace["answer"], "Lydora")

        # 2. Bridge hop using hybrid retriever (reuses candidate cache across hop1/hop2/original)
        retriever.reset_cache_counters()
        bridge_read = Mock(side_effect=["Northport", "Lydora"])
        outcome = run_bridge(
            item["question"],
            "Where was Maya Rowan born?",
            "What country is {bridge} in?",
            candidates,
            retrieve_fn=retriever.retrieve,
            read_fn=bridge_read,
            k=DEFAULT_TOP_K,
        )
        self.assertEqual(outcome.status, "ok")
        self.assertEqual(outcome.answer, "Lydora")
        self.assertEqual(retriever.cache_stats()["hits"], 6)  # 3 calls x 2 cached candidates
        self.assertEqual(retriever.cache_stats()["misses"], 0)

        # 3. Comparison processor using hybrid retriever (requires torch via reader import)
        try:
            from effichainqa.comparison import make_comparison_processor
        except ModuleNotFoundError:
            return
        stub_dec = lambda q, t: DecompositionResult(
            status="ok",
            question=q,
            question_type="comparison",
            subquestions=("Where was Maya Rowan born?", "What country is Northport in?"),
            reason=None,
            attempts=1,
        )
        comp_proc = make_comparison_processor(
            decompose_fn=stub_dec,
            retrieve_fn=retriever.retrieve,
            read_fn=Mock(side_effect=["Northport", "Lydora", "Lydora"]),
        )
        comp_trace = run_question("hybrid-comp-01", "hybrid", item, comp_proc)
        self.assertEqual(comp_trace["mode"], "hybrid")
        self.assertEqual(comp_trace["status"], "ok")
        self.assertEqual(comp_trace["answer"], "Lydora")


if __name__ == "__main__":
    unittest.main()
