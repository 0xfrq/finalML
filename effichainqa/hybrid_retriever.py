"""Optional hybrid retriever combining BM25Okapi and lightweight dense embeddings via RRF.

Implements the ``Retrieve`` contract (``Callable[[str, list[Passage], int], list[Passage]]``)
so it can drop directly into ``baseline.py``, ``bridge.py``, and ``comparison.py`` while
preserving the reader, decomposer, top-k, and dataset splits.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .contracts import Passage
from .retriever import DEFAULT_TOP_K, _extract_fields, _tokenize, retrieve as bm25_retrieve

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_PATH = ROOT_DIR / "artifacts" / "fina17" / "embedding_cache.safetensors"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_EMBED_TOKENS = 256
EMBEDDING_DIM = 384
DEFAULT_RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75
MIN_SEMANTIC_SIMILARITY = 0.05

HYBRID_CONFIG: dict[str, Any] = {
    "embedding_model": EMBEDDING_MODEL_NAME,
    "embedding_revision": EMBEDDING_MODEL_REVISION,
    "embedding_dim": EMBEDDING_DIM,
    "max_embed_tokens": MAX_EMBED_TOKENS,
    "pooling": "mean",
    "l2_normalize": True,
    "bm25_k1": BM25_K1,
    "bm25_b": BM25_B,
    "rrf_k": DEFAULT_RRF_K,
    "top_k": DEFAULT_TOP_K,
}

EncodeFn = Callable[[list[str]], Any]


def _format_passage_for_embedding(title: str, text: str) -> str:
    title_clean = title.strip()
    text_clean = text.strip()
    if title_clean and text_clean:
        return f"{title_clean}. {text_clean}"
    return title_clean or text_clean


def _normalize_vector(vec: Sequence[float]) -> list[float]:
    values = [float(x) for x in vec]
    norm = math.sqrt(sum(x * x for x in values))
    if norm <= 1e-12:
        return values
    return [x / norm for x in values]


def _to_vector_list(matrix: Any) -> list[list[float]]:
    if hasattr(matrix, "detach"):
        matrix = matrix.detach().cpu().tolist()
    elif hasattr(matrix, "tolist"):
        matrix = matrix.tolist()
    return [_normalize_vector(row) for row in matrix]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _resolve_cached_revision(model_name: str, fallback: str | None = None) -> str | None:
    if fallback:
        return fallback
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model_name, "config.json")
        if isinstance(cached, str):
            snapshot_dir = Path(cached).parent
            if snapshot_dir.parent.name == "snapshots":
                return snapshot_dir.name
    except Exception:
        pass
    return fallback


class HybridRetriever:
    """BM25Okapi + lightweight dense bi-encoder fused with Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        *,
        model_name: str = EMBEDDING_MODEL_NAME,
        model_revision: str | None = EMBEDDING_MODEL_REVISION,
        max_length: int = MAX_EMBED_TOKENS,
        rrf_k: int = DEFAULT_RRF_K,
        bm25_k1: float = BM25_K1,
        bm25_b: float = BM25_B,
        cache_path: Path | str | None = DEFAULT_CACHE_PATH,
        encode_fn: EncodeFn | None = None,
    ) -> None:
        self.model_name = model_name
        self.model_revision = model_revision
        self.max_length = max_length
        self.rrf_k = rrf_k
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self._custom_encode_fn = encode_fn

        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str | None = None
        self._lock = threading.Lock()

        self._cache: dict[str, list[float]] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self._dirty = False

        if self.cache_path is not None and self.cache_path.exists():
            self.load_cache(self.cache_path)

    def _cache_key(self, title: str, text: str) -> str:
        payload = f"{self.model_name}\0{self.max_length}\0{title.strip()}\n{text.strip()}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def load_cache(self, path: Path | None = None) -> int:
        target = Path(path) if path is not None else self.cache_path
        if target is None or not target.exists():
            return 0
        if target.suffix == ".json":
            raw = json.loads(target.read_text(encoding="utf-8"))
            loaded = {str(k): _normalize_vector(v) for k, v in raw.items()}
        else:
            from safetensors.torch import load_file

            tensors = load_file(str(target))
            loaded = {k: v.detach().cpu().float().tolist() for k, v in tensors.items()}
        self._cache.update(loaded)
        self._dirty = False
        return len(loaded)

    def save_cache(self, path: Path | None = None) -> Path | None:
        target = Path(path) if path is not None else self.cache_path
        if target is None or not self._cache:
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix == ".json":
            target.write_text(json.dumps(self._cache), encoding="utf-8")
        else:
            import torch
            from safetensors.torch import save_file

            tensors = {
                k: torch.tensor(v, dtype=torch.float32)
                for k, v in self._cache.items()
            }
            save_file(tensors, str(target))
        self._dirty = False
        return target

    def cache_stats(self) -> dict[str, Any]:
        total = self.cache_hits + self.cache_misses
        return {
            "entries": len(self._cache),
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "hit_rate": round(self.cache_hits / total, 4) if total > 0 else 0.0,
            "cache_path": str(self.cache_path) if self.cache_path is not None else None,
        }

    def reset_cache_counters(self) -> None:
        self.cache_hits = 0
        self.cache_misses = 0

    def _load_encoder(self) -> tuple[Any, Any, str]:
        if self._tokenizer is not None and self._model is not None and self._device is not None:
            return self._tokenizer, self._model, self._device

        with self._lock:
            if self._tokenizer is not None and self._model is not None and self._device is not None:
                return self._tokenizer, self._model, self._device

            import torch
            from transformers import AutoModel, AutoTokenizer

            device = "cuda" if torch.cuda.is_available() else "cpu"
            kwargs: dict[str, Any] = {}
            if self.model_revision:
                kwargs["revision"] = self.model_revision

            tokenizer = AutoTokenizer.from_pretrained(self.model_name, **kwargs)
            model = AutoModel.from_pretrained(self.model_name, **kwargs)
            model.to(device)
            model.eval()

            self._tokenizer = tokenizer
            self._model = model
            self._device = device
            if not self.model_revision:
                self.model_revision = _resolve_cached_revision(
                    self.model_name,
                    getattr(model.config, "_commit_hash", None),
                )
            return self._tokenizer, self._model, self._device

    def encode(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        if self._custom_encode_fn is not None:
            return _to_vector_list(self._custom_encode_fn(texts))

        import torch
        import torch.nn.functional as F

        tokenizer, model, device = self._load_encoder()
        vectors: list[list[float]] = []

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            with torch.no_grad():
                outputs = model(**encoded)
            token_embeddings = outputs.last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
            summed = torch.sum(token_embeddings * mask, dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            pooled = F.normalize(summed / counts, p=2, dim=1)
            vectors.extend(pooled.detach().cpu().float().tolist())

        return vectors

    def _get_candidate_embeddings(
        self,
        unique_docs: list[dict[str, str]],
        batch_size: int = 32,
    ) -> list[list[float]]:
        keys = [self._cache_key(d["title"], d["text"]) for d in unique_docs]
        missing_indices: list[int] = []
        missing_texts: list[str] = []

        for idx, (doc, key) in enumerate(zip(unique_docs, keys)):
            if key in self._cache:
                self.cache_hits += 1
            else:
                self.cache_misses += 1
                missing_indices.append(idx)
                missing_texts.append(_format_passage_for_embedding(doc["title"], doc["text"]))

        if missing_texts:
            new_vecs = self.encode(missing_texts, batch_size=batch_size)
            for idx, vec in zip(missing_indices, new_vecs):
                self._cache[keys[idx]] = vec
            self._dirty = True

        return [self._cache[key] for key in keys]

    def prewarm_candidates(
        self,
        candidates: Sequence[Passage],
        batch_size: int = 32,
        save: bool = True,
    ) -> int:
        """Pre-encode and cache unique candidate passages; returns number of newly encoded docs."""
        unique_docs = self._deduplicate(candidates)
        if not unique_docs:
            return 0
        before_misses = self.cache_misses
        self._get_candidate_embeddings(unique_docs, batch_size=batch_size)
        newly_encoded = self.cache_misses - before_misses
        if save and self._dirty and self.cache_path is not None:
            self.save_cache()
        return newly_encoded

    @staticmethod
    def _deduplicate(candidates: Sequence[Passage]) -> list[dict[str, str]]:
        unique_docs: list[dict[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for cand in candidates:
            doc = _extract_fields(cand)
            key = (doc["title"].strip(), doc["text"].strip())
            if key not in seen:
                seen.add(key)
                unique_docs.append(doc)
        return unique_docs

    def retrieve_dense(
        self,
        query: str,
        candidates: list[Passage],
        k: int = DEFAULT_TOP_K,
    ) -> list[Passage]:
        """Dense-only cosine retrieval using the cached lightweight embedding model."""
        if not candidates or k <= 0:
            return []
        unique_docs = self._deduplicate(candidates)
        if not unique_docs:
            return []

        if not _tokenize(query) or all(
            not _format_passage_for_embedding(d["title"], d["text"]) for d in unique_docs
        ):
            return [
                {"title": d["title"], "text": d["text"], "score": 0.0}
                for d in unique_docs[:k]
            ]

        cand_vecs = self._get_candidate_embeddings(unique_docs)
        query_vec = self.encode([query.strip()])[0]

        scored = []
        for idx, (doc, cvec) in enumerate(zip(unique_docs, cand_vecs)):
            sim = float(_dot(query_vec, cvec))
            scored.append(
                (
                    -sim,
                    idx,
                    {
                        "title": doc["title"],
                        "text": doc["text"],
                        "score": round(sim, 6),
                    },
                )
            )
        scored.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in scored[:k]]

    def retrieve(
        self,
        query: str,
        candidates: list[Passage],
        k: int = DEFAULT_TOP_K,
    ) -> list[Passage]:
        """Fuse BM25Okapi and lightweight dense rankings with Reciprocal Rank Fusion."""
        if not candidates or k <= 0:
            return []

        unique_docs = self._deduplicate(candidates)
        n_docs = len(unique_docs)
        if n_docs == 0:
            return []

        query_tokens = _tokenize(query)
        all_empty = all(
            not _format_passage_for_embedding(d["title"], d["text"]) for d in unique_docs
        )
        if not query_tokens or all_empty:
            return [
                {"title": d["title"], "text": d["text"], "score": 0.0}
                for d in unique_docs[:k]
            ]

        # 1. Full BM25 ranking over all deduplicated candidates (exact parity with retriever.py)
        bm25_input: list[Passage] = [
            {"title": d["title"], "text": d["text"], "score": None} for d in unique_docs
        ]
        bm25_ranked = bm25_retrieve(
            query,
            bm25_input,
            k=n_docs,
            k1=self.bm25_k1,
            b=self.bm25_b,
        )

        bm25_rank_map: dict[tuple[str, str], int] = {}
        bm25_score_map: dict[tuple[str, str], float] = {}
        positive_bm25 = 0
        for pos, item in enumerate(bm25_ranked, start=1):
            key = (item["title"].strip(), item["text"].strip())
            score = float(item["score"] or 0.0)
            bm25_score_map[key] = score
            if score > 0.0:
                positive_bm25 += 1
                bm25_rank_map[key] = pos
            else:
                # Tied worst rank so 0.0-score distractors do not get positional RRF bias
                bm25_rank_map[key] = n_docs

        # 2. Dense cosine similarity ranking using cached candidate embeddings
        cand_vecs = self._get_candidate_embeddings(unique_docs)
        query_vec = self.encode([query.strip()])[0]
        dense_sims = [float(_dot(query_vec, cvec)) for cvec in cand_vecs]
        dense_order = sorted(range(n_docs), key=lambda idx: (-dense_sims[idx], idx))
        dense_rank_map = {idx: rank for rank, idx in enumerate(dense_order, start=1)}

        # 3. Reciprocal Rank Fusion
        max_sim = max(dense_sims) if dense_sims else 0.0
        scored = []
        for idx, doc in enumerate(unique_docs):
            key = (doc["title"].strip(), doc["text"].strip())
            b_rank = bm25_rank_map[key]
            b_score = bm25_score_map[key]
            d_rank = dense_rank_map[idx]
            d_sim = dense_sims[idx]

            if positive_bm25 > 0:
                rrf_score = (1.0 / (self.rrf_k + b_rank)) + (1.0 / (self.rrf_k + d_rank))
            elif max_sim > MIN_SEMANTIC_SIMILARITY:
                rrf_score = 1.0 / (self.rrf_k + d_rank)
            else:
                # Zero lexical match and near-zero semantic similarity -> zero evidence
                rrf_score = 0.0

            scored.append(
                (
                    -rrf_score,
                    -d_sim,
                    -b_score,
                    idx,
                    {
                        "title": doc["title"],
                        "text": doc["text"],
                        "score": round(float(rrf_score), 6),
                    },
                )
            )

        scored.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        return [item[4] for item in scored[:k]]

    def metadata(self) -> dict[str, Any]:
        torch_version: str | None = None
        transformers_version: str | None = None
        try:
            import torch
            import transformers

            torch_version = torch.__version__
            transformers_version = transformers.__version__
        except ImportError:
            pass

        revision = self.model_revision or _resolve_cached_revision(self.model_name)
        return {
            "embedding_model": self.model_name,
            "embedding_revision": revision,
            "embedding_dim": EMBEDDING_DIM,
            "max_embed_tokens": self.max_length,
            "pooling": "mean",
            "l2_normalize": True,
            "bm25_k1": self.bm25_k1,
            "bm25_b": self.bm25_b,
            "rrf_k": self.rrf_k,
            "top_k": DEFAULT_TOP_K,
            "device": self._device or "unloaded",
            "torch_version": torch_version,
            "transformers_version": transformers_version,
            "cache": self.cache_stats(),
        }


_DEFAULT_HYBRID: HybridRetriever | None = None
_DEFAULT_LOCK = threading.Lock()


def get_default_hybrid_retriever(
    cache_path: Path | str | None = DEFAULT_CACHE_PATH,
) -> HybridRetriever:
    global _DEFAULT_HYBRID
    if _DEFAULT_HYBRID is None:
        with _DEFAULT_LOCK:
            if _DEFAULT_HYBRID is None:
                _DEFAULT_HYBRID = HybridRetriever(cache_path=cache_path)
    return _DEFAULT_HYBRID


def reset_default_hybrid_retriever() -> None:
    global _DEFAULT_HYBRID
    with _DEFAULT_LOCK:
        _DEFAULT_HYBRID = None


def hybrid_retrieve(
    query: str,
    candidates: list[Passage],
    k: int = DEFAULT_TOP_K,
) -> list[Passage]:
    """Drop-in ``Retrieve`` function combining BM25Okapi and MiniLM embeddings via RRF."""
    return get_default_hybrid_retriever().retrieve(query, candidates, k=k)


def retrieve_dense_only(
    query: str,
    candidates: list[Passage],
    k: int = DEFAULT_TOP_K,
) -> list[Passage]:
    """Dense-only retrieval helper for Recall@k ablation diagnostics."""
    return get_default_hybrid_retriever().retrieve_dense(query, candidates, k=k)


def get_hybrid_metadata() -> dict[str, Any]:
    """Return embedding configuration, RRF parameters, and candidate cache stats."""
    retriever = get_default_hybrid_retriever()
    retriever._load_encoder()
    return retriever.metadata()
