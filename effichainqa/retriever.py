import math
import re
from collections import Counter
from typing import Any, Dict, List
from effichainqa.contracts import Passage

DEFAULT_TOP_K = 5
_TOKEN_RE = re.compile(r"\w+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _extract_fields(item: Any) -> Dict[str, Any]:
    if isinstance(item, dict):
        return {
            "title": str(item.get("title", "")),
            "text": str(item.get("text", "")),
        }
    return {
        "title": str(getattr(item, "title", "")),
        "text": str(getattr(item, "text", "")),
    }


def retrieve(
    query: str,
    candidates: list[Passage],
    k: int = DEFAULT_TOP_K,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[Passage]:
    """
    Mengurutkan kandidat passage menggunakan BM25Okapi dan mengembalikan top-k.
    Output selalu mengikuti kontrak Passage: {title, text, score}.
    """
    if not candidates or k <= 0:
        return []

    # 1. Normalisasi & deduplikasi passage identik (title + text) agar tidak memboroskan slot top-k
    unique_docs: List[Dict[str, Any]] = []
    seen = set()
    for cand in candidates:
        doc = _extract_fields(cand)
        key = (doc["title"].strip(), doc["text"].strip())
        if key not in seen:
            seen.add(key)
            unique_docs.append(doc)

    n_docs = len(unique_docs)
    if n_docs == 0:
        return []

    # 2. Tokenisasi (gabungkan title + text karena entitas HotpotQA sering ada di judul)
    tokenized_docs = [_tokenize(f"{d['title']} {d['text']}") for d in unique_docs]
    doc_lens = [len(toks) for toks in tokenized_docs]
    avgdl = sum(doc_lens) / n_docs if n_docs > 0 else 0.0
    query_tokens = _tokenize(query)

    # Jika query kosong atau semua dokumen kosong, kembalikan top-k dengan skor 0.0 secara deterministik
    if not query_tokens or avgdl == 0.0:
        return [
            {"title": d["title"], "text": d["text"], "score": 0.0}
            for d in unique_docs[:k]
        ]

    # 3. Hitung document frequency (DF) dan IDF (Okapi BM25+ non-negative)
    df: Counter = Counter()
    tf_list: List[Counter] = []
    for toks in tokenized_docs:
        tf = Counter(toks)
        tf_list.append(tf)
        for term in tf.keys():
            df[term] += 1

    idf = {
        term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
        for term, freq in df.items()
    }

    # 4. Hitung skor BM25 untuk setiap dokumen
    scored = []
    for idx, (doc, tf, dl) in enumerate(zip(unique_docs, tf_list, doc_lens)):
        score = 0.0
        for q_term in query_tokens:
            if q_term not in tf:
                continue
            freq = tf[q_term]
            term_idf = idf.get(q_term, 0.0)
            denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
            score += term_idf * (freq * (k1 + 1.0)) / denom
        # Tie-breaker deterministik: skor tertinggi -> urutan indeks asli
        scored.append((-score, idx, {
            "title": doc["title"],
            "text": doc["text"],
            "score": round(float(score), 6),
        }))

    scored.sort(key=lambda x: (x[0], x[1]))
    return [item[2] for item in scored[:k]]