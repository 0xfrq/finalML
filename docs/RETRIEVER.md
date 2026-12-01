# Dokumentasi BM25 Retriever (FINA-5)

## Konfigurasi Top-K Tetap (`k = 5`)
Nilai default mode inti ditetapkan **`DEFAULT_TOP_K = 5`** (dari 10 kandidat resmi per soal HotpotQA FullWiki) dengan pertimbangan:
1. **Cakupan Multi-Hop:** Soal HotpotQA membutuhkan minimal 2 dokumen pendukung (*supporting facts*). Memilih `k = 5` memberikan ruang yang cukup untuk menangkap kedua dokumen pada jalur *bridge* maupun *comparison* tanpa memotong bukti penting.
2. **Efisiensi Konteks Reader:** Memangkas 50% kandidat (dari 10 menjadi 5) mengurangi noise distraktor dan menjaga panjang input tetap hemat untuk SLM reader.
3. **Konsistensi:** Semua fungsi menggunakan BM25Okapi deterministik (`k1=1.5`, `b=0.75`) dengan deduplikasi passage identik dan *tie-breaker* berbasis indeks asli.

## Contoh Pemanggilan untuk Tim (FINA-7, FINA-8, FINA-9)

```python
from effichainqa.retriever import retrieve, DEFAULT_TOP_K

# 1. Jalur Baseline (langsung pakai pertanyaan asli)
top_passages = retrieve(question, candidates, k=DEFAULT_TOP_K)

# 2. Jalur Bridge (2 tahap berurutan)
hop1_passages = retrieve(sub_q1, candidates, k=3)
# ... reader menghasilkan intermediate_answer ...
hop2_query = f"{sub_q2} {intermediate_answer}"
hop2_passages = retrieve(hop2_query, candidates, k=3)

# 3. Jalur Comparison (2 subpertanyaan independen)
entity1_passages = retrieve(sub_q1, candidates, k=3)
entity2_passages = retrieve(sub_q2, candidates, k=3)