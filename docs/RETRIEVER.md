# Dokumentasi BM25 Retriever (FINA-5)

## Konfigurasi Top-K Tetap (`k = 5`)
Nilai default mode inti ditetapkan **`DEFAULT_TOP_K = 5`** per pemanggilan `retrieve()` (dari 10 kandidat resmi per soal HotpotQA FullWiki) dan digunakan secara seragam di seluruh mode (`baseline`, `recreate`, maupun `hybrid`) agar perbandingan antar-jalur tetap setara:
1. **Cakupan Multi-Hop:** Soal HotpotQA membutuhkan minimal 2 dokumen pendukung (*supporting facts*). Memilih `k = 5` memberikan ruang yang cukup untuk menangkap dokumen relevan pada setiap tahap pencarian tanpa memotong bukti penting.
2. **Efisiensi & Kesetaraan Konteks Reader:** Memangkas 50% kandidat (dari 10 menjadi 5 passage per pencarian) mengurangi noise distraktor. Pada jalur multi-hop (`bridge` dan `comparison`), passage hasil beberapa tahap pencarian digabungkan dan dideduplikasi berdasarkan `(title, text)`, lalu konteks akhir yang masuk ke modul *reader* tetap dibatasi ke **batas token maksimum yang sama dengan mode baseline** (mengikuti batas panjang input yang ditetapkan modul *reader*) sehingga anggaran konteks antar-mode tetap setara.
3. **Konsistensi:** Semua fungsi menggunakan BM25Okapi deterministik (`k1=1.5`, `b=0.75`) dengan deduplikasi passage identik dan *tie-breaker* berbasis indeks asli.

## Contoh Pemanggilan untuk Tim (FINA-7, FINA-8, FINA-9)
Seluruh jalur wajib menggunakan nilai `DEFAULT_TOP_K` (`k = 5`) yang sama pada setiap pemanggilan `retrieve()`:

```python
from effichainqa.retriever import retrieve, DEFAULT_TOP_K

# 1. Jalur Baseline (langsung pakai pertanyaan asli)
top_passages = retrieve(question, candidates, k=DEFAULT_TOP_K)

# 2. Jalur Bridge (2 tahap berurutan, masing-masing memakai k=DEFAULT_TOP_K)
hop1_passages = retrieve(sub_q1, candidates, k=DEFAULT_TOP_K)
# ... reader menghasilkan intermediate_answer ...
hop2_query = f"{sub_q2} {intermediate_answer}"
hop2_passages = retrieve(hop2_query, candidates, k=DEFAULT_TOP_K)

# 3. Jalur Comparison (2 subpertanyaan independen, masing-masing memakai k=DEFAULT_TOP_K)
entity1_passages = retrieve(sub_q1, candidates, k=DEFAULT_TOP_K)
entity2_passages = retrieve(sub_q2, candidates, k=DEFAULT_TOP_K)