# Eksperimen Opsional Hybrid Retrieval — BM25 + Embedding Ringan + RRF (FINA-17)

Modul `effichainqa/hybrid_retriever.py` menambahkan opsi **retrieval hybrid** yang menggabungkan peringkat **BM25Okapi** (`effichainqa/retriever.py`) dan **dense bi-encoder ringan** (`sentence-transformers/all-MiniLM-L6-v2`) menggunakan **Reciprocal Rank Fusion (RRF)** serta **cache embedding kandidat persisten**.

Komponen lain dipertahankan **100% identik** agar perbandingan tetap adil:
- **Classifier:** `artifacts/fina04/classifier.joblib` (FINA-4)
- **Decomposer:** `Qwen/Qwen2.5-1.5B-Instruct` rev `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (FINA-15)
- **Reader:** `google/flan-t5-small` rev `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab`, `max_context_tokens=400`, `max_new_tokens=16`, greedy (FINA-14)
- **Top-K:** `DEFAULT_TOP_K = 5` (FINA-5)
- **Sampel:** `data/hotpotqa/smoke_ids.json` (10 soal) & `data/hotpotqa/eval_ids.json` (100 soal)

---

## 1. Konfigurasi Embedding, RRF, dan Cache Kandidat

| Parameter | Nilai | Keterangan |
| :--- | :--- | :--- |
| `embedding_model` | `sentence-transformers/all-MiniLM-L6-v2` | Bi-encoder ringan (~22,7M param, ~87 MB, berjalan langsung lewat `transformers` tanpa paket tambahan) |
| `embedding_revision` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | Commit hash Hugging Face Hub yang di-pin |
| `embedding_dim` | `384` | Dimensi vektor |
| `max_embed_tokens` | `256` | Panjang maksimum token input MiniLM |
| `pooling` & normalisasi | `mean` + `L2 normalize` | Kesamaan kosinus = dot product |
| `bm25_k1` / `bm25_b` | `1.5` / `0.75` | Identik dengan `effichainqa/retriever.py` |
| `rrf_k` | `60` | $\text{RRF}(d) = \frac{1}{60 + r_{\text{BM25}}(d)} + \frac{1}{60 + r_{\text{dense}}(d)}$ |
| `top_k` | `5` | Seragam di seluruh mode (`baseline`, `recreate`, `hybrid`) |
| Cache kandidat | `artifacts/fina17/embedding_cache.safetensors` | Key SHA-256 `(model, max_len, title, text)` di memori + disk `safetensors` |
| Lingkungan uji | CPU, `torch 2.15.0+cpu`, `transformers 5.24.1` | 1.092 kandidat unik (`smoke` + `eval`) di-*prewarm* dalam 45,5 detik (`hit_rate = 100%` saat evaluasi) |

### Cara Pakai Drop-In (`Retrieve` Contract)
`hybrid_retrieve` mematuhi kontrak `Retrieve` di `effichainqa/contracts.py`, sehingga bisa langsung menggantikan `retrieve` di `baseline.py`, `bridge.py`, maupun `comparison.py`:

```python
from effichainqa.hybrid_retriever import hybrid_retrieve, get_hybrid_metadata
from effichainqa.retriever import DEFAULT_TOP_K

passages = hybrid_retrieve(query, candidates, DEFAULT_TOP_K)
```

---

## 2. Hasil Pengukuran yang Tersedia (Siap untuk Laporan FINA-12 / Yogi)

Seluruh hasil mentah tersimpan terstruktur di [docs/hybrid-smoke.json](hybrid-smoke.json).

### A. Kualitas Retrieval — Gold Supporting-Fact Title Recall@5 (`smoke` 10 soal & `eval` 100 soal)

| Split | Metode Retrieval | Recall@5 Overall | Recall@5 Bridge | Recall@5 Comparison | All Gold Found (%) | Median Retrieve (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `smoke` (10) | BM25 (`k=5`) | 50.00% (10/20) | 50.00% | 50.00% | 30.0% (3/10) | 1.57 |
| `smoke` (10) | Dense MiniLM (`k=5`) | 70.00% (14/20) | 70.00% | 70.00% | 50.0% (5/10) | 16.12 |
| `smoke` (10) | **Hybrid RRF (`k=5`)** | **70.00% (14/20)** | **70.00%** | **70.00%** | **50.0% (5/10)** | **22.02** |
| `eval` (100) | BM25 (`k=5`) | 51.50% (103/200) | 54.37% | 40.00% | 21.0% (21/100) | 1.51 |
| `eval` (100) | Dense MiniLM (`k=5`) | 53.00% (106/200) | 55.00% | 45.00% | 22.0% (22/100) | 21.06 |
| `eval` (100) | **Hybrid RRF (`k=5`)** | **54.50% (109/200)** | **56.88%** | **45.00%** | **24.0% (24/100)** | **22.03** |

> **Temuan kunci:** Pada 100 soal `eval`, **Hybrid RRF (54.50%) mengungguli BM25 saja (+3.00 pp) sekaligus Dense saja (+1.50 pp)** dan menaikkan proporsi soal yang kedua bukti gold-nya tertangkap di top-5 dari `21%` ke `24%`, dengan tambahan latensi retrieval hanya **~20,5 ms** (cache kandidat `hit_rate = 100%`).

### B. Single-Pass QA pada 10 Soal `smoke` (BM25 vs Hybrid RRF, Perangkat & Warm-Model Sama)

| Mode | Split | N | EM (%) | F1 (%) | Empty/Failed | Median Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `baseline_bm25_warm` | overall | 10 | 30.00 | 30.00 | 0 | 354.61 |
| `baseline_bm25_warm` | bridge | 5 | 20.00 | 20.00 | 0 | 332.65 |
| `baseline_bm25_warm` | comparison | 5 | 40.00 | 40.00 | 0 | 376.57 |
| `baseline_hybrid_warm` | overall | 10 | **40.00 (+10.00)** | **40.00 (+10.00)** | 0 | 411.15 (+56.54) |
| `baseline_hybrid_warm` | bridge | 5 | **40.00 (+20.00)** | **40.00 (+20.00)** | 0 | 480.00 (+147.35) |
| `baseline_hybrid_warm` | comparison | 5 | 40.00 (0.00) | 40.00 (0.00) | 0 | 347.38 (-29.19) |
| `fina09_baseline_ref` *(referensi FINA-9)* | overall | 10 | 30.00 | 30.00 | 0 | 1115.41 |

### C. Multi-Hop Terkontrol pada 4 Soal `smoke` Terverifikasi (`2 bridge` + `2 comparison`)

Menggunakan dekomposisi terverifikasi dari `docs/bridge-smoke.json` (`5a7db0915542990b8f503a30`, `5a8587dd5542997b5ce40000`) dan `scripts/test_comparison.py` (`5abf08985542997719eab625`, `5a711ef85542994082a3e5ac`) dengan classifier, reader, dan `k=5` identik:

| Mode | Split | N | EM (%) | F1 (%) | Empty/Failed | Median Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `recreate_4ids_bm25` | overall | 4 | 50.00 | 50.00 | 0 | 807.91 |
| `hybrid_4ids_rrf` | overall | 4 | 50.00 (0.00) | 50.00 (0.00) | 0 | 820.44 (+12.53) |

- Cache kandidat mencapai **`120/120` hits (`100%`)** di seluruh 3 tahap retrieval per soal (`hop1`, `hop2`, `original`), sehingga overhead latensi multi-hop hanya **+12,53 ms**.

---

## 3. Status Benchmark Penuh 100 Soal (`FINA-16` & `FINA-11`) — Catatan Handover ke Yogi (FINA-12)

- **Status saat ini:** `queued_waiting_for_fina16_and_fina11` (implementasi, unit test, Recall@5 pada `smoke` & `eval` 100 soal, serta pengukuran `smoke` sudah selesai; **run penuh multi-hop 100 soal `hybrid` vs `recreate` belum dieksekusi** karena saat penyelesaian FINA-17, **FINA-10 / FINA-16 (`recreate` smoke) dan FINA-11 (`recreate` benchmark utama 100 soal)** belum masuk ke `main`).
- **Mengapa diantrekan:** Sesuai aturan FINA-17, pengukuran penuh multi-hop menunggu `FINA-16` lulus dan antre setelah `FINA-11` selesai agar perbandingan `recreate` vs `hybrid` memakai ID yang sama dan angka latensi tetap konsisten.
- **Perintah siap pakai setelah `FINA-11` selesai:**

```powershell
conda activate research
python scripts/run_hybrid_eval.py `
  --action full-multihop `
  --dataset data/hotpotqa/eval_input.jsonl `
  --ids data/hotpotqa/eval_ids.json `
  --gold data/hotpotqa/eval_gold.jsonl `
  --output outputs/fina17-hybrid-eval.jsonl `
  --recreate-trace <path-ke-trace-fina11-recreate.jsonl> `
  --report-json docs/hybrid-vs-recreate-eval.json
```

---

## 4. Cara Menjalankan Unit Test & Ulang Pengukuran

```powershell
# Unit test offline (tanpa unduh model)
python -m unittest discover -s tests -p "test_*.py" -v

# Unit test pada environment Conda research (termasuk safetensors & comparison)
conda activate research
pytest tests/test_hybrid_retriever.py -v

# Jalankan ulang evaluasi Recall@5 + smoke
python scripts/run_hybrid_eval.py --action smoke-and-retrieval --report-json docs/hybrid-smoke.json
```
