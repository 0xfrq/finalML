# Laporan Hasil dan Analisis Kesalahan — Reproduksi EffiChainQA (FINA-12)

[Repositori FinalML](https://github.com/0xfrq/finalML) · [Panduan demo dan paket akhir](DEMO.md) · [Benchmark GPU lanjutan](RECREATE_BENCHMARK_TUNING.md) · [Notebook workflow](../FinalML_Workflow.ipynb)

Laporan ini mencakup metodologi, benchmark historis FINA-11, benchmark GPU lanjutan pada 100 ID yang sama, verifikasi smoke FINA-16, dan eksperimen retrieval hybrid FINA-17. Empat trace historis dianalisis dari classifier hingga reader, dua bridge dan dua comparison. Hasil dibahas dalam konteks Tabel 5 paper EffiChainQA. [Roh, Kim, & Bae, 2024](https://doi.org/10.4218/etrij.2023-0355)

Dokumen akademik lengkap dalam format LaTeX tersedia di [`revised-main.tex`](../revised-main.tex), dan seluruh angka pada laporan ini dapat ditelusuri langsung ke berkas konfigurasi, prediksi, trace, dan metrik di repositori `finalML`.

---

## 1. Ringkasan Eksekutif

- **Tujuan:** Mereproduksi secara konseptual arsitektur modular EffiChainQA (`Classifier -> Decomposer -> RecomposeNet Bridge/Comparison -> Retriever -> Reader`) menggunakan model kecil dan membandingkannya secara terkontrol terhadap `baseline` single-pass pada 100 soal terkunci HotpotQA dev FullWiki ([`eval_ids.json`](../data/hotpotqa/eval_ids.json)).
- **Hasil Utama (`FINA-11`, RTX 3050 6GB CUDA, $N = 100$, `exact_id_and_order_match = True`):**
  - `baseline` mencapai **EM 27,00%** dan **F1 40,07%** (`0` gagal, median latensi **98,21 ms**).
  - `recreate` mencapai **EM 19,00%** (**$-8,00$ pp**) dan **F1 31,66%** (**$-8,41$ pp**, `1` gagal setelah normalisasi, median latensi **2.881,32 ms** atau **~29,3×** lebih lambat), dengan `60` eksekusi multi-hop penuh (`status="ok"`) dan `40` fallback ke pertanyaan asli (`status="fallback"`).
- **Benchmark GPU lanjutan (100 ID yang sama, RTX 2050 4 GB):** Recreate dengan Qwen2.5 3B dan pemilih jawaban mencapai **EM 35,00% dan F1 45,23%**, dengan 93 jalur multi-hop lengkap dan 7 fallback. Baseline dengan reader dan perangkat yang sama mencapai **EM 37,00% dan F1 47,19%**. Defisit masing-masing **2,00 dan 1,96 poin persentase**. Median latensi adalah 540,59 ms untuk baseline dan 2.439,31 ms untuk recreate. [Hasil dan artefak lengkap](RECREATE_BENCHMARK_TUNING.md)
- **Verifikasi Smoke (`FINA-16`, CPU, $N = 10$):** Baseline dan recreate v1 mencapai **EM/F1 30,00%/30,00%**. Recreate v1 memiliki `3 ok` dan `7 fallback`. Konfigurasi v2 menyelesaikan `10 ok` dengan **EM/F1 20,00%/20,00%**. Ketiga run menghasilkan jawaban pada seluruh ID. [Hasil tuning dan uji terpisah](RECREATE_TUNING.md)
- **Eksperimen Retrieval Hybrid Opsional (`FINA-17`, BM25 + MiniLM RRF $k=60$):** Meningkatkan Recall@5 pada `smoke` dari **50,00% -> 70,00%** (`+20,00 pp`) dan pada `eval` 100 soal dari **51,50% -> 54,50%** (`+3,00 pp`), serta menaikkan EM/F1 single-pass `smoke` dari **30,00% -> 40,00%** (`+56,54 ms`). Evaluasi multi-hop penuh 100 soal dicatat sebagai eksperimen lanjutan siap pakai.
- **Referensi Paper ([Roh et al., 2024, Tabel 5](https://doi.org/10.4218/etrij.2023-0355)):** Paper melaporkan **EM 44,34** (konfigurasi terbaik dengan decomposer ChatGPT, mis. `BERT–ChatGPT–DuoG`) dan **EM 34,28** (konfigurasi tanpa LLM `BERT–ONUS+L–UniG` dengan reader T5 770M) pada 7.405 soal dev dengan korpus ~37 juta paragraf Wikipedia. Perbedaan korpus, kapasitas model, dan ukuran subset membuat angka tidak dibandingkan langsung, namun selisih 10,06 poin di paper asli sejalan dengan temuan kami bahwa kualitas dekomposer dan kapasitas reader menentukan apakah multi-hop membantu atau justru memicu propagasi kesalahan.

---

## 2. Metode, Diagram Arsitektur, Model, & Konfigurasi Data

FLAN-T5-small dan Qwen memakai bobot pralatih yang dirilis publik. Proyek
menyesuaikan prompt, aturan, dan alur inferensi tanpa melatih ulang bobot
model generatif. Pelatihan proyek dilakukan pada classifier TF-IDF dan
regresi logistik untuk label bridge/comparison. Model-card FLAN-T5-small dan
Qwen2.5 1.5B mencantumkan Apache 2.0. Qwen2.5 3B memakai Qwen Research License.
[FLAN-T5-small](https://huggingface.co/google/flan-t5-small) · [Qwen2.5 1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [Qwen2.5 3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)

### 2.1 Diagram Arsitektur Pipeline

```mermaid
flowchart TD
    IN["Input Soal HotpotQA\n(id, question, <=10 kandidat passage)"]
    IN --> BASE["Mode Baseline Single-Pass\n(effichainqa/baseline.py)"]
    IN --> CLS["Classifier Tipe Pertanyaan\nTF-IDF (1,2) + LogReg\n(effichainqa/classifier.py)"]

    BASE --> RET_B["Retriever BM25Okapi top-5\n(opsional: Hybrid BM25+MiniLM RRF k=60)"]
    RET_B --> READ_B["Reader FLAN-T5-small\n(konteks <=400 tok, input <=512, output <=16)"]
    READ_B --> TRACE["TraceRecord JSONL + Prediksi\n(effichainqa/runner.py)"]

    CLS -->|"bridge / comparison"| DEC["Decomposer Qwen2.5-1.5B-Instruct\n+ Validator + 1x Repair Prompt\n(effichainqa/decomposer.py)"]
    DEC -->|"Valid (bridge)"| BR["RecomposeNet Bridge (bridge.py)\nhop-1 q1 -> a1 -> substitusi {bridge} -> hop-2 q2\nDedup prioritas: hop2 -> hop1 -> original"]
    DEC -->|"Valid (comparison)"| CMP["RecomposeNet Comparison (comparison.py)\nCabang q1 -> a1 & Cabang q2 -> a2 (independen)\nInterleaving q1, q2 lalu original"]
    DEC -->|"Gagal 2x (status=fallback)"| FB["Fallback ke Pertanyaan Asli\n(jalur baseline single-pass)"]

    BR --> RET_R["Retriever BM25Okapi top-5\n(effichainqa/retriever.py)"]
    CMP --> RET_R
    FB --> RET_R

    RET_R --> READ_R["Reader FLAN-T5-small + Supporting Hints\n(effichainqa/reader.py)"]
    READ_R --> TRACE
    TRACE --> SCORER["Evaluator HotpotQA\nEM, F1, Empty/Failed, Median Latency\n(eval/scorer.py)"]
```

### 2.2 Versi Model, Revisi Terkunci, dan Parameter

| Komponen | Model / Algoritma | Revisi / Artefak Terkunci | Parameter Utama | Berkas & Dokumentasi |
| :--- | :--- | :--- | :--- | :--- |
| **Classifier (FINA-4)** | TF-IDF + Logistic Regression (`scikit-learn 1.7.2`, `joblib 1.5.2`) | [`classifier.joblib`](../artifacts/fina04/classifier.joblib) (SHA-256 data train `133bbc98...`) | `ngram_range=(1,2)`, `min_df=2`, `sublinear_tf=True`, `solver="liblinear"`, `C=1.0`, `class_weight="balanced"`, `max_iter=1000`, `seed=42` | [`classifier.py`](../effichainqa/classifier.py), [`classifier_config.json`](../artifacts/fina04/classifier_config.json), [`CLASSIFIER.md`](CLASSIFIER.md) |
| **Decomposer (FINA-15)** | `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | Benchmark FINA-11 dan smoke historis memakai prompt `v1`, greedy (`do_sample=False`), `max_new_tokens=128`, `dtype=auto`. Konfigurasi saat ini memakai aturan pertanyaan dan prompt `v2`. | [`decomposer.py`](../effichainqa/decomposer.py), [`decomposer_config.json`](../effichainqa/decomposer_config.json), [`DECOMPOSER.md`](DECOMPOSER.md) |
| **Retriever Utama (FINA-5)** | `BM25Okapi` | Implementasi lokal deterministik | `k1=1.5`, `b=0.75`, `DEFAULT_TOP_K=5`, deduplikasi `(title, text)`, tie-breaker indeks asli | [`retriever.py`](../effichainqa/retriever.py), [`RETRIEVER.md`](RETRIEVER.md) |
| **Retriever Hybrid Opsional (FINA-17)** | `BM25Okapi` + `sentence-transformers/all-MiniLM-L6-v2` + RRF | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, cache [`embedding_cache.safetensors`](../artifacts/fina17/embedding_cache.safetensors) (`1.092` passage) | 384-dim, `max_embed_tokens=256`, mean pooling + L2 norm, RRF `k=60`, `top_k=5` | [`hybrid_retriever.py`](../effichainqa/hybrid_retriever.py), [`HYBRID.md`](HYBRID.md) |
| **Reader Bersama (FINA-14)** | `google/flan-t5-small` (77M) | `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab` | `max_context_tokens=400`, `max_input_tokens=512`, `max_new_tokens=16`, `num_beams=1`, `do_sample=False`, `float32` | [`reader.py`](../effichainqa/reader.py), [`READER.md`](READER.md) |
| **RecomposeNet & Runner** | Bridge (`hop-1 -> hop-2`), Comparison (`q1 \|\| q2`), Baseline, Runner CLI | Commit base `42a5997` + benchmark `52e46da` | Kontrak `TraceRecord` 10 field, output mode eksklusif anti-timpa | [`bridge.py`](../effichainqa/bridge.py), [`comparison.py`](../effichainqa/comparison.py), [`baseline.py`](../effichainqa/baseline.py), [`recreate.py`](../effichainqa/recreate.py), [`runner.py`](../effichainqa/runner.py) |

### 2.3 Konfigurasi Data & Perangkat

| Himpunan Data | Bridge | Comparison | Total | Sumber Berkas | Keterangan |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **Training Classifier** | 72.991 | 17.456 | 90.447 | [`train_classifier.jsonl`](../data/hotpotqa/train_classifier.jsonl) | Hanya untuk melatih classifier (`seed=42`). |
| **Evaluasi Utama (`eval`)** | 80 | 20 | 100 | [`eval_input.jsonl`](../data/hotpotqa/eval_input.jsonl), [`eval_gold.jsonl`](../data/hotpotqa/eval_gold.jsonl), [`eval_ids.json`](../data/hotpotqa/eval_ids.json) | Daftar ID terkunci dari HotpotQA dev FullWiki (`seed=42`), saling lepas dari smoke & train. |
| **Verifikasi (`smoke`)** | 5 | 5 | 10 | [`smoke_input.jsonl`](../data/hotpotqa/smoke_input.jsonl), [`smoke_gold.jsonl`](../data/hotpotqa/smoke_gold.jsonl), [`smoke_ids.json`](../data/hotpotqa/smoke_ids.json) | Untuk uji end-to-end CPU (`FINA-16`) dan uji single-pass hybrid (`FINA-17`). |

- **Catatan penting kandidat FullWiki:** Setiap soal menyediakan hingga 10 kandidat passage resmi dari field `context` HotpotQA dev FullWiki (`hotpot_dev_fullwiki_v1.json`, hasil pencarian TF-IDF resmi dataset), **bukan** pengaturan oracle `distractor`. Akibatnya, sebagian artikel *supporting facts* tidak selalu hadir di dalam 10 kandidat soal, yang tampak jelas pada pembedahan trace di Bagian 4.
- **Lingkungan Eksekusi:**
  - *Verifikasi Smoke CPU (`FINA-16`):* CPU (`OMP_NUM_THREADS=4`), Python `3.12.10`, PyTorch `2.15.0+cpu`, Transformers `5.24.1`, scikit-learn `1.7.2`.
  - *Benchmark Utama 100 Soal (`FINA-11`):* Windows 11 (`AMD64`, 16 thread CPU), **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (CUDA `12.8`), Python `3.13.17` (Conda `research`), PyTorch `2.11.0+cu128`, Transformers `5.24.1`, scikit-learn `1.7.2`, joblib `1.5.2`.

### 2.4 Perbedaan Utama terhadap Implementasi Paper (Roh et al., 2024)

| Aspek | Paper EffiChainQA ([Roh et al., 2024](https://doi.org/10.4218/etrij.2023-0355)) | Reproduksi Konseptual `finalML` | Dampak pada Interpretasi Hasil |
| :--- | :--- | :--- | :--- |
| **Korpus & Sumber Bukti** | Dump Wikipedia Desember 2021 (~37 juta paragraf) | Maks. 10 kandidat passage resmi HotpotQA dev FullWiki per soal | Ruang pencarian jauh lebih sempit sehingga baseline single-pass lebih kuat, namun artikel gold yang absen dari 10 kandidat tidak dapat dipulihkan oleh retriever lokal. |
| **Retriever** | `Contriever–ATLAS–NQ` (dense neural) | `BM25Okapi` top-5 (utama) + eksperimen opsional `Hybrid BM25 + MiniLM RRF` | BM25 deterministik dan cepat tetapi murni leksikal (Recall@5 eval 51,50%; naik ke 54,50% dengan Hybrid). |
| **Reader** | `EviQA` dan `FiD` berbasis `T5-large` (770M), di-fine-tune pada HotpotQA | `google/flan-t5-small` (77M), zero-shot tanpa fine-tuning, konteks 400 token | Kapasitas penalaran & ketahanan terhadap distraktor/hint jauh lebih rendah. |
| **Decomposer** | `ChatGPT` (few-shot) atau `ONUS+L` (dilatih pada pseudo-dekomposisi ChatGPT) | `Qwen/Qwen2.5-1.5B-Instruct` zero-shot + validator ketat + 1x repair | Memicu 40% fallback format dan sebagian drift semantik pada soal bridge. |
| **Classifier** | `BERT` fine-tuned (akurasi 98,7%) | `TF-IDF (1,2) + LogisticRegression` (akurasi 93,0% pada 100 eval) | Ringan dan deterministik di CPU, dengan 7/100 kesalahan rute pada eval. |
| **Subset Evaluasi & Perangkat** | 7.405 soal dev HotpotQA pada GPU kelas server | 100 soal dev terkunci (80 bridge, 20 comparison) pada GPU laptop RTX 3050 6GB | Memberikan bukti terkontrol atas pengaruh relatif multi-hop, bukan replikasi absolut angka paper. |

---

## 3. Hasil Eksperimen dan Referensi Paper

### 3.1 Verifikasi Smoke Set pada CPU (`FINA-16`, $N = 10$)

Sumber: [`fina16-baseline-verified.jsonl`](../outputs/fina16-baseline-verified.jsonl), [`fina16-recreate-smoke.jsonl`](../outputs/fina16-recreate-smoke.jsonl), diverifikasi dengan [`check_smoke_traces.py`](../scripts/check_smoke_traces.py).

| Mode | Split | N | EM (%) | F1 (%) | Empty/Failed | Median Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | overall | 10 | 30,00 | 30,00 | 0 | 886,22 |
| `baseline` | bridge | 5 | 20,00 | 20,00 | 0 | 914,45 |
| `baseline` | comparison | 5 | 40,00 | 40,00 | 0 | 857,98 |
| `recreate` | overall | 10 | 30,00 | 30,00 | 0 | 307.193,44 |
| `recreate` | bridge | 5 | 20,00 | 20,00 | 0 | 323.843,45 |
| `recreate` | comparison | 5 | 40,00 | 40,00 | 0 | 290.543,43 |

Pada uji smoke CPU, `recreate` menyelesaikan `3` trace multi-hop penuh (`1 bridge`, `2 comparison`) dan `7` fallback ke pertanyaan asli (`4 bridge` dengan $q_2$ berbentuk pernyataan, `3 comparison` gagal validasi pemisahan entitas). Seluruh 10 jawaban akhir identik dengan baseline, memvalidasi bahwa mekanisme fallback menjaga integritas keluaran.

Tabel di atas mencatat run historis v1. Konfigurasi v2 menghasilkan 10 trace
multi-hop lengkap tanpa fallback atau error pada ID smoke yang sama. EM/F1
recreate menjadi 20,00%/20,00%. Perintah rerun v2 ada di [README](../README.md#verifikasi-smoke-baseline-vs-recreate-fina-16).
Panduan demo memilih dua trace dari run v2 dan menunjukkan subsoal, bukti, hint,
dan jawaban akhir. [Panduan demo](DEMO.md)

### 3.2 Benchmark Historis pada 100 Soal Terkunci (`FINA-11`, RTX 3050 CUDA)

Sumber: [`fina11-baseline-eval.jsonl`](../outputs/fina11-baseline-eval.jsonl), [`fina11-recreate-eval.jsonl`](../outputs/fina11-recreate-eval.jsonl), [`fina11-preds-baseline.jsonl`](../outputs/fina11-preds-baseline.jsonl), [`fina11-preds-recreate.jsonl`](../outputs/fina11-preds-recreate.jsonl), dan [`fina11-benchmark.json`](fina11-benchmark.json). Kesamaan daftar serta urutan 100 ID telah diverifikasi (`exact_id_and_order_match = True`).

#### A. Evaluasi Penuh ($N = 100$) dan Selisih (`recreate - baseline`)

| Mode | Split | N | EM (%) | F1 (%) | Empty/Failed | Median Latency (ms) | $\Delta$ EM (pp) | $\Delta$ F1 (pp) | $\Delta$ Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | overall | 100 | 27,00 | 40,07 | 0 | 98,21 | — | — | — |
| `baseline` | bridge | 80 | 21,25 | 36,96 | 0 | 98,21 | — | — | — |
| `baseline` | comparison | 20 | 50,00 | 52,50 | 0 | 99,19 | — | — | — |
| `recreate` | overall | 100 | **19,00** | **31,66** | 1 | **2.881,32** | **-8,00** | **-8,41** | **+2.783,11** (~29,3×) |
| `recreate` | bridge | 80 | **12,50** | **27,08** | 1 | **2.808,35** | **-8,75** | **-9,88** | **+2.710,14** (~28,6×) |
| `recreate` | comparison | 20 | **45,00** | **50,00** | 0 | **3.236,87** | **-5,00** | **-2,50** | **+3.137,68** (~32,6×) |

#### B. Evaluasi Irisan Non-Gagal (`eval/scorer.py --intersection`, $N = 99$)

| Mode | Split | N | EM (%) | F1 (%) | Empty/Failed | Median Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | overall | 99 | 26,26 | 39,46 | 0 | 98,14 |
| `baseline` | bridge | 79 | 20,25 | 36,16 | 0 | 98,14 |
| `baseline` | comparison | 20 | 50,00 | 52,50 | 0 | 99,19 |
| `recreate` | overall | 99 | 19,19 | 31,98 | 0 | 2.912,85 |
| `recreate` | bridge | 79 | 12,66 | 27,42 | 0 | 2.813,24 |
| `recreate` | comparison | 20 | 45,00 | 50,00 | 0 | 3.236,87 |

#### C. Ringkasan Diagnostik Pipeline pada 100 Soal

- **Akurasi Classifier:** `93/100` (**93,00%** overall; `bridge` **95,00%** [76/80]; `comparison` **85,00%** [17/20]).
- **Status Eksekusi `recreate`:** `60 ok` (`49 bridge`, `11 comparison`), `40 fallback` (`31 bridge`, `9 comparison`), `0` runtime error. Penyebab fallback: `27` `bridge_q2_not_wh`, `6` `comparison_same_entity`, `6` `bridge_placeholder_error`, `1` `comparison_missing_entity`.
- **Perubahan Prediksi per ID ($N = 100$):** `68` jawaban identik dengan baseline (40 fallback + 28 multi-hop konvergen), `3` ID meningkat F1 (`0,00 -> 0,50`), `15` ID berubah teks dengan skor sama, dan `14` ID menurun (`8` kehilangan EM `1,0 -> 0,0`, `6` kehilangan F1 parsial).

### 3.3 Referensi Kontekstual Paper EffiChainQA (Tabel 5 Roh et al., 2024)

| Konfigurasi | Sumber | Korpus / Subset | Decomposer | Reader | EM (%) |
| :--- | :--- | :--- | :--- | :--- | ---: |
| **EffiChainQA terbaik (`BERT–ChatGPT–DuoG`)** | Paper Tabel 5 | ~37M Wiki / 7.405 dev | ChatGPT (few-shot) | EviQA + FiD (T5 770M) | **44,34** |
| **EffiChainQA tanpa LLM (`BERT–ONUS+L–UniG`)** | Paper Tabel 5 | ~37M Wiki / 7.405 dev | ONUS+L (terlatih) | T5 770M (fine-tuned) | **34,28** |
| **Baseline single-pass (100 soal)** | `finalML` (`FINA-11`) | 10 kandidat FullWiki / 100 dev | — | FLAN-T5-small (77M) | **27,00** |
| **Recreate multi-hop (100 soal)** | `finalML` (`FINA-11`) | 10 kandidat FullWiki / 100 dev | Qwen2.5-1.5B (zero-shot) | FLAN-T5-small (77M) | **19,00** |
| **Single-pass Hybrid RRF (10 soal smoke)** | `finalML` (`FINA-17`) | 10 kandidat FullWiki / 10 smoke | — | FLAN-T5-small (77M) | **40,00** |

**Konteks perbandingan:** Bahkan di Tabel 5 paper asli, mengganti dekomposer ChatGPT (`44,34` EM) dengan dekomposer non-LLM terlatih ONUS+L (`34,28` EM) menurunkan EM sebesar **10,06 poin**. Pada reproduksi `finalML` yang menggunakan dekomposer `Qwen2.5-1.5B-Instruct` secara *zero-shot* (memicu 40% fallback) dan reader `FLAN-T5-small` 77M tanpa *fine-tuning* pada ruang kandidat kecil (10 passage FullWiki), baseline single-pass lebih diuntungkan oleh kedekatan leksikal pertanyaan asli, sementara jalur multi-hop rentan terhadap propagasi kesalahan jawaban perantara dan pergeseran konteks.

### 3.4 Hasil Eksperimen Opsional Retrieval Hybrid (`FINA-17`)

Sumber: [`hybrid-smoke.json`](hybrid-smoke.json), [`HYBRID.md`](HYBRID.md), [`hybrid_retriever.py`](../effichainqa/hybrid_retriever.py).

| Metrik Evaluasi | BM25 | Dense MiniLM | Hybrid RRF ($k=60$) | Selisih (Hybrid vs BM25) |
| :--- | ---: | ---: | ---: | ---: |
| **Recall@5 Smoke ($N=10$)** | 50,00% | 70,00% | **70,00%** | **+20,00 pp** (`all_gold`: 30% -> 50%) |
| **Recall@5 Eval ($N=100$)** | 51,50% | 53,00% | **54,50%** | **+3,00 pp** (`all_gold`: 21% -> 24%) |
| **EM Single-Pass Smoke ($N=10$, warm)** | 30,00% | — | **40,00%** | **+10,00 pp** (bridge: 20% -> 40%) |
| **F1 Single-Pass Smoke ($N=10$, warm)** | 30,00% | — | **40,00%** | **+10,00 pp** |
| **Median Latensi Single-Pass Smoke (ms)** | 354,61 | — | **411,15** | **+56,54 ms** |
| **Multi-Hop Terkontrol (4 ID smoke)** | 50,00% EM/F1 | — | **50,00% EM/F1** | **+0,00 pp**, latensi **+12,53 ms** (cache hit 100% / 1.092 passage) |

Evaluasi hybrid multi-hop penuh pada 100 soal `eval` belum dijalankan dan dicatat sebagai eksperimen lanjutan siap pakai menggunakan [`scripts/run_hybrid_eval.py`](../scripts/run_hybrid_eval.py) terhadap trace acuan [`outputs/fina11-recreate-eval.jsonl`](../outputs/fina11-recreate-eval.jsonl).

### 3.5 Benchmark GPU lanjutan dengan pemilihan jawaban berbasis bukti

Kedua mode memakai Qwen2.5 3B Q4_K_M di RTX 2050 4 GB melalui Ollama 0.40.6
dan kandidat FullWiki yang sama. Recreate memvalidasi `q1` dan `q2`, menjalankan
kedua hop, lalu membaca kembali bukti pertanyaan asli untuk membandingkan dua
kandidat jawaban. Konfigurasi dipilih pada 20 ID pengembangan di luar smoke
dan FINA-11, lalu dikunci pada `afa4939` sebelum menilai 100 ID FINA-11.

| Mode | N | EM | F1 | Kosong/gagal | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline GPU | 100 | 37,00% | 47,19% | 0 | 540,59 | 707,86 |
| Recreate GPU | 100 | 35,00% | 45,23% | 0 | 2.439,31 | 3.820,26 |

Pada 80 soal bridge, baseline memperoleh EM/F1 30,00%/41,41% dan recreate
27,50%/38,96%. Pada 20 soal comparison, keduanya memperoleh 65,00%/70,33%.
Recreate mencatat 43 kesepakatan antara kandidat, 46 pilihan jawaban dari bukti
pertanyaan asli, 4 pilihan jawaban yang didukung passage baru hasil hop, dan
7 fallback. Jika skor dihitung dari kandidat multi-hop sebelum pemilihan,
dengan jawaban fallback untuk tujuh soal tersebut, EM/F1 menjadi
26,00%/35,91%. Karena itu skor 35,00%/45,23% berlaku untuk pipeline dengan
pemilihan jawaban. Median latensinya 4,51 kali baseline sepadan.

Skor recreate GPU juga melebihi baseline historis sebesar 8,00 poin EM dan
5,16 poin F1. Perbandingan historis mencakup perubahan model, prosedur, dan
perangkat, sehingga hasilnya tidak mengisolasi kontribusi dekomposisi atau
GPU. Bedah trace di bagian berikut merujuk pada run historis FINA-11.
[Perintah rerun, trace, dan keputusan per ID](RECREATE_BENCHMARK_TUNING.md)

---

## 4. Bedah Empat Trace Benchmark per Tahap (2 Bridge & 2 Comparison)

Keempat trace berikut diambil langsung dari [`outputs/fina11-baseline-eval.jsonl`](../outputs/fina11-baseline-eval.jsonl), [`outputs/fina11-recreate-eval.jsonl`](../outputs/fina11-recreate-eval.jsonl), [`data/hotpotqa/eval_input.jsonl`](../data/hotpotqa/eval_input.jsonl), dan [`data/hotpotqa/eval_gold.jsonl`](../data/hotpotqa/eval_gold.jsonl), membedah kontribusi tiap tahap (**Membantu**, **Parsial**, atau **Gagal**) dari classifier hingga reader.

### Trace 1 (Bridge — Multi-Hop Membantu Peningkatan F1 `0,00 -> 0,50`): `5a80afcf554299485f5986b9`

- **Pertanyaan:** *"Who else beside the American university administrator and politician from the state of Oklahoma was part of the Boren-McCurdy proposals?"*
- **Gold:** `David McCurdy` (tipe `bridge`; supporting facts: `Boren-McCurdy proposals`, `David L. Boren`).
- **Catatan Kandidat FullWiki:** Artikel `Boren-McCurdy proposals` **tidak ada** dalam 10 kandidat soal (`Everett Piper`, `David L. Boren`, `Bernie Machen`, `Henry Elijah Alvord`, `Gary Williams`, `Curley Byrd`, `Joab Thomas`, `Lawrence Haskell`, `Mike Thomas (athletic director)`, `Gene Bleymaier`).
- **Baseline (`209,78 ms`):** `original` mengambil `["David L. Boren", "Gene Bleymaier", "Joab Thomas", "Curley Byrd", "Henry Elijah Alvord"]` -> menjawab `Harry Clifton "Curley" Byrd` (**EM = 0, F1 = 0,00**).
- **Recreate (`3.282,80 ms`, `status = "ok"`):** menjawab `David Boren` (**EM = 0, F1 = 0,50**, naik **+0,50 F1**).

| Tahap | Keluaran Aktual pada Trace | Status | Diagnosis |
| :--- | :--- | :--- | :--- |
| **1. Classifier** | `predicted_type = "bridge"` | **Membantu** | Tepat mengarahkan soal ke jalur bridge. |
| **2. Decomposer** | $q_1$: *"Who were other participants besides the American university administrator and politician from the state of Oklahoma in the Boren-McCurdy proposals?"*<br>$q_2$ (tersubstitusi): *"Eugene Anthony Bleymaier was also involved in the Boren-McCurdy proposals, but who else besides the American university administrator and politician from the state of Oklahoma?"* | **Parsial** | Lolos validator karena memuat `{bridge}` dan kata tanya `who`, tetapi $q_1$ gagal mengisolasi entitas perantara Oklahoma (`David L. Boren`) lebih dulu sehingga $q_1$ dan $q_2$ terasa redundan. |
| **3. Retriever** | `hop1`: `["David L. Boren", "Gene Bleymaier", "Curley Byrd", "Joab Thomas", "Lawrence Haskell"]`<br>`hop2`: `["Gene Bleymaier", "David L. Boren", "Curley Byrd", "Joab Thomas", "Lawrence Haskell"]`<br>`original`: `["David L. Boren", "Gene Bleymaier", "Joab Thomas", "Curley Byrd", "Henry Elijah Alvord"]` | **Membantu (terbatas kandidat)** | Prioritas deduplikasi `hop2 -> hop1 -> original` tetap mempertahankan `David L. Boren` di urutan kedua jendela 400 token (sebelum distraktor `Curley Byrd`), meski artikel `Boren-McCurdy proposals` memang absen dari kandidat dataset. |
| **4. Reader** | `subanswers = ["Eugene Anthony Bleymaier"]`<br>`answer = "David Boren"` | **Gagal di hop-1; Membantu parsial di akhir** | Reader hop-1 keliru mengekstrak `Eugene Anthony Bleymaier`, namun reader akhir tidak menyalin $a_1$ secara buta dan berhasil menarik `David Boren` dari artikel `David L. Boren` (mengalahkan baseline `Curley Byrd`, tetapi belum membedakan ko-sponsor `David McCurdy`). |

---

### Trace 2 (Bridge — Kegagalan Propagasi Hop-1, EM `1,00 -> 0,00`): `5ac0b1835542992a796ded65`

- **Pertanyaan:** *"Bordan Tkachuk was the former CEO of which company, which provides IT products?"*
- **Gold:** `Viglen` (tipe `bridge`; supporting facts: `Bordan Tkachuk`, `Viglen`).
- **Catatan Kandidat FullWiki:** Artikel `Viglen` tidak ada di 10 kandidat, tetapi passage `Bordan Tkachuk` sudah memuat jawaban secara eksplisit (*"Bordan Tkachuk ... the former CEO of Viglen..."*).
- **Baseline (`85,28 ms`):** `original` mengambil `["Sheri McCoy", "Bordan Tkachuk", "Triple Canopy", "Symbiont (company)", "Mike Long (American businessman)"]` -> menjawab `Viglen` (**EM = 1, F1 = 1,00**).
- **Recreate (`1.650,21 ms`, `status = "ok"`):** menjawab `Sulgrave Partners LLC` (**EM = 0, F1 = 0,00**, turun **-1,00 EM**).

| Tahap | Keluaran Aktual pada Trace | Status | Diagnosis |
| :--- | :--- | :--- | :--- |
| **1. Classifier** | `predicted_type = "bridge"` | **Membantu** | Tepat memprediksi `bridge`. |
| **2. Decomposer** | $q_1$: *"Who was Bordan Tkachuk's previous employer?"*<br>$q_2$ (tersubstitusi): *"What company did Sulgrave Partners LLC provide IT products for?"* | **Parsial** | Format valid dan $q_1$ tepat menyasar perusahaan lama Bordan Tkachuk, tetapi template $q_2$ sedikit membalik arah relasi (*provide IT products for* alih-alih mengonfirmasi perusahaan penyedia produk IT). |
| **3. Retriever** | `hop1`: `["Bordan Tkachuk", "Sheri McCoy", "Mike Long (American businessman)", "Chris Moller", "Triple Canopy"]`<br>`hop2`: `["Mike Long (American businessman)", "Symbiont (company)", "Sheri McCoy", "Chris Moller", "Triple Canopy"]`<br>`original`: `["Sheri McCoy", "Bordan Tkachuk", "Triple Canopy", "Symbiont (company)", "Mike Long (American businessman)"]` | **Membantu di hop-1; Gagal di hop-2** | `hop1` berhasil menaikkan `Bordan Tkachuk` ke peringkat 1. Namun setelah $a_1$ keliru menjadi `Sulgrave Partners LLC`, kueri `hop2` mendepak `Bordan Tkachuk` keluar dari top-5 dan menaikkan distraktor `Mike Long (American businessman)` (asal frasa *Sulgrave Partners LLC*) ke posisi 1 konteks gabungan. |
| **4. Reader** | `subanswers = ["Sulgrave Partners LLC"]`<br>`answer = "Sulgrave Partners LLC"` | **Gagal (Akar Masalah)** | Reader 77M pada hop-1 gagal membaca fakta `former CEO of Viglen` di passage peringkat 1 dan justru mengekstrak perusahaan dari passage peringkat 3 (`Mike Long`). Petunjuk `Supporting hints:` kemudian memperkuat jawaban keliru tersebut hingga reader akhir menyalinnya. |

---

### Trace 3 (Comparison — Dekomposisi & Interleaving Membantu Peningkatan F1 `0,00 -> 0,50`): `5adc393f5542996e685252e7`

- **Pertanyaan:** *"What occupations are shared by Maher Sabry and Til Schweiger?"*
- **Gold:** `director, and producer` (tipe `comparison`; supporting facts: `Maher Sabry`, `Til Schweiger`).
- **Catatan Kandidat FullWiki:** Artikel `Maher Sabry` hadir di kandidat, sedangkan artikel biografi utama `Til Schweiger` tidak ada (diwakili artikel film-filmnya: `Schutzengel (film)`, `Kokowääh`, `Kokowääh 2`, `Barfuss`, `Lilli Schweiger`).
- **Baseline (`66,70 ms`):** `original` mengambil `["Maher Sabry", "All My Life (2008 film)", "Schutzengel (film)", "Barfuss", "Kokowääh 2"]` -> menjawab `screenwriter` (**EM = 0, F1 = 0,00**).
- **Recreate (`2.402,24 ms`, `status = "ok"`):** menjawab `theatre director, playwright, film director, producer and screenwriter, poet` (**EM = 0, F1 = 0,50**, naik **+0,50 F1**).

| Tahap | Keluaran Aktual pada Trace | Status | Diagnosis |
| :--- | :--- | :--- | :--- |
| **1. Classifier** | `predicted_type = "comparison"` | **Membantu** | Tepat memprediksi `comparison`. |
| **2. Decomposer** | $q_1$: *"What occupations does Maher Sabry have?"*<br>$q_2$: *"What occupations does Til Schweiger have?"* | **Membantu** | Pemisahan dua entitas bersih, independen, dan bebas placeholder `{bridge}`. |
| **3. Retriever & Interleaving** | `hop1`: `["Maher Sabry", "All My Life (2008 film)", "Lilli Schweiger", "Kokowääh 2", "Kokowääh"]`<br>`hop2`: `["Schutzengel (film)", "Kokowääh", "Kokowääh 2", "Barfuss", "Lilli Schweiger"]`<br>`original`: `["Maher Sabry", "All My Life (2008 film)", "Schutzengel (film)", "Barfuss", "Kokowääh 2"]` | **Membantu** | `hop1` menaruh `Maher Sabry` di peringkat 1 dan `hop2` mengangkat film-film Til Schweiger (`Schutzengel (film)`, `Kokowääh`) ke peringkat teratas. Interleaving [`comparison.py`](../effichainqa/comparison.py) menempatkan bukti kedua entitas secara seimbang di awal 400 token. |
| **4. Reader** | `subanswers = ["theatre director, playwright, film director, producer and screenwriter, poet", "actor and director"]`<br>`answer = "theatre director, playwright, film director, producer and screenwriter, poet"` | **Membantu di cabang; Parsial di akhir** | Ekstraksi atribut di kedua cabang akurat dan berhasil memunculkan token `director` serta `producer` (mengangkat F1 dari 0,00 ke 0,50). Namun reader akhir 77M menyalin seluruh daftar $a_1$ alih-alih menghitung irisan ketat (`director, and producer`), sehingga EM tetap 0. |

---

### Trace 4 (Comparison — Absennya Kandidat & Halusinasi Subjawaban Membalik Jawaban, EM `1,00 -> 0,00`): `5a85e24a5542994775f6067f`

- **Pertanyaan:** *"Are Hoodoo Gurus and Pierre Bouvier of the same nationality?"*
- **Gold:** `no` (tipe `comparison`; supporting facts: `Hoodoo Gurus` [Australia], `Pierre Bouvier` [Kanada]).
- **Catatan Kandidat FullWiki:** Seluruh 10 kandidat TF-IDF pada soal ini **hanya** memuat artikel terkait band Australia Hoodoo Gurus (`You Open My Eyes`, `Electric Chair (album)`, `Hoodoo Gurus discography`, `Leilani (song)`, `Richard Grossman (bassist)`, `James Baker (musician)`, `Ampology`, `Dubrovniks`, `Armchair Gurus`, `Crank (Hoodoo Gurus album)`). Tidak ada satu pun passage tentang `Pierre Bouvier`.
- **Baseline (`56,00 ms`):** `original` mengambil 5 passage terkait Hoodoo Gurus -> menjawab `no` (**EM = 1, F1 = 1,00**).
- **Recreate (`1.786,48 ms`, `status = "ok"`):** menjawab `yes` (**EM = 0, F1 = 0,00**, turun **-1,00 EM**).

| Tahap | Keluaran Aktual pada Trace | Status | Diagnosis |
| :--- | :--- | :--- | :--- |
| **1. Classifier** | `predicted_type = "comparison"` | **Membantu** | Tepat memprediksi `comparison`. |
| **2. Decomposer** | $q_1$: *"What is the nationality of Hoodoo Gurus?"*<br>$q_2$: *"What is the nationality of Pierre Bouvier?"* | **Membantu** | Dekomposisi atribut dua entitas tepat secara sintaksis dan semantik. |
| **3. Retriever** | `hop1`: `["James Baker (musician)", "You Open My Eyes", "Richard Grossman (bassist)", "Ampology", "Armchair Gurus"]`<br>`hop2`: `["James Baker (musician)", "You Open My Eyes", "Richard Grossman (bassist)", "Ampology", "Armchair Gurus"]`<br>`original`: `["You Open My Eyes", "Hoodoo Gurus discography", "James Baker (musician)", "Dubrovniks", "Richard Grossman (bassist)"]` | **Membantu di cabang 1; Gagal di cabang 2 (batas kandidat)** | Karena artikel `Pierre Bouvier` absen total dari 10 kandidat FullWiki, kueri `hop2` tidak menemukan kecocokan entitas dan mengembalikan 5 passage musisi Australia yang persis sama dengan `hop1`. |
| **4. Reader** | `subanswers = ["Australian", "Australian"]`<br>`answer = "yes"` | **Membantu di cabang 1; Gagal di cabang 2 & akhir** | Cabang 1 benar mengekstrak `Australian`, tetapi pada cabang 2 FLAN-T5-small gagal menyatakan tidak terjawab (*unanswerable*) ketika `Pierre Bouvier` tidak disebut dalam konteks dan ikut mengekstrak `Australian`. Akibatnya dua petunjuk identik (`Australian` vs `Australian`) mendorong reader akhir membalik prediksi menjadi `yes`. |

---

## 5. Pola Kesalahan Sistemik pada 100 Soal Evaluasi

Di luar keempat trace yang dibedah di atas, audit seluruh 100 trace ([`fina11-benchmark.json`](fina11-benchmark.json)) merangkum lima kategori kesalahan sistemik:

1. **Kesalahan Rute Classifier (`7/100` soal — `4 bridge -> comparison`, `3 comparison -> bridge`):** Meskipun akurasi classifier tinggi (`93,0%`), salah rute dapat mengacaukan bentuk dekomposisi dan menurunkan skor, contohnya pada ID `5a808b57554299485f598651` (gold `bridge`: `Malayalam`; baseline: `Malayalam cinema` [F1 parsial]; salah rute ke `comparison` menghasilkan `Grandmaster` [F1 = 0]).
2. **Fallback Validasi Dekomposer (`40/100` soal) & Drift/Over-Decomposition:** Sebanyak 27 soal bridge gagal karena Qwen2.5-1.5B menghasilkan $q_2$ berbentuk pernyataan bukan kata tanya (`bridge_q2_not_wh`), 6 `comparison_same_entity`, 6 `bridge_placeholder_error`, dan 1 `comparison_missing_entity`. Pada soal yang lolos validasi, drift semantik juga muncul (mis. `5a8b98665542995d1e6f1413`: `Jay Schottenstein -> Zayre`; `5ac3dfee554299204fd21eab`: `Love Hina -> Yji Ueda`) serta *over-decomposition* pada soal yang nyaris single-hop (`5a7d3f895542995f4f402248`: `a mountain Banshee -> a mountain`, F1 0,67), sejalan dengan catatan Roh et al. (2024) bahwa ~31% soal bridge HotpotQA bersifat single-hop/intersection.
3. **Propagasi Kesalahan Hop-1 (`3` kasus penurunan EM penuh):** Selain `5ac0b1835542992a796ded65` (`Viglen -> Sulgrave Partners LLC`), pola identik terjadi pada `5abce1fa5542993a06baf993` (`Irish -> British` karena $a_1=$ `Bosie`) dan `5ae763aa5542995703ce8c09` (`William Dwight Schultz -> Isaac Hayes`).
4. **Ketiadaan Bukti Kandidat & Kegagalan Abstain Reader (`5a85e24a5542994775f6067f`):** Ketika salah satu entitas absen dari 10 kandidat FullWiki, reader kecil tetap memaksa ekstraksi frasa dari distraktor dan menghasilkan petunjuk menyesatkan.
5. **Kebocoran Simbol Format Petunjuk (`=>` Delimiter Echo):** Pada `5ae077735542993d6555eb6d` (gold: `water sprite`; baseline: `a water sprite`), setelah $a_1$ melenceng (`a libretto by Jaroslav Vrchlick`), FLAN-T5-small menyalin separator `=>` dari blok `Supporting hints:` sebagai jawaban akhir, yang setelah normalisasi scorer menjadi string kosong dan menjadi satu-satunya kasus `Empty/Failed = 1` (gejala serupa muncul pada `5ab1e97f554299340b525427` dengan keluaran `=> Pocoyo`).

---

## 6. Tabel Ketertelusuran Artefak, Konfigurasi, Prediksi, & Metrik

Setiap angka dan klaim pada laporan ini terhubung langsung ke berkas berikut di repositori `finalML`:

| Kategori | Artefak / Berkas | Deskripsi & Angka yang Ditelusuri |
| :--- | :--- | :--- |
| **Laporan LaTeX & Markdown** | [`revised-main.tex`](../revised-main.tex), [`docs/REPORT.md`](REPORT.md) | Laporan akademik Bab I–V + Lampiran dan laporan GitHub `FINA-12`. |
| **Kode Pipeline Utama** | [`effichainqa/`](../effichainqa/recreate.py) (`contracts.py`, `classifier.py`, `decomposer.py`, `retriever.py`, `hybrid_retriever.py`, `reader.py`, `bridge.py`, `comparison.py`, `baseline.py`, `recreate.py`, `runner.py`) | Implementasi modular seluruh tahapan pipeline + 61/61 unit test lulus. |
| **Konfigurasi Model Terkunci** | [`effichainqa/decomposer_config.json`](../effichainqa/decomposer_config.json), [`artifacts/fina04/classifier_config.json`](../artifacts/fina04/classifier_config.json), [`effichainqa/reader.py`](../effichainqa/reader.py), [`effichainqa/hybrid_retriever.py`](../effichainqa/hybrid_retriever.py) | Revisi Hugging Face Qwen2.5-1.5B, FLAN-T5-small, MiniLM-L6-v2, serta parameter TF-IDF/LogReg & BM25/RRF. |
| **Dataset & Daftar ID Terkunci** | [`eval_ids.json`](../data/hotpotqa/eval_ids.json), [`eval_input.jsonl`](../data/hotpotqa/eval_input.jsonl), [`eval_gold.jsonl`](../data/hotpotqa/eval_gold.jsonl), [`smoke_ids.json`](../data/hotpotqa/smoke_ids.json) | 100 soal eval terkunci (`seed=42`, 80 bridge & 20 comparison) dan 10 soal smoke. |
| **Prediksi Benchmark 100 Soal (`FINA-11`)** | [`outputs/fina11-preds-baseline.jsonl`](../outputs/fina11-preds-baseline.jsonl), [`outputs/fina11-preds-recreate.jsonl`](../outputs/fina11-preds-recreate.jsonl) | Prediksi per ID (`_id`, `prediction`, `failed`, `status`, `latency_ms`) untuk evaluasi scorer. |
| **Trace Lengkap 100 Soal (`FINA-11`)** | [`outputs/fina11-baseline-eval.jsonl`](../outputs/fina11-baseline-eval.jsonl), [`outputs/fina11-recreate-eval.jsonl`](../outputs/fina11-recreate-eval.jsonl) | 100 `TraceRecord` lengkap per mode; sumber bedah 4 trace (Bagian 4) dan audit 100 soal (Bagian 5). |
| **Tabel Metrik & Diagnostik (`FINA-11`)** | [`docs/fina11-benchmark.json`](fina11-benchmark.json), [`docs/BENCHMARK.md`](BENCHMARK.md), [`scripts/run_fina11_benchmark.py`](../scripts/run_fina11_benchmark.py) | EM 27,00% vs 19,00%, F1 40,07% vs 31,66%, median latensi 98,21 ms vs 2.881,32 ms, `--intersection` $N=99$. |
| **Benchmark GPU lanjutan** | [Konfigurasi, ID, trace, keputusan, metrik, dan rerun](RECREATE_BENCHMARK_TUNING.md) | 100 ID FINA-11, Qwen2.5 3B di RTX 2050, EM/F1 37,00%/47,19% baseline dan 35,00%/45,23% recreate. |
| **Trace Verifikasi Smoke (`FINA-16`)** | [baseline](../outputs/fina16-baseline-verified.jsonl), [recreate v1](../outputs/fina16-recreate-smoke.jsonl), [recreate v2](../outputs/recreate-tuning-smoke.jsonl), [checker](../scripts/check_smoke_traces.py) | Perbandingan smoke historis dan tuning v2 pada 10 ID yang sama. |
| **Demo (`FINA-18`)** | [Panduan dan paket akhir](DEMO.md), [daftar ID demo](../fixtures/fina18-demo-ids.json) | Satu bridge dan satu comparison, dengan prosedur rerun dan trace tersimpan. |
| **Notebook** | [Workflow lengkap](../FinalML_Workflow.ipynb) | Persiapan data, pelatihan classifier opsional, fixture, benchmark, scorer, dan demo. |
| **Hasil Retrieval Hybrid (`FINA-17`)** | [`docs/hybrid-smoke.json`](hybrid-smoke.json), [`docs/HYBRID.md`](HYBRID.md), [`outputs/fina17-baseline-bm25-smoke.jsonl`](../outputs/fina17-baseline-bm25-smoke.jsonl), [`outputs/fina17-baseline-hybrid-smoke.jsonl`](../outputs/fina17-baseline-hybrid-smoke.jsonl), [`outputs/fina17-multihop-recreate-4ids.jsonl`](../outputs/fina17-multihop-recreate-4ids.jsonl), [`outputs/fina17-multihop-hybrid-4ids.jsonl`](../outputs/fina17-multihop-hybrid-4ids.jsonl), [`scripts/run_hybrid_eval.py`](../scripts/run_hybrid_eval.py) | Recall@5 eval 51,50% -> 54,50%, single-pass smoke EM 30,00% -> 40,00%, cache 1.092 passage (`100%` hit). |
| **Evaluator Resmi** | [`eval/scorer.py`](../eval/scorer.py) | Perhitungan EM, F1, `Empty/Failed`, dan median latency sesuai normalisasi resmi HotpotQA. |

### Perintah Verifikasi Ulang Metrik, Tautan, dan LaTeX

```powershell
# 1. Verifikasi skor benchmark utama 100 soal (FINA-11) & irisan non-gagal (N=99)
python eval/scorer.py --gold data/hotpotqa/eval_gold.jsonl --preds baseline=outputs/fina11-baseline-eval.jsonl recreate=outputs/fina11-recreate-eval.jsonl
python eval/scorer.py --gold data/hotpotqa/eval_gold.jsonl --preds baseline=outputs/fina11-baseline-eval.jsonl recreate=outputs/fina11-recreate-eval.jsonl --intersection

# 2. Verifikasi skor single-pass smoke retrieval hybrid (FINA-17)
python eval/scorer.py --gold data/hotpotqa/smoke_gold.jsonl --preds bm25=outputs/fina17-baseline-bm25-smoke.jsonl hybrid=outputs/fina17-baseline-hybrid-smoke.jsonl

# 3. Verifikasi seluruh tautan relatif Markdown (disk + git ls-files) dan sintaks LaTeX
python scripts/check_markdown_links.py
python scripts/validate_tex.py

# 4. Kompilasi PDF LaTeX (pada lingkungan dengan TeX Live / Underleaf yang memuat images/unesa.png)
pdflatex -interaction=nonstopmode revised-main.tex
```
