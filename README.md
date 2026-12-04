# FinalML — Reproduksi EffiChainQA

Proyek akhir Machine Learning untuk mereproduksi jalur bridge dan
comparison pada EffiChainQA dan membandingkannya dengan baseline
single-pass pada 100 soal HotpotQA dev FullWiki.

[Repositori FinalML di GitHub](https://github.com/0xfrq/finalML) ·
[Panduan demo bridge dan comparison](docs/DEMO.md) ·
[Laporan hasil](docs/REPORT.md) ·
[Benchmark GPU lanjutan dan perintah rerun](docs/RECREATE_BENCHMARK_TUNING.md) ·
[Notebook workflow dan demo tanya jawab interaktif](FinalML_Workflow.ipynb)

[Eksperimen benchmark recreate GPU dan langkah rerun](docs/RECREATE_BENCHMARK_TUNING.md)

## Setup di Windows

Jalankan dari root repo dengan Python 3.12.

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt -r requirements-classifier.txt
```

## Kontrak dan contoh data

- [Kontrak antar-modul](effichainqa/contracts.py)
- [Input pipeline](fixtures/input.example.jsonl)
- [Jawaban gold untuk scorer](fixtures/gold.example.jsonl)
- [Contoh prediksi untuk scorer](fixtures/sample_preds_baseline.jsonl)
- [Contoh keluaran runner](fixtures/trace.example.jsonl)

Input dan trace contoh memakai ID `example-bridge-01`. Fixture gold scorer
memakai ID `id_01` sampai `id_04` yang cocok dengan file prediksi contoh
untuk menguji normalisasi, jawaban parsial, yes/no, dan jawaban kosong.
Pipeline membaca pertanyaan dan kandidat passage. Scorer membaca jawaban
gold serta prediksi atau trace runner.

## Menjalankan runner (fixture)

Aktifkan virtual environment Python 3.12 dan jalankan dari root repo.

```console
python -m effichainqa --dataset fixtures/input.example.jsonl --ids fixtures/ids.example.json --mode baseline --output outputs/runner-baseline.jsonl --stub
python -m effichainqa --dataset fixtures/input.example.jsonl --ids fixtures/ids.example.json --mode recreate --output outputs/runner-recreate.jsonl --stub
```

- `--dataset` membaca soal dari JSONL. `--ids` membaca array JSON yang menentukan ID dan urutan pemrosesan.
- `--mode baseline` mencatat pencarian dari pertanyaan asli. `--mode recreate` juga mencatat dua hop jalur bridge, termasuk kueri kedua yang memakai jawaban hop pertama.
- `--stub` memakai prosesor fiktif khusus `example-bridge-01`. Kedua contoh menghasilkan jawaban `Lydora` dari simulasi fixture.
- `--output` menentukan file trace JSONL baru. CLI membuat folder induknya jika perlu dan menolak menimpa file yang sudah ada. Pakai nama output baru untuk mengulang run.

Runner menulis satu record per ID sesuai urutan `--ids`. Jika satu ID gagal,
runner mencatat `status: "error"` dan `reason` pada record tersebut, lalu
melanjutkan ke ID berikutnya.

## Baseline single-pass (FINA-9)

Baseline mencari bukti dari pertanyaan asli dengan BM25 (`k=5`), lalu
memanggil reader bersama `google/flan-t5-small` dengan batas konteks 400 token
dan tanpa hint. Kandidat passage berasal dari soal HotpotQA yang sedang
diproses. Data gold hanya dipakai oleh scorer.

Dari root repo, jalankan dengan Python 3.12. Reader mengunduh bobot model
pada pemanggilan pertama.

```console
python -m pip install -r requirements.txt
python -m effichainqa --dataset data/hotpotqa/smoke_input.jsonl --ids data/hotpotqa/smoke_ids.json --mode baseline --output outputs/baseline-smoke-rerun.jsonl
python eval/scorer.py --gold data/hotpotqa/smoke_gold.jsonl --preds baseline=outputs/baseline-smoke-rerun.jsonl
```

[Trace smoke FINA-9](outputs/fina09-baseline-smoke.jsonl) memuat satu record
per ID dalam urutan `smoke_ids.json`, dengan jawaban, judul bukti, latensi,
status, dan alasan jika gagal. Pilih nama output baru untuk mengulang run.
Revisi reader dan parameter inferensi tercatat di [docs/READER.md](docs/READER.md).

Run referensi memakai CPU, PyTorch `2.15.0+cpu`, dan Transformers `5.24.1`.
Semua 10 ID menghasilkan jawaban dan diterima scorer, dengan EM 30%,
F1 30%, dan median latensi 1.115 ms. Latensi soal pertama mencakup
pemuatan model dari cache. Angka ini berasal dari smoke set 10 soal.

## Mode recreate (FINA-10)

Mode `recreate` memakai model klasifikasi di
`artifacts/fina04/classifier.joblib` untuk memilih jalur bridge atau
comparison. Dekomposer memvalidasi dua subpertanyaan dan mencoba sekali lagi
jika formatnya keliru. Jika dekomposisi tetap gagal, runner memakai pertanyaan
asli dengan prosesor baseline dan mencatat `status=fallback` serta alasannya.
Semua jalur memakai BM25 (`k=5`) dan [reader dengan batas konteks 400 token](docs/READER.md).

Jalankan dari root repo dengan Python 3.12.

```console
python -m pip install -r requirements.txt -r requirements-classifier.txt
python -m effichainqa --dataset data/hotpotqa/smoke_input.jsonl --ids data/hotpotqa/smoke_ids.json --mode recreate --output outputs/recreate-smoke-rerun.jsonl
python eval/scorer.py --gold data/hotpotqa/smoke_gold.jsonl --preds recreate=outputs/recreate-smoke-rerun.jsonl
```

Pemanggilan pertama mengunduh model sesuai revisi yang dikunci di
`effichainqa/decomposer_config.json` dan `effichainqa/reader.py`.
Verifikasi model nyata pada 10 soal smoke, termasuk contoh trace per jalur,
ada di [bagian FINA-16](#verifikasi-smoke-baseline-vs-recreate-fina-16).

## Verifikasi smoke baseline vs recreate (FINA-16)

Kedua mode memakai [10 ID smoke](data/hotpotqa/smoke_ids.json), BM25 (`k=5`),
dan [FLAN-T5-small dengan batas konteks 400 token](docs/READER.md). Konfigurasi
recreate saat ini memakai aturan dekomposisi dari PR #19 serta prompt
bridge/comparison/repair `v2` untuk pertanyaan di luar aturan. Semua soal smoke
memakai aturan, sehingga run berikut cukup memakai reader dan classifier di CPU.

Jalankan dari root repo di CMD setelah setup. Pakai nama output baru pada
setiap run.

```cmd
set "OMP_NUM_THREADS=4"
set "DECOMPOSER_OLLAMA_MODEL="
python -m effichainqa --dataset data/hotpotqa/smoke_input.jsonl --ids data/hotpotqa/smoke_ids.json --mode baseline --output outputs/baseline-smoke-rerun.jsonl
python -m effichainqa --dataset data/hotpotqa/smoke_input.jsonl --ids data/hotpotqa/smoke_ids.json --mode recreate --output outputs/recreate-smoke-v2-rerun.jsonl
python scripts/check_smoke_traces.py --baseline outputs/baseline-smoke-rerun.jsonl --recreate outputs/recreate-smoke-v2-rerun.jsonl
python eval/scorer.py --gold data/hotpotqa/smoke_gold.jsonl --preds baseline=outputs/baseline-smoke-rerun.jsonl recreate=outputs/recreate-smoke-v2-rerun.jsonl
```

| Mode | N | `ok` | `fallback` | `error` | EM | F1 | Empty/Failed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 10 | 10 | 0 | 0 | 30% | 30% | 0 |
| Recreate, konfigurasi v2 | 10 | 10 | 0 | 0 | 20% | 20% | 0 |

Latensi bergantung pada perangkat dan pemuatan model. Trace referensi tersedia
untuk [baseline](outputs/fina16-baseline-verified.jsonl) dan
[recreate v2](outputs/recreate-tuning-smoke.jsonl). Run historis
[recreate v1](outputs/fina16-recreate-smoke.jsonl) mencapai EM/F1 30% dengan
3 `ok` dan 7 `fallback` pada kode `7ca7839`. Rincian kedua versi dan hasil uji
terpisah 10 ID tersedia di [catatan tuning](docs/RECREATE_TUNING.md).

Ikuti [panduan demo](docs/DEMO.md) untuk menjalankan ulang atau menampilkan
satu trace bridge dan satu comparison.

## Benchmark historis 100 soal baseline vs recreate (FINA-11)

Benchmark penuh pada 100 soal terkunci (`data/hotpotqa/eval_ids.json`: 80 bridge, 20 comparison) dijalankan pada NVIDIA GeForce RTX 3050 6GB (`PyTorch 2.11.0+cu128`, `DECOMPOSER_DEVICE=cuda`) dengan bobot model, revisi, dan decoding greedy identik (`exact_id_and_order_match = True`).

| Mode | N | EM (%) | F1 (%) | Empty/Failed | Median latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 100 | 27,00 | 40,07 | 0 | 98,21 |
| `recreate` | 100 | 19,00 | 31,66 | 1 | 2.881,32 |

- Laporan & diagnostik benchmark: [`docs/BENCHMARK.md`](docs/BENCHMARK.md), [`docs/fina11-benchmark.json`](docs/fina11-benchmark.json)
- Trace penuh 100 soal: [`outputs/fina11-baseline-eval.jsonl`](outputs/fina11-baseline-eval.jsonl), [`outputs/fina11-recreate-eval.jsonl`](outputs/fina11-recreate-eval.jsonl)
- Prediksi per ID: [`outputs/fina11-preds-baseline.jsonl`](outputs/fina11-preds-baseline.jsonl), [`outputs/fina11-preds-recreate.jsonl`](outputs/fina11-preds-recreate.jsonl)

Perintah berikut menghitung ulang metrik dari trace benchmark v1 yang tersimpan.
Untuk menjalankan kembali pipeline benchmark v1, lihat
[revisi dan perintah di panduan demo](docs/DEMO.md#paket-akhir).

```cmd
python eval/scorer.py --gold data/hotpotqa/eval_gold.jsonl --preds baseline=outputs/fina11-baseline-eval.jsonl recreate=outputs/fina11-recreate-eval.jsonl
```

## Benchmark GPU lanjutan pada 100 ID FINA-11

Pada RTX 2050, baseline dan recreate sama-sama memakai Qwen2.5 3B Q4_K_M
melalui Ollama, BM25 `k=5`, dan kandidat per soal yang sama.

| Mode | EM | F1 | Median (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Baseline GPU | 37,00% | 47,19% | 540,59 | 707,86 |
| Recreate GPU dengan pemilih jawaban | 35,00% | 45,23% | 2.439,31 | 3.820,26 |

Recreate tertinggal 2,00 poin EM dan 1,96 poin F1 dari baseline sepadan.
Sebanyak 93 soal menyelesaikan dua hop dan 7 soal memakai fallback. Kode dan
trace eksperimen dikunci pada commit `6554d1a`. [Perintah CMD dan artefak benchmark GPU](docs/RECREATE_BENCHMARK_TUNING.md)

## Eksperimen retrieval hybrid (FINA-17)

Opsi retrieval hybrid menggabungkan BM25 dan dense embedding `sentence-transformers/all-MiniLM-L6-v2` (384-dim, cache `safetensors` untuk 1.092 kandidat unik) melalui *reciprocal rank fusion* (`k=60`). Recall@5 meningkat dari **50,00% -> 70,00%** pada smoke (10 soal) dan **51,50% -> 54,50%** pada eval (100 soal), serta menaikkan EM/F1 single-pass smoke dari **30,00% -> 40,00%** (`+56,54 ms`).

- Kode & laporan: [`effichainqa/hybrid_retriever.py`](effichainqa/hybrid_retriever.py), [`docs/HYBRID.md`](docs/HYBRID.md), [`docs/hybrid-smoke.json`](docs/hybrid-smoke.json)
- Cache & trace FINA-17: [`artifacts/fina17/embedding_cache.safetensors`](artifacts/fina17/embedding_cache.safetensors), [`outputs/fina17-baseline-bm25-smoke.jsonl`](outputs/fina17-baseline-bm25-smoke.jsonl), [`outputs/fina17-baseline-hybrid-smoke.jsonl`](outputs/fina17-baseline-hybrid-smoke.jsonl), [`outputs/fina17-multihop-recreate-4ids.jsonl`](outputs/fina17-multihop-recreate-4ids.jsonl), [`outputs/fina17-multihop-hybrid-4ids.jsonl`](outputs/fina17-multihop-hybrid-4ids.jsonl)

```powershell
python eval/scorer.py --gold data/hotpotqa/smoke_gold.jsonl --preds bm25=outputs/fina17-baseline-bm25-smoke.jsonl hybrid=outputs/fina17-baseline-hybrid-smoke.jsonl
```

## Laporan hasil dan analisis kesalahan (FINA-12)

Laporan lengkap metode, diagram arsitektur, referensi Tabel 5 paper EffiChainQA (`44,34` dan `34,28` EM), bedah 4 trace per tahap (`2 bridge` & `2 comparison`), serta tabel ketertelusuran artefak tersedia pada:

- Laporan Markdown GitHub: [`docs/REPORT.md`](docs/REPORT.md)
- Laporan akademik LaTeX: [`revised-main.tex`](revised-main.tex)
- Proyek LaTeX FinalML (Underleaf): [https://underleaf.fariqdoing.tech/project/cfe51cdb272dd240bc6002a8](https://underleaf.fariqdoing.tech/project/cfe51cdb272dd240bc6002a8)

```powershell
python scripts/check_markdown_links.py
python scripts/validate_tex.py
pdflatex -interaction=nonstopmode revised-main.tex
```

## Decomposer

Adapter `decompose(question, type)` memecah soal bridge atau comparison menjadi
tepat dua subpertanyaan. Untuk bridge, `q2` memakai placeholder literal
`{bridge}`. Untuk comparison, kedua subpertanyaan independen dan tidak memakai
placeholder. Model, revisi, prompt, dan contoh output dijelaskan di
[docs/DECOMPOSER.md](docs/DECOMPOSER.md).

Jalankan unit test tanpa mengunduh model:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

Pengecekan dengan model nyata:

```powershell
.\.venv\Scripts\python.exe scripts/check_decomposer.py --output docs/decomposer-examples.json
```

Pertama kali, siapkan environment dan dependensi seperti di
[docs/DECOMPOSER.md](docs/DECOMPOSER.md). Model `Qwen/Qwen2.5-1.5B-Instruct`
(sekitar 3 GB) diunduh otomatis saat pengecekan pertama.

## Scorer

Scorer memakai normalisasi, exact match (EM), dan F1 yang sama dengan
evaluator resmi HotpotQA (`hotpot_evaluate_v1.py`). Prediksi dicocokkan ke
gold berdasarkan `_id` atau `id`. Jawaban kosong atau gagal (`failed: true`,
`status: error`, atau jawaban kosong setelah normalisasi) dihitung nol dan
masuk kolom `Empty/Failed`. Median latency dihitung dari `latency_ms` atau
`latency` pada trace; ID tanpa prediksi tidak menyumbang latency.

Jalankan fixture test:

```powershell
py -3.12 -m unittest discover -s eval -p "test_*.py" -v
```

Hasilkan tabel metrik dari file prediksi contoh:

```powershell
py -3.12 eval/scorer.py --gold fixtures/gold.example.jsonl --preds baseline=fixtures/sample_preds_baseline.jsonl
```

Trace runner juga bisa dibaca langsung karena scorer mengenali `answer`,
`status`, dan `latency_ms`:

```powershell
py -3.12 eval/scorer.py --gold data/hotpotqa/eval_gold.jsonl --preds baseline=traces/baseline.jsonl recreate=traces/recreate.jsonl
```

Simpan hasil sebagai JSON, dan secara opsional evaluasi hanya pada ID yang
selesai di semua mode:

```powershell
py -3.12 eval/scorer.py --gold fixtures/gold.example.jsonl --preds baseline=fixtures/sample_preds_baseline.jsonl --intersection --output-json fixtures/sample_report.json
```
