# FinalML — Reproduksi EffiChainQA

Proyek akhir Machine Learning untuk mereproduksi jalur bridge dan
comparison pada EffiChainQA dan membandingkannya dengan baseline
single-pass pada 100 soal HotpotQA dev FullWiki.

[Eksperimen tuning recreate dan uji terpisah](docs/RECREATE_TUNING.md)

## Setup di Windows

Jalankan dari root repo dengan Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -c "from effichainqa.contracts import QuestionInput, TraceRecord; print('Contracts OK')"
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

Verifikasi ini menjalankan 10 soal smoke HotpotQA yang sama pada kedua mode
dari CLI terbaru, memeriksa kontrak trace, rute classifier, judul bukti, dan
alasan fallback, lalu menilai jawaban dengan scorer. Input pipeline hanya
berisi `id`, `question`, dan `candidates`; gold dibaca oleh checker dan scorer.

Konfigurasi run:

- Kode pipeline: `7ca7839` (FINA-10) di atas `3ce288b` (FINA-9).
- Decomposer: `Qwen/Qwen2.5-1.5B-Instruct` revisi
  `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, prompt bridge/comparison/repair
  `v1`, greedy, `max_new_tokens=128`.
- Reader: `google/flan-t5-small` revisi
  `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab`, batas konteks 400 token,
  `max_new_tokens=16`, greedy.
- Retriever: BM25 dengan `k=5`; kandidat berasal dari soal yang diproses.
- Lingkungan: CPU, `OMP_NUM_THREADS=4`, Python 3.12.10, PyTorch
  `2.15.0+cpu`, Transformers `5.24.1`, scikit-learn `1.7.2`.

Perintah reproduksi (dari root repo; pilih nama output baru karena CLI menolak
menimpa file):

```powershell
$env:OMP_NUM_THREADS = '4'
python -m effichainqa --dataset data/hotpotqa/smoke_input.jsonl --ids data/hotpotqa/smoke_ids.json --mode baseline --output outputs/baseline-smoke-rerun-2.jsonl
python -m effichainqa --dataset data/hotpotqa/smoke_input.jsonl --ids data/hotpotqa/smoke_ids.json --mode recreate --output outputs/recreate-smoke-rerun-2.jsonl
python scripts/check_smoke_traces.py --baseline outputs/baseline-smoke-rerun-2.jsonl --recreate outputs/recreate-smoke-rerun-2.jsonl
python eval/scorer.py --gold data/hotpotqa/smoke_gold.jsonl --preds baseline=outputs/baseline-smoke-rerun-2.jsonl recreate=outputs/recreate-smoke-rerun-2.jsonl
```

Hasil aktual pada 2 Desember 2026 (run recreate 15:43-16:33 waktu lokal):

| Mode | N | EM (%) | F1 (%) | Empty/Failed | Median latency (ms) |
| --- | --- | --- | --- | --- | --- |
| baseline | 10 | 30,00 | 30,00 | 0 | 886,22 |
| recreate | 10 | 30,00 | 30,00 | 0 | 307.193,44 |

Kedua trace berisi 10 ID dalam urutan yang sama. Baseline selesai untuk semua
10 soal. Recreate menghasilkan 3 trace selesai (1 bridge, 2 comparison) dan
7 fallback tanpa error. Fallback terjadi karena validator menolak output
dekomposer: 4 bridge dengan q2 berupa pernyataan, serta 3 comparison yang
subpertanyaannya menyasar entitas yang sama atau tidak menyebut entitas asli.
Semua fallback menjawab pertanyaan asli, dan kesepuluh jawaban recreate identik
dengan baseline. Karena itu EM/F1 recreate sama dengan baseline; angka ini
menunjukkan fallback mempertahankan jawaban baseline, bukan bahwa dekomposisi
berhasil pada semua soal.
Pemeriksaan bukti, jawaban, dan alasan fallback dilakukan oleh
[`scripts/check_smoke_traces.py`](scripts/check_smoke_traces.py).

Contoh nyata per jalur (trace lengkap di
[`docs/recreate-examples.json`](docs/recreate-examples.json)):

- Bridge `5a8587dd5542997b5ce40000`: q1 "Who were the Basham brothers that
  appeared with World Wrestling Entertainment (WWE)?" menghasilkan
  `Danny Basham`; q2 "Which program did Danny Basham participate in in 2007?"
  menghasilkan `Raw` (jawaban model; gold `Total Nonstop Action Wrestling`).
- Comparison `5ae4ebeb55429908b63264bb`: q1 tentang distrik Jiujiang
  menghasilkan `Nanhai District`, q2 tentang distrik Ruzhou menghasilkan
  `Yuexiu District`, lalu jawaban akhir `no` (gold `no`).

Trace: [baseline](outputs/fina16-baseline-verified.jsonl),
[recreate](outputs/fina16-recreate-smoke.jsonl).

## Benchmark 100 soal baseline vs recreate (FINA-11)

Benchmark penuh pada 100 soal terkunci (`data/hotpotqa/eval_ids.json`: 80 bridge, 20 comparison) dijalankan pada NVIDIA GeForce RTX 3050 6GB (`PyTorch 2.11.0+cu128`, `DECOMPOSER_DEVICE=cuda`) dengan bobot model, revisi, dan decoding greedy identik (`exact_id_and_order_match = True`).

| Mode | N | EM (%) | F1 (%) | Empty/Failed | Median latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 100 | 27,00 | 40,07 | 0 | 98,21 |
| `recreate` | 100 | 19,00 | 31,66 | 1 | 2.881,32 |

- Laporan & diagnostik benchmark: [`docs/BENCHMARK.md`](docs/BENCHMARK.md), [`docs/fina11-benchmark.json`](docs/fina11-benchmark.json)
- Trace penuh 100 soal: [`outputs/fina11-baseline-eval.jsonl`](outputs/fina11-baseline-eval.jsonl), [`outputs/fina11-recreate-eval.jsonl`](outputs/fina11-recreate-eval.jsonl)
- Prediksi per ID: [`outputs/fina11-preds-baseline.jsonl`](outputs/fina11-preds-baseline.jsonl), [`outputs/fina11-preds-recreate.jsonl`](outputs/fina11-preds-recreate.jsonl)

```powershell
python scripts/run_fina11_benchmark.py --device cuda
python eval/scorer.py --gold data/hotpotqa/eval_gold.jsonl --preds baseline=outputs/fina11-baseline-eval.jsonl recreate=outputs/fina11-recreate-eval.jsonl
```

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
