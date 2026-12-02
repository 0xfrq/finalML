# FinalML — Reproduksi EffiChainQA

Proyek akhir Machine Learning untuk mereproduksi jalur bridge dan
comparison pada EffiChainQA dan membandingkannya dengan baseline
single-pass pada 100 soal HotpotQA dev FullWiki.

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
