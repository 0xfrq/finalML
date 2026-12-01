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
- [Contoh keluaran runner](fixtures/trace.example.jsonl)

Ketiga format memakai ID yang sama untuk mencocokkan soal, jawaban gold,
dan prediksi. Pipeline membaca pertanyaan dan kandidat passage. Scorer
membaca jawaban gold dan trace.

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
