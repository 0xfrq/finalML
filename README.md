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
