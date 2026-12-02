# Tuning dekomposisi recreate

Eksperimen ini berangkat dari `e70a744`, yaitu `main` setelah paket FINA-16
selesai. Kode eksperimen dibekukan di `9cf5893` sebelum run pada set uji
terpisah. Target smoke adalah 10 trace `ok` dengan query, judul bukti, dan
jawaban perantara pada jalur multi-hop.

## Perubahan

Dekomposer mencoba aturan berbasis konstruksi pertanyaan untuk beberapa bentuk
bridge dan comparison. Aturan mengambil entitas dan atribut dari teks pertanyaan.
Validator yang sama memeriksa hasilnya sebelum runner menjalankan kedua hop.
Pertanyaan di luar konstruksi yang didukung memakai model dengan prompt dan
instruksi perbaikan v2. Fallback pertanyaan asli tetap berlaku jika dekomposisi
model gagal validasi setelah retry.

## Hasil

| Set | N | `ok` | `fallback` | `error` | EM | F1 | Median latensi |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Smoke FINA-16 sebelum tuning | 10 | 3 | 7 | 0 | 30% | 30% | 307.193,44 ms |
| Smoke tuning | 10 | 10 | 0 | 0 | 20% | 20% | 2.458,16 ms |
| Uji terpisah setelah tuning | 10 | 10 | 0 | 0 | 20% | 28% | 3.571,64 ms |

Smoke memakai 10 ID FINA-16 yang menjadi bahan tuning. Seluruh 10 soal memakai
aturan konstruksi dan memiliki bukti untuk `hop1`, `hop2`, dan `original`.
Semua trace comparison memiliki dua jawaban perantara. Semua trace bridge
memiliki jawaban perantara dan query hop2 yang sudah diisi.

Uji terpisah memakai lima ID pertama per tipe gold dari urutan
`data/hotpotqa/eval_ids.json`. Pemilihan selesai sebelum run dimulai. Daftarnya terkunci di
[`fixtures/recreate-tuning-holdout-ids.json`](../fixtures/recreate-tuning-holdout-ids.json)
dan seluruh ID berbeda dari smoke. Kesepuluh soal tes memakai model lokal
dan menghasilkan trace dengan bukti untuk `hop1`, `hop2`, dan `original`.
Pipeline menerima pertanyaan dan kandidat bukti. Label gold dipakai untuk
menyeimbangkan pemilihan ID dan jawaban gold dipakai untuk scoring.

Pada smoke, jumlah trace lengkap meningkat dari 3 menjadi 10, sementara EM
dan F1 masing-masing turun 10 poin persentase. Hasil ini mengukur penyelesaian
jalur dan akurasi jawaban sebagai dua hal yang berbeda.

- [Trace smoke tuning](../outputs/recreate-tuning-smoke.jsonl)
- [Trace uji terpisah](../outputs/recreate-tuning-holdout.jsonl)

## Reproduksi

Run memakai Python 3.12.10, PyTorch `2.15.0+cpu`, Transformers `5.24.1`,
dan scikit-learn `1.7.2`. Reader FLAN-T5-small tetap memakai revisi
`0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab`, BM25 `k=5`, dan batas
konteks 400 token. Soal di luar aturan memakai Qwen2.5 3B Q4_K_M di Ollama
`0.40.6` pada GPU. Digest model Ollama yang dipakai adalah
`357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`.

Jalankan dari root repo di CMD dengan server Ollama aktif pada
`127.0.0.1:11434`.

```cmd
python -m pip install -r requirements.txt -r requirements-classifier.txt
ollama pull qwen2.5:3b
set "DECOMPOSER_OLLAMA_MODEL=qwen2.5:3b"
set "OMP_NUM_THREADS=4"
python -m effichainqa --dataset data/hotpotqa/smoke_input.jsonl --ids data/hotpotqa/smoke_ids.json --mode recreate --output outputs/tuning-smoke-rerun.jsonl
python scripts/check_smoke_traces.py --baseline outputs/fina16-baseline-verified.jsonl --recreate outputs/tuning-smoke-rerun.jsonl
python -m effichainqa --dataset data/hotpotqa/eval_input.jsonl --ids fixtures/recreate-tuning-holdout-ids.json --mode recreate --output outputs/tuning-holdout-rerun.jsonl
python eval/scorer.py --gold data/hotpotqa/smoke_gold.jsonl --preds before=outputs/fina16-recreate-smoke.jsonl tuned=outputs/tuning-smoke-rerun.jsonl
python eval/scorer.py --gold data/hotpotqa/eval_gold.jsonl --preds tuned=outputs/tuning-holdout-rerun.jsonl --intersection
```

Untuk skor uji terpisah, pastikan trace memuat tepat 10 ID fixture dan kolom
`N` di tabel scorer menunjukkan 10.
