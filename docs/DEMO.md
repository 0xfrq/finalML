# Demo dan paket akhir FinalML

[Repositori FinalML](https://github.com/0xfrq/finalML) ·
[README dan setup](../README.md) · [Laporan hasil](REPORT.md)

## Demo interaktif

Buka [notebook Jupyter](../FinalML_Workflow.ipynb), nyalakan Ollama, lalu jalankan
sel hingga panel **Demo tanya jawab** muncul. Pilih contoh bridge atau comparison,
atau ketik pertanyaan sendiri. Pilih Baseline untuk satu pencarian, atau Recreate
untuk melihat klasifikasi, dekomposisi, pencarian dua hop, dan pemilihan jawaban.
Klik tahap untuk melihat kueri, bukti, kandidat jawaban, dan waktunya. Pertanyaan
sendiri memakai koleksi passage HotpotQA yang tersedia di repo.

## Contoh trace yang tersimpan

Dua contoh memakai hasil pengujian cepat dekomposisi v2. Buka [trace baseline](../outputs/fina16-baseline-verified.jsonl)
dan [trace recreate v2](../outputs/recreate-tuning-smoke.jsonl), lalu cari ID
di bawah. Gunakan trace tersebut jika perangkat evaluasi sedang dipakai.
Kolom `retrievals` mencatat judul kandidat per kueri. Langkah penggabungan di
bawah mengikuti implementasi recompose, sebelum reader memotong konteks sesuai
anggaran token.

## 1. Bridge — `5a7db0915542990b8f503a30`

**Pertanyaan asli** — What German philosopher, economist and political theorist
was Jakob Lukas Schabelitz a friend and associate of?

**Prediksi classifier** — `bridge`. **Status recreate** — `ok`.

| Langkah | Kueri atau hasil reader | Judul kandidat dalam urutan BM25 |
| --- | --- | --- |
| `hop1` | Who was Jakob Lukas Schabelitz a friend and associate of? → `Karl Marx and Frederick Engels` | Jakob Lukas Schabelitz, Ludwig Heinrich von Jakob, Tatjana Višak, James Mill, Murray Rothbard |
| `hop2` | What was Karl Marx and Frederick Engels's profession? | Jakob Lukas Schabelitz, Karl Marx, James Mill, Murray Rothbard, Ludwig Heinrich von Jakob |
| `original` | Pertanyaan asli | Jakob Lukas Schabelitz, Ludwig Heinrich von Jakob, Karl Marx, James Mill, Vladimir Jovanović |

1. Masukkan jawaban `hop1` ke `{bridge}` pada subsoal kedua untuk membentuk kueri `hop2`.
2. Gabungkan passage dengan prioritas `hop2` → `hop1` → `original` dan hilangkan duplikat.
3. Reader akhir memakai kandidat gabungan tersebut, dengan passage `hop2`
   berprioritas, sebagai konteks. FLAN-T5-small juga menerima pertanyaan asli
   dan pasangan subsoal/jawaban `hop1` sebagai hint.

**Jawaban akhir recreate** — `Karl Marx`. **Gold** — `Karl Marx`.
Skor per soal EM 1 dan F1 1. Jawaban perantara memuat dua nama, sementara
reader memilih satu untuk jawaban akhir.

## 2. Comparison — `5a711ef85542994082a3e5ac`

**Pertanyaan asli** — Which hospital, the Psychiatric Institute of Washington or
Howard University Hospital, is known for serving the African American community
including former slaves?

**Prediksi classifier** — `comparison`. **Status recreate** — `ok`.

| Langkah | Kueri atau hasil reader | Judul kandidat dalam urutan BM25 |
| --- | --- | --- |
| `hop1` | Is Psychiatric Institute of Washington known for serving the African American community including former slaves? → `b).` | Howard University Hospital, Flat Rock, Georgia, Charles DeWitt Watts, Psychiatric Institute of Washington, John Markowitz |
| `hop2` | Is Howard University Hospital known for serving the African American community including former slaves? → `The hospital has served the African American community in the area for over 150 years` | Howard University Hospital, Flat Rock, Georgia, Charles DeWitt Watts, N. Louise Young, University Hospital Limerick |
| `original` | Pertanyaan asli | Howard University Hospital, Flat Rock, Georgia, John Markowitz, Charles DeWitt Watts, University Hospital Limerick |

1. Tunjukkan bahwa kueri kedua menyasar rumah sakit kedua tanpa memakai
   jawaban cabang pertama. `b).` adalah keluaran mentah reader dan tidak
   memberi bukti bermakna.
2. Selang-selingkan passage `hop1` dan `hop2`, hilangkan duplikat, lalu
   tambahkan passage `original` yang belum masuk.
3. FLAN-T5-small menjawab pertanyaan asli dengan konteks gabungan dan pasangan
   subsoal/jawaban dari kedua cabang sebagai hint.

**Jawaban akhir recreate** — `Howard University Hospital`. **Gold** —
`Howard University Hospital`. Skor per soal EM 1 dan F1 1.

Kedua soal dipilih karena menampilkan kedua jalur dengan jawaban akhir yang
sesuai. Untuk menilai set smoke lengkap, gunakan EM/F1 recreate **20%/20%**
pada 10 soal dan lihat [hasil tuning](RECREATE_TUNING.md).

## Jalankan ulang kedua contoh

Ikuti [setup Windows di README](../README.md#setup-di-windows), lalu jalankan
dari root repo di CMD. Dua ID terkunci di [fixture demo](../fixtures/fina18-demo-ids.json).
Gunakan nama output baru pada setiap run. Kedua soal dapat dijalankan di CPU.

```cmd
set "OMP_NUM_THREADS=4"
set "DECOMPOSER_OLLAMA_MODEL="
python -m effichainqa --dataset data/hotpotqa/smoke_input.jsonl --ids fixtures/fina18-demo-ids.json --mode baseline --output outputs/demo-baseline-rerun.jsonl
python -m effichainqa --dataset data/hotpotqa/smoke_input.jsonl --ids fixtures/fina18-demo-ids.json --mode recreate --output outputs/demo-recreate-rerun.jsonl
python scripts/check_smoke_traces.py --ids fixtures/fina18-demo-ids.json --baseline outputs/demo-baseline-rerun.jsonl --recreate outputs/demo-recreate-rerun.jsonl
python eval/scorer.py --gold data/hotpotqa/smoke_gold.jsonl --preds baseline=outputs/demo-baseline-rerun.jsonl recreate=outputs/demo-recreate-rerun.jsonl --intersection
```

Checker memeriksa dua ID berurutan, tipe classifier, jawaban perantara, dan
urutan judul BM25 hasil perhitungan ulang. Scorer memakai irisan dua ID yang
sudah diperiksa. Pastikan tabel `overall` menampilkan `N=2` untuk setiap mode.
Rerun referensi di CPU menghasilkan dua trace `ok` dan EM/F1 100%/100% untuk
masing-masing mode pada dua ID demo.

## Paket akhir

| Artefak | Akses |
| --- | --- |
| Setup dan perintah rerun | [README](../README.md), [smoke semua 10 ID](../README.md#verifikasi-smoke-baseline-vs-recreate-fina-16) |
| Workflow end-to-end | [Notebook Jupyter](../FinalML_Workflow.ipynb) untuk tanya jawab interaktif, verifikasi data, dan penghitungan skor |
| ID dan data | [ID benchmark 100](../data/hotpotqa/eval_ids.json), [ID smoke 10](../data/hotpotqa/smoke_ids.json), [ID demo 2](../fixtures/fina18-demo-ids.json), [kontrak dan sumber data](../data/hotpotqa/README_DATA.md) |
| Konfigurasi | [decomposer v2](../effichainqa/decomposer_config.json), [classifier](../artifacts/fina04/classifier_config.json), [reader](READER.md), [retriever](RETRIEVER.md) |
| Prediksi dan trace benchmark historis | [prediksi baseline](../outputs/fina11-preds-baseline.jsonl), [prediksi recreate](../outputs/fina11-preds-recreate.jsonl), [trace baseline](../outputs/fina11-baseline-eval.jsonl), [trace recreate](../outputs/fina11-recreate-eval.jsonl) |
| Trace pengujian cepat dan uji terpisah | [baseline](../outputs/fina16-baseline-verified.jsonl), [recreate v1](../outputs/fina16-recreate-smoke.jsonl), [recreate v2](../outputs/recreate-tuning-smoke.jsonl), [uji terpisah v2](../outputs/recreate-tuning-holdout.jsonl) |
| Benchmark GPU lanjutan, 100 ID | [Perintah rerun, konfigurasi, trace per ID, pemilihan jawaban, dan metrik](RECREATE_BENCHMARK_TUNING.md) |
| Metrik dan laporan | [metrik benchmark JSON](fina11-benchmark.json), [metrik smoke dan tuning](RECREATE_TUNING.md), [laporan Markdown](REPORT.md), [sumber laporan LaTeX](../revised-main.tex) |

Benchmark historis 100 soal memakai konfigurasi v1. Jalankan ulang skrip
benchmark pada revisi `52e46da` (revisi yang menyediakan skrip serta membawa
konfigurasi dari run `42a5997`) di direktori terpisah dan dengan GPU CUDA.
Reproduksi skor dari trace tersimpan dapat dijalankan langsung dari README.

```cmd
git worktree add --detach ..\finalML-fina11-v1 52e46da
cd /d ..\finalML-fina11-v1
python scripts/run_fina11_benchmark.py --device cuda
```

Skrip benchmark menulis ke path trace referensi di worktree terpisah.
Gunakan `--resume` hanya saat melanjutkan run yang terputus.
