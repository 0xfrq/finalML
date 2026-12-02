# Benchmark recreate dengan GPU

Eksperimen ini memakai 100 ID FINA-11 yang sudah terkunci. Targetnya adalah
defisit maksimal lima poin persentase pada EM dan F1 terhadap baseline.
Baseline historis memakai FLAN-T5-small. Pembanding eksperimental memakai
reader, model, decoding, perangkat, ID, dan BM25 yang sama dengan recreate GPU.

## Hasil 100 soal

| Mode | N | EM | F1 | Kosong/gagal | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline historis FINA-11 | 100 | 27,00% | 40,07% | 0 | 98,21 | 209,78 |
| Recreate historis FINA-11 | 100 | 19,00% | 31,66% | 1 | 2.881,32 | 7.385,05 |
| Baseline GPU, Qwen2.5 3B | 100 | 37,00% | 47,19% | 0 | 540,59 | 707,86 |
| Recreate GPU dengan pemilih jawaban | 100 | 35,00% | 45,23% | 0 | 2.439,31 | 3.820,26 |

Recreate GPU berada 2,00 poin EM dan 1,96 poin F1 di bawah baseline dengan
reader yang sama. Terhadap baseline historis, skor naik 8,00 poin EM dan 5,16
poin F1. Median recreate adalah 4,51 kali median baseline pada pasangan GPU
baru. Pengukuran mencakup dekomposisi, kedua hop, serta pembacaan tambahan
untuk memilih jawaban. Perbandingan latensi yang berpasangan memakai dua run
Qwen2.5 3B pada RTX 2050. Run historis berasal dari konfigurasi FINA-11.

| Tipe gold | N | EM baseline GPU | EM recreate GPU | F1 baseline GPU | F1 recreate GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bridge | 80 | 30,00% | 27,50% | 41,41% | 38,96% |
| Comparison | 20 | 65,00% | 65,00% | 70,33% | 70,33% |

Recreate mencatat **93 `ok`, 7 `fallback`, 0 `error`**. Untuk 93 trace `ok`,
checker mengonfirmasi bahwa kedua hop memiliki judul bukti dan jawaban
perantara. Pemilih mencatat 43 kandidat sepakat, 46 pilihan jawaban dari
bukti asli, dan 4 pilihan jawaban yang didukung passage unik hasil hop.
Kasus fallback tetap memakai jalur pertanyaan asli. Jika hanya kandidat
multi-hop yang dicatat sebelum pemilihan dipakai, beserta jawaban fallback di
tujuh soal tersebut, skor menjadi EM 26,00% dan F1 35,91%. Skor ini dihitung
dari kandidat dalam run yang sama. Pemilihan jawaban menjelaskan bagian
penting dari peningkatan skor.

- [Trace baseline GPU](https://github.com/0xfrq/finalML/blob/6554d1a0c89930be1ad13b620ef50103c46279f0/outputs/gpu-fina11-baseline.jsonl) · [Trace recreate GPU](https://github.com/0xfrq/finalML/blob/6554d1a0c89930be1ad13b620ef50103c46279f0/outputs/gpu-fina11-recreate.jsonl)
- [Kandidat dan keputusan per ID](https://github.com/0xfrq/finalML/blob/6554d1a0c89930be1ad13b620ef50103c46279f0/outputs/gpu-fina11-decisions.jsonl) · [Metrik scorer per split](https://github.com/0xfrq/finalML/blob/6554d1a0c89930be1ad13b620ef50103c46279f0/outputs/gpu-fina11-metrics.json)
- [Verifikasi urutan ID, cakupan hop, keputusan, dan p50/p95](https://github.com/0xfrq/finalML/blob/6554d1a0c89930be1ad13b620ef50103c46279f0/outputs/gpu-fina11-verification.json) · [Metadata runtime dan offload GPU](https://github.com/0xfrq/finalML/blob/6554d1a0c89930be1ad13b620ef50103c46279f0/outputs/gpu-fina11-runtime.json)

## Konfigurasi

- Qwen2.5 3B Q4_K_M melalui Ollama `0.40.6` di RTX 2050 4 GB, `num_ctx=3072`,
  suhu `0`, seed `42`, maksimal 32 token baru untuk jawaban dan 128 untuk
  dekomposisi. Digest model lokal
  `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`.
- Kedua mode menjalankan BM25 `k=5` dengan kumpulan kandidat yang sama. Reader
  mempertahankan urutan passage dari kueri asli, maksimal 5.200 karakter
  keseluruhan dan 1.040 karakter teks per passage. Recreate juga dapat menambah
  maksimal 1.400 karakter passage unik hasil hop ke konteks yang sama.
- Recreate tetap menjalankan classifier, dekomposer, dan recompose bridge atau
  comparison. Dekomposisi model memakai schema JSON `q1`/`q2` dan validator
  yang sama. Reader akhir memperlakukan subjawaban sebagai petunjuk sementara.
- Opsi `--ollama-evidence-selection` menjalankan pembacaan tambahan dari bukti
  pertanyaan asli setelah jalur multi-hop. Jika kandidat sepakat, hasil
  multi-hop dipakai. Jika berbeda, hasil hop dipilih bila berbentuk jawaban
  pendek yang muncul di bukti tambahan dan jawaban asli tidak muncul di bukti
  asli. Kasus konflik lainnya memakai kandidat pertanyaan asli. Sidecar
  menyimpan kedua jawaban kandidat dan keputusan per ID.
- Pemilihan konfigurasi memakai 20 ID dev FullWiki terpisah, 12 bridge dan
  8 comparison. Pemilihan memakai urutan ID terurut, acak dengan seed `271828`,
  dan mengecualikan seluruh ID smoke serta 100 ID FINA-11. File resmi FullWiki
  memiliki SHA-256 `2f1f3e594a3066a3084cc57950ca2713c24712adaad03af6ccce18d1846d5618`.
  Jawaban gold hanya dibaca oleh scorer. [ID pengembangan](https://github.com/0xfrq/finalML/blob/6554d1a0c89930be1ad13b620ef50103c46279f0/fixtures/gpu-tuning-dev-ids.json) · [HotpotQA](https://hotpotqa.github.io/)

## Pemilihan pada set pengembangan

| Varian Qwen2.5 3B | N | EM | F1 | p50 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 20 | 30,00% | 36,70% | 510,70 |
| Recreate dengan urutan gabungan lama | 20 | 20,00% | 23,03% | 2.509,40 |
| Recreate yang memprioritaskan passage asli | 20 | 25,00% | 28,03% | 2.375,72 |
| Recreate dengan pemilihan berbasis bukti | 20 | 30,00% | 37,51% | 2.769,42 |

[Metrik pengembangan](https://github.com/0xfrq/finalML/blob/6554d1a0c89930be1ad13b620ef50103c46279f0/outputs/gpu-dev-ablation.json)

Konfigurasi terakhir dikunci pada commit `afa4939` sebelum membuka hasil 100
ID evaluasi. Uji Qwen3 4B berpindah sebagian ke CPU dan menghasilkan baseline
pengembangan EM/F1 20,00%/27,02% dengan p50 4.562,81 ms. Run recreate untuk
Qwen3 dihentikan. Uji FLAN native CUDA berhenti saat memuat model di Windows.
Qwen2.5 3B terbukti berjalan penuh di GPU melalui Ollama.

## Reproduksi di Windows CMD

Buka worktree dari [commit eksperimen `6554d1a`](https://github.com/0xfrq/finalML/tree/6554d1a0c89930be1ad13b620ef50103c46279f0). Jalankan perintah dari worktree itu dengan server Ollama aktif dan Python 3.12. Dependensi reader bawaan diperlukan untuk mengimpor modul pipeline. Inferensi Qwen berjalan di Ollama.
Ganti nama file output pada pengulangan karena CLI melindungi file yang ada.

```cmd
git fetch origin tune/recreate-benchmark
git worktree add --detach ..\finalML-gpu-rerun 6554d1a0c89930be1ad13b620ef50103c46279f0
cd /d ..\finalML-gpu-rerun
python -m pip install -r requirements.txt -r requirements-classifier.txt
ollama pull qwen2.5:3b
set "OMP_NUM_THREADS=4"
python -c "from effichainqa.ollama_reader import OllamaReader; r = OllamaReader('qwen2.5:3b'); print(r('What is the capital of France?', [{'title':'France','text':'Paris is the capital of France.','score':None}]))"
ollama ps
python -m effichainqa --dataset data/hotpotqa/eval_input.jsonl --ids data/hotpotqa/eval_ids.json --mode baseline --ollama-qa-model qwen2.5:3b --output outputs/gpu-fina11-baseline-rerun.jsonl
python -m effichainqa --dataset data/hotpotqa/eval_input.jsonl --ids data/hotpotqa/eval_ids.json --mode recreate --ollama-qa-model qwen2.5:3b --ollama-evidence-selection --decision-output outputs/gpu-fina11-decisions-rerun.jsonl --output outputs/gpu-fina11-recreate-rerun.jsonl
python eval/scorer.py --gold data/hotpotqa/eval_gold.jsonl --preds archived_baseline=outputs/fina11-baseline-eval.jsonl archived_recreate=outputs/fina11-recreate-eval.jsonl gpu_baseline=outputs/gpu-fina11-baseline-rerun.jsonl gpu_recreate=outputs/gpu-fina11-recreate-rerun.jsonl --output-json outputs/gpu-fina11-metrics-rerun.json
ollama ps
```

Warm-up dilakukan sebelum waktu per soal dicatat. Periksa `ollama ps` dan
pastikan model tercatat `100% GPU` dengan konteks 3.072 sebelum dan sesudah run.
