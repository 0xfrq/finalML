# Benchmark Baseline vs Recreate pada 100 Soal HotpotQA Eval (FINA-11)

Laporan ini mendokumentasikan hasil benchmark resmi **100 soal terkunci** (`data/hotpotqa/eval_ids.json`: 80 `bridge`, 20 `comparison`) antara mode **`baseline`** (single-pass BM25 + FLAN-T5-small) dan mode **`recreate`** (Classifier + Decomposer Qwen2.5-1.5B + RecomposeNet Bridge/Comparison + BM25 + FLAN-T5-small).

Hasil di halaman ini berasal dari run FINA-11. Eksperimen lanjutan menjalankan
ulang kedua mode pada 100 ID yang sama dengan Qwen2.5 3B di RTX 2050 dan
mencapai gap 2,00 poin EM serta 1,96 poin F1. [Hasil, trace, dan perintah benchmark GPU lanjutan](RECREATE_BENCHMARK_TUNING.md)

---

## 1. Konfigurasi Eksperimen, Commit, Perangkat, & Artefak

| Komponen / Info | Nilai |
| :--- | :--- |
| **Base Git Commit** | `42a59976ba74b19227ed1bea72dcbdf44c954099` (`main`, setelah merge FINA-10 & FINA-16) |
| **Waktu Eksekusi (UTC)** | `2026-12-02T10:58:33Z` (17:48–17:58 WIB) |
| **Perangkat & OS** | Windows 11 (`AMD64`, 16 CPU threads), **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (`6143.5 MiB` VRAM, CUDA `12.8`) |
| **Runtime & Pustaka** | Python `3.13.17` (Conda `research`), `torch 2.11.0+cu128`, `transformers 5.24.1`, `scikit-learn 1.7.2`, `joblib 1.5.2` |
| **Classifier (FINA-4)** | `artifacts/fina04/classifier.joblib` (TF-IDF + LogisticRegression) |
| **Decomposer (FINA-15)** | `Qwen/Qwen2.5-1.5B-Instruct` rev `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, prompt `v1` + repair `v1`, `max_new_tokens=128`, `do_sample=False`, `device=cuda` (`DECOMPOSER_DEVICE=cuda`), `dtype=auto` (`bfloat16`) |
| **Retriever (FINA-5)** | `BM25Okapi` (`k1=1.5`, `b=0.75`, `DEFAULT_TOP_K=5`) |
| **Reader (FINA-14)** | `google/flan-t5-small` rev `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab`, `max_context_tokens=400`, `max_input_tokens=512`, `max_new_tokens=16`, `num_beams=1`, `do_sample=False`, `device=cuda` |
| **Durasi Eksekusi** | Pre-load model: `4,36 s` (classifier+reader) + `197,63 s` (unduh+load Qwen 1.5B); Run `baseline`: **`11,07 s`**; Run `recreate`: **`341,22 s`** (~5,7 menit) |

### Daftar File Artefak (Dapat Dilacak per ID)
- **Trace JSONL (`TraceRecord` lengkap per ID):**
  - `outputs/fina11-baseline-eval.jsonl` (100 baris)
  - `outputs/fina11-recreate-eval.jsonl` (100 baris)
- **File Prediksi JSONL (`_id`, `prediction`, `failed`, `status`, `latency_ms`):**
  - `outputs/fina11-preds-baseline.jsonl`
  - `outputs/fina11-preds-recreate.jsonl`
- **Laporan JSON Terstruktur (metadata, tabel, diagnosa, & diff per ID):**
  - [docs/fina11-benchmark.json](fina11-benchmark.json)

---

## 2. Verifikasi Kesamaan ID (`eval_ids.json`)

Sebelum menghitung selisih skor, kesamaan daftar dan urutan ID kedua mode telah diverifikasi:
- **Total ID terkunci:** `100` (`80 bridge`, `20 comparison`)
- **`baseline` selesai:** `100/100` (`Empty/Failed = 0`)
- **`recreate` selesai:** `100/100` (`Empty/Failed = 1` karena output `"=>"` ter-normalisasi menjadi kosong pada ID `5ae077735542993d6555eb6d`)
- **Status kesamaan ID & urutan:** **`exact_match = True`** (`[r["id"] for r in baseline] == eval_ids == [r["id"] for r in recreate]`), bukan hasil parsial (`is_partial = False`).

---

## 3. Tabel Hasil Benchmark Utama (`baseline` vs `recreate`)

### A. Evaluasi Penuh pada 100 ID Terkunci (`eval/scorer.py`)

| Mode | Split | N | EM (%) | F1 (%) | Empty/Failed | Median Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | overall | 100 | 27.00 | 40.07 | 0 | 98.21 |
| `baseline` | bridge | 80 | 21.25 | 36.96 | 0 | 98.21 |
| `baseline` | comparison | 20 | 50.00 | 52.50 | 0 | 99.19 |
| `recreate` | overall | 100 | 19.00 | 31.66 | 1 | 2881.32 |
| `recreate` | bridge | 80 | 12.50 | 27.08 | 1 | 2808.35 |
| `recreate` | comparison | 20 | 45.00 | 50.00 | 0 | 3236.87 |

### B. Selisih Skor (`recreate - baseline`) pada 100 ID Identik

| Split | N | $\Delta$ EM (pp) | $\Delta$ F1 (pp) | $\Delta$ Empty/Failed | $\Delta$ Median Latency (ms) | Rasio Latensi |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **overall** | 100 | **-8.00** | **-8.41** | +1 | +2783.11 | ~29,3× |
| **bridge** | 80 | **-8.75** | **-9.88** | +1 | +2710.14 | ~28,6× |
| **comparison** | 20 | **-5.00** | **-2.50** | 0 | +3137.68 | ~32,6× |

### C. Evaluasi Irisan Non-Gagal (`eval/scorer.py --intersection`, $N = 99$)

| Mode | Split | N | EM (%) | F1 (%) | Empty/Failed | Median Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | overall | 99 | 26.26 | 39.46 | 0 | 98.14 |
| `baseline` | bridge | 79 | 20.25 | 36.16 | 0 | 98.14 |
| `baseline` | comparison | 20 | 50.00 | 52.50 | 0 | 99.19 |
| `recreate` | overall | 99 | 19.19 | 31.98 | 0 | 2912.85 |
| `recreate` | bridge | 79 | 12.66 | 27.42 | 0 | 2813.24 |
| `recreate` | comparison | 20 | 45.00 | 50.00 | 0 | 3236.87 |

---

## 4. Penjelasan Perubahan terhadap Baseline & Pelacakan per ID

### A. Diagnosa Komponen Pipeline
1. **Akurasi Classifier (FINA-4):** `93/100` (**93,00%** overall; `bridge` **95,00%** [76/80]; `comparison` **85,00%** [17/20]).
2. **Distribusi Status `recreate`:**
   - **Overall:** `60` selesai multi-hop (`status="ok"`), `40` fallback ke single-pass pertanyaan asli (`status="fallback"`), `0` runtime error.
   - **Bridge (80):** `49 ok`, `31 fallback`.
   - **Comparison (20):** `11 ok`, `9 fallback`.
   - **Penyebab fallback dekomposer (40 kasus):** `bridge_q2_not_wh` (`27` kasus — Qwen 1.5B menghasilkan pernyataan `{bridge} ...` bukan kalimat tanya `wh`), `comparison_same_entity` (`6`), `bridge_placeholder_error` (`6`), `comparison_missing_entity` (`1`).
3. **Ringkasan Perubahan Jawaban per ID ($N = 100$):**
   - `68` ID menghasilkan jawaban **identik** dengan baseline (termasuk seluruh 40 kasus fallback + 28 kasus multi-hop yang konvergen ke jawaban sama).
   - `3` ID **meningkat** (`recreate F1 > baseline F1`).
   - `14` ID **menurun** (`8` kehilangan EM `1.0 -> 0.0`, `6` kehilangan F1 parsial).
   - `15` ID berubah teks jawaban namun skor EM/F1 tetap sama (`0.0 -> 0.0` atau F1 sama).

### B. Pelacakan Kasus yang Meningkat (`3` ID)

| ID | Tipe | Gold | Baseline | Recreate | F1 ($\Delta$) | Penjelasan Singkat |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `5adc393f5542996e685252e7` | comparison | `director, and producer` | `screenwriter` | `theatre director, playwright, film director, producer and screenwriter, poet` | `0.00 -> 0.50` | Cabang `q1` & `q2` berhasil menemukan profesi Maher Sabry & Til Schweiger (`director`, `producer`). |
| `5a80afcf554299485f5986b9` | bridge | `David McCurdy` | `Harry Clifton "Curley" Byrd` | `David Boren` | `0.00 -> 0.50` | Retrieval multi-hop mengarah ke artikel *Boren-McCurdy* sehingga token `David` cocok parsial. |
| `5a83870f554299123d8c2149` | bridge | `Conservative Party` | `Whig` | `Labour Party` | `0.00 -> 0.50` | Jawaban akhir memuat kata `Party` yang cocok parsial dengan gold. |

### C. Pelacakan Kasus Penurunan EM (`8` ID: `EM 1.0 -> 0.0`) & Akar Masalah

| ID | Tipe | Gold | Baseline (EM=1) | Recreate (EM=0) | Subjawaban (`a1` / `[a1,a2]`) | Akar Masalah |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `5ac0b1835542992a796ded65` | bridge | `Viglen` | `Viglen` | `Sulgrave Partners LLC` | `['Sulgrave Partners LLC']` | **Propagasi error Hop-1:** `a1` salah membelokkan bukti hop-2 dan hint akhir. |
| `5abce1fa5542993a06baf993` | bridge | `Irish` | `Irish` | `British` | `['Bosie']` | **Propagasi error Hop-1:** `a1` menjawab julukan Alfred Douglas (`Bosie`), bukan Oscar Wilde. |
| `5ae763aa5542995703ce8c09` | bridge | `William Dwight Schultz` | `William Dwight Schultz` | `Isaac Hayes` | `['Isaac Hayes']` | **Propagasi error Hop-1:** reader kecil salah mengekstrak pengisi suara di hop-1, lalu hint mendorong reader akhir menyalin `Isaac Hayes`. |
| `5a8b98665542995d1e6f1413` | bridge | `Jay Schottenstein` | `Jay Schottenstein` | `Zayre` | `['Zayre']` | **Drift dekomposisi:** Qwen memecah soal menjadi *"Which company was founded..."* alih-alih mencari nama orang. |
| `5ac3dfee554299204fd21eab` | bridge | `Love Hina` | `Love Hina` | `Yji Ueda` | `['Derek Stephen Prince']` | **Drift dekomposisi:** `q2` menanyakan *"What manga does Derek Stephen Prince inspire?"* (terbalik secara semantik). |
| `5a7d3f895542995f4f402248` | bridge | `mountain Banshee` | `a mountain Banshee` | `a mountain` *(F1=0.67)* | `['Banshee']` | **Over-decomposition pada soal nyaris single-hop:** selaras temuan Roh et al. (2024) bahwa sebagian soal `bridge` HotpotQA bersifat single-hop. |
| `5ae077735542993d6555eb6d` | bridge | `water sprite` | `a water sprite` | `"=>"` *(Empty/Failed=1)* | `['a libretto by Jaroslav Vrchlick']` | **Echo format hint:** FLAN-T5-small menyalin separator `"=>"` dari blok `Supporting hints:` setelah `a1` melenceng. |
| `5a85e24a5542994775f6067f` | comparison | `no` | `no` | `yes` | `['Australian', 'Australian']` | **Error cabang comparison:** FLAN-T5-small salah menjawab kewarganegaraan Pierre Bouvier sebagai `Australian` sehingga kedua hint identik dan reader akhir menjawab `yes`. |

*(6 kasus penurunan F1 parsial lainnya — `5a7dff595542997cc2c474eb`, `5adfa8d0554299025d62a32c`, `5abfa18f5542990832d3a176`, `5a8fa89c55429918e830d29f`, `5a808b57554299485f598651`, `5ab3cecd5542992ade7c6eae` — tercatat lengkap beserta subpertanyaan dan subjawabannya di [docs/fina11-benchmark.json](fina11-benchmark.json)).*

### D. Sintesis Temuan (Selaras dengan Review Paper)
Penurunan EM (`-8,00 pp`) dan F1 (`-8,41 pp`) serta kenaikan latensi (`~29,3×`) pada reproduksi ringan ini konsisten dengan analisis kritis terhadap Roh et al. (2024):
1. Pipeline multi-hop modular sangat sensitif terhadap **kualitas dekomposer** (`Qwen2.5-1.5B-Instruct` zero-shot memicu 40% fallback dan sebagian subpertanyaan melenceng, dibandingkan dekomposer terlatih ONUS+L atau ChatGPT pada paper asli).
2. Reader kecil zero-shot (`flan-t5-small`, 77M) rentan terhadap **propagasi error antar-hop** (`a1` keliru ikut disisipkan sebagai *hint* yang mengalahkan bukti langsung pada `original`), berbeda dengan FiD/EviQA 770M hasil fine-tuning pada paper asli.

---

## 5. Reproduksi & Referensi untuk FINA-17 (Hybrid) dan FINA-12 (Laporan Akhir)

### Perintah Reproduksi Benchmark & Scorer
```powershell
conda activate research
python scripts/run_fina11_benchmark.py --device cuda
python eval/scorer.py --gold data/hotpotqa/eval_gold.jsonl --preds baseline=outputs/fina11-baseline-eval.jsonl recreate=outputs/fina11-recreate-eval.jsonl
python eval/scorer.py --gold data/hotpotqa/eval_gold.jsonl --preds baseline=outputs/fina11-baseline-eval.jsonl recreate=outputs/fina11-recreate-eval.jsonl --intersection
```

### Referensi untuk Eksperimen Hybrid (FINA-17)
Trace `outputs/fina11-recreate-eval.jsonl` siap digunakan langsung sebagai acuan perbandingan **FINA-17** pada 100 ID yang identik:

```powershell
conda activate research
$env:DECOMPOSER_DEVICE = 'cuda'
python scripts/run_hybrid_eval.py `
  --action full-multihop `
  --dataset data/hotpotqa/eval_input.jsonl `
  --ids data/hotpotqa/eval_ids.json `
  --gold data/hotpotqa/eval_gold.jsonl `
  --output outputs/fina17-hybrid-eval.jsonl `
  --recreate-trace outputs/fina11-recreate-eval.jsonl `
  --report-json docs/hybrid-vs-recreate-eval.json
```
