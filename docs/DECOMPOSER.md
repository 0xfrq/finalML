# Decomposer

## Model dan prompt

- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- Revision: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
- Prompt bridge: `v2`
- Prompt comparison: `v2`
- Repair prompt: `v2`
- Decoding: greedy (`do_sample: false`), `max_new_tokens: 128`
- Device default: `cpu`, dtype `auto` (bobot asli bf16, sekitar 3 GB)

Versi tersebut disimpan di [`decomposer_config.json`](../effichainqa/decomposer_config.json).
Aturan berbasis teks dipakai lebih dulu untuk konstruksi yang didukung dan
hasilnya melewati validator yang sama. Pertanyaan di luar aturan memakai prompt
v2. Benchmark FINA-11 dan run historis FINA-16 memakai prompt v1.
Lihat [hasil tuning dan opsi Ollama](RECREATE_TUNING.md).

Model 1.5B dipilih karena Qwen2.5-0.5B-Instruct sering mengganti pertanyaan asli
tanpa placeholder `{bridge}` atau menyalin entitas dari contoh. Pada CPU 8 GB,
satu pemanggilan membutuhkan sekitar 30-50 detik setelah model dimuat. Untuk
mesin yang lebih kecil, turunkan `max_new_tokens` atau ganti `model_id` serta
`model_revision` ke model yang lebih ringan.

## API

```python
from effichainqa.decomposer import (
    decompose,
    decompose_with_fallback,
    decomposer_metadata,
)

# Jalur produksi: selalu mengembalikan hasil yang bisa dilacak.
result = decompose_with_fallback(question, "bridge")
if result.ok:
    q1, q2 = result.subquestions
else:
    original_question = result.subquestions[0]
    log(result.reason)

# Strict: tuple atau DecompositionError.
q1, q2 = decompose(question, "comparison")

decomposer_metadata()  # model_id, model_revision, prompt_version, ...
```

`decompose_with_fallback()` mencoba maksimal dua kali:

1. prompt normal
2. repair prompt yang memuat output sebelumnya dan alasan gagal

Jika dua percobaan tetap invalid, hasilnya `status="fallback"` dan
`subquestions == (question,)`, sehingga jalur memakai pertanyaan asli. Error
infrastruktur (model gagal dimuat/OOM) tidak di-retry.

Validasi tidak hanya memeriksa format, tetapi juga bentuk pertanyaan dan
keterkaitan entitas:

- `q1` dan `q2` harus pertanyaan yang mengandung kata tanya
  (`who/what/which/where/when/why/how`). Pertanyaan yes/no diterima bila
  output asli diakhiri `?`; pernyataan yang hanya ditambahi `?` oleh cleaner
  ditolak.
- Bridge: `q2` wajib berupa wh-question yang memuat `{bridge}` tepat satu kali.
  Kalimat seperti `{bridge} was born in 1937.` ditolak dan memicu repair.
- Comparison: setiap subpertanyaan wajib menyebut entitas dari pertanyaan asli
  dan kedua subpertanyaan tidak boleh menyasar himpunan entitas yang sama.
  Pasangan seperti dua pertanyaan yang sama-sama menyebut kedua band ditolak.

Pemeriksaan ini lebih ketat daripada smoke run di
`docs/decomposer-smoke.json`. File tersebut direkam sebelum aturan bentuk
pertanyaan dan entitas ditambahkan; 7 dari 10 output lamanya sekarang ditolak
dan akan memicu repair atau fallback. Jalankan ulang
`scripts/check_decomposer_smoke.py` untuk merekam hasil dengan validator
terbaru.

## Skema output

```text
decompose_with_fallback(question: str, type: "bridge" | "comparison")
    -> DecompositionResult

DecompositionResult:
- status: "ok" | "fallback"
- question: pertanyaan asli
- type: "bridge" | "comparison"
- subquestions: (q1, q2) saat ok, atau (question,) saat fallback
- reason: alasan fallback, None saat ok
- attempts: 1 atau 2
- first_error: error percobaan pertama, jika ada
- raw_outputs: output mentah dari setiap percobaan

Bridge:
- q1: pertanyaan untuk mencari entitas penghubung
- q2: pertanyaan final yang mengandung placeholder literal {bridge} tepat satu kali

Comparison:
- q1: pertanyaan tentang atribut entitas pertama
- q2: pertanyaan tentang atribut yang sama untuk entitas kedua
- q1 dan q2 independen; tidak boleh memakai {bridge}
```

Mapping ke trace:

```python
from effichainqa.decomposer import apply_decomposition_result

result = decompose_with_fallback(question, question_type)
apply_decomposition_result(trace, result)
```

| Hasil | `trace["status"]` | `trace["subquestions"]` | `trace["reason"]` |
|---|---|---|---|
| valid | `"ok"` | `[q1, q2]` | `None` |
| gagal | `"fallback"` | `[question]` | alasan lengkap |

Untuk bridge, placeholder belum disubstitusi oleh decomposer. Setelah hop
pertama menghasilkan jawaban antara, lakukan:

```python
hop2_query = q2.replace("{bridge}", bridge_answer)
```

## Contoh

Contoh di bawah adalah output nyata dari model pada CPU (lihat
`docs/decomposer-examples.json`).

### Bridge

```text
Question: What party does the House of Commons representative for Congleton belong to?
q1: Who represents Congleton in the House of Commons?
q2: What political party does {bridge} belong to?
```

### Comparison

```text
Question: What occupations are shared by Maher Sabry and Til Schweiger?
q1: What occupations does Maher Sabry have?
q2: What occupations does Til Schweiger have?
```

Prompt bridge meminta format dua baris `Q1:/Q2:`, sedangkan prompt comparison
meminta JSON `{"q1": ..., "q2": ...}`. Adapter menerima kedua format dan selalu
mengembalikan tuple `(q1, q2)`.

## Pembagian jalur

- **Fariq / bridge:** panggil `decompose_with_fallback(..., "bridge")`. Jika
  `ok`, jalankan `q1`, ambil entitas penghubung, substitusikan ke `q2`, lalu
  jalankan hop kedua. Jika fallback, gunakan pertanyaan asli.
- **Muadz / comparison:** panggil `decompose_with_fallback(..., "comparison")`.
  Jika `ok`, jalankan `q1` dan `q2` secara independen, lalu bandingkan
  jawabannya. Jika fallback, gunakan pertanyaan asli.

## Menjalankan pengecekan

Siapkan environment Python 3.11/3.12 dan dependensi model:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Jalankan unit test (tidak mengunduh model):

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

Jalankan pengecekan dengan model nyata:

```powershell
.\.venv\Scripts\python.exe scripts/check_decomposer.py --output docs/decomposer-examples.json
```

Hasil pengecekan disimpan di `docs/decomposer-examples.json` bersama metadata
model, prompt, dan latency.

Jalankan smoke 5 bridge + 5 comparison:

```powershell
.\.venv\Scripts\python.exe scripts/check_decomposer_smoke.py `
  --per-type 5 --output docs/decomposer-smoke.json
```

Hasilnya berisi metadata model/prompt, ringkasan `ok`/`fallback`, dan per case:
pertanyaan asli, `q1`, `q2`, status, alasan, `attempts`, output mentah, serta
flag review. Flag review memakai `supporting_facts.title` dari gold dan bentuk pertanyaan:

- comparison: `q1` dan `q2` masing-masing harus menyebut salah satu entitas gold
- bridge: `q1` sebaiknya menyebut entitas gold pertama
- semua subsoal sebaiknya berbentuk pertanyaan wh (`who/what/which/...`), bukan yes/no

Nama flag yang mungkin muncul: `fallback`, `comparison_entities_not_matched`,
`both_subquestions_match_same_entity`, `comparison_not_wh`,
`bridge_entity_not_matched`, `bridge_q2_not_wh`. Flag ini bersifat advisory,
bukan hard-fail. Kasus dengan flag perlu dicek manual.

Untuk menghitung ulang flag dari file hasil yang sudah ada tanpa memuat model:

```powershell
.\.venv\Scripts\python.exe scripts/check_decomposer_smoke.py `
  --recompute-review --output docs/decomposer-smoke.json
```
