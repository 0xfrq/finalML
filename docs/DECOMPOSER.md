# Decomposer

## Model dan prompt

- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- Revision: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
- Prompt bridge: `v1`
- Prompt comparison: `v1`
- Decoding: greedy (`do_sample: false`), `max_new_tokens: 128`
- Device default: `cpu`, dtype `auto` (bobot asli bf16, sekitar 3 GB)

Versi tersebut disimpan di `effichainqa/decomposer_config.json`. Prompt ada di
`effichainqa/prompts/`.

Model 1.5B dipilih karena Qwen2.5-0.5B-Instruct sering mengganti pertanyaan asli
tanpa placeholder `{bridge}` atau menyalin entitas dari contoh. Pada CPU 8 GB,
satu pemanggilan membutuhkan sekitar 30-50 detik setelah model dimuat. Untuk
mesin yang lebih kecil, turunkan `max_new_tokens` atau ganti `model_id` serta
`model_revision` ke model yang lebih ringan.

## API

```python
from effichainqa.decomposer import decompose, decomposer_metadata

q1, q2 = decompose(question, "bridge")
q1, q2 = decompose(question, "comparison")

decomposer_metadata()  # model_id, model_revision, prompt_version, ...
```

Adapter selalu mengembalikan tepat dua subpertanyaan. Jika model menghasilkan
format yang tidak valid, adapter melempar `DecompositionError`; runner harus
mencatat record tersebut sebagai `status: "error"`.

## Skema output

```text
decompose(question: str, type: "bridge" | "comparison") -> tuple[str, str]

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
trace["predicted_type"] = question_type
trace["subquestions"] = [q1, q2]
```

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

- **Fariq / bridge:** panggil `decompose(..., "bridge")`, jalankan `q1`, ambil
  entitas penghubung, substitusikan ke `q2`, lalu jalankan hop kedua.
- **Muadz / comparison:** panggil `decompose(..., "comparison")`, jalankan `q1`
  dan `q2` secara independen, lalu bandingkan jawabannya.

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
