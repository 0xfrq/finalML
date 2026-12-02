# Dokumentasi RecomposeNet — Jalur Comparison (FINA-8)

Modul `effichainqa/comparison.py` mengimplementasikan **RecomposeNet jalur comparison** sesuai **Paper EffiChainQA Bagian 3.3.2** (*Reasoning path of comparison type*, Roh et al., 2024) dan kontrak `TraceRecord` / `Processor` pada `effichainqa/contracts.py` serta `effichainqa/runner.py`.

---

## 1. Pemetaan Paper Bagian 3.3.2 ke Implementasi

Berbeda dengan jalur *bridge* yang berurutan, kedua subpertanyaan pada jalur *comparison* (`q1` dan `q2`) **tidak saling bergantung** dan tidak menggunakan placeholder `{bridge}`.

1. **Retrieve & Read Independen (`q1` dan `q2`):**
   - Cabang 1 (`hop1`): `r_q1 = retrieve(q1, candidates, k=DEFAULT_TOP_K)` lalu `a1 = read(q1, r_q1, [])` (bila cabang memiliki bukti valid).
   - Cabang 2 (`hop2`): `r_q2 = retrieve(q2, candidates, k=DEFAULT_TOP_K)` lalu `a2 = read(q2, r_q2, [])` secara independen.
   - Jawaban perantara `[a1, a2]` disimpan pada `trace["subanswers"]` dan judul bukti masing-masing disimpan pada `trace["retrievals"]` (`stage="hop1"` dan `stage="hop2"`).
2. **Pembentukan Augmented Sub-Answers ($\text{sub-}A\text{'s}$):**
   - `build_comparison_hints((q1, q2), (a1, a2))` membentuk pasangan `Hint` (`{"question": q_i, "answer": a_i}`) yang merepresentasikan $\text{sub-}A1' = [\text{sub-}Q1; \text{sub-}A1]$ dan $\text{sub-}A2' = [\text{sub-}Q2; \text{sub-}A2]$ hanya untuk cabang yang menghasilkan jawaban valid (`a_i is not None`).
3. **Penggabungan Bukti $[R_{\text{sub-}Q\text{s}}; R_Q]$ & Penghapusan Duplikat:**
   - Pertanyaan asli juga diambil buktinya (`r_q = retrieve(question, candidates, k=DEFAULT_TOP_K)`) dan dicatat pada `trace["retrievals"]` (`stage="original"`).
   - `merge_comparison_passages(r_q1, r_q2, r_q)` menyusun bukti dari kedua cabang secara **selang-seling (*interleaved*)** (`[r_q1[0], r_q2[0], r_q1[1], r_q2[1], ...]`) diikuti `r_q` di belakangnya, lalu **menghapus duplikat** berdasarkan `(title, text)` dengan mempertahankan urutan kemunculan pertama.
   - Teknik *interleaving* memastikan bukti peringkat teratas dari kedua entitas sama-sama masuk ke dalam anggaran tetap `MAX_CONTEXT_TOKENS = 400` di `effichainqa/reader.py`.
4. **Reader Akhir pada Pertanyaan Asli ($Q$):**
   - `trace["answer"] = read(question, merged_passages, hints)` menghasilkan jawaban akhir langsung atas pertanyaan asli $Q$ (termasuk kasus ketika jawaban akhir berbeda dari kedua subjawaban, seperti membandingkan dua tahun untuk memilih nama entitas).

---

## 2. Pemetaan `TraceRecord` & Pencatatan Kekurangan Bukti Cabang

Cabang dianggap **kekurangan bukti** apabila daftar passage-nya kosong, seluruh passage hasil BM25 memiliki `score <= 0.0` (nol kecocokan token kueri — dideteksi oleh `has_branch_evidence()`), atau `read()` mengembalikan `None`.

| Kondisi Eksekusi | `predicted_type` | `subquestions` | `subanswers` | `retrievals` (`stage`) | `status` | `reason` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Normal (kedua cabang punya bukti & jawaban)** | `"comparison"` | `[q1, q2]` | `[a1, a2]` | `hop1`, `hop2`, `original` | `"ok"` | `None` |
| **1 cabang kekurangan bukti (mis. `hop2`)** | `"comparison"` | `[q1, q2]` | `[a1, None]` | `hop1`, `hop2` (`titles=[]` bila skor 0), `original` | `"ok"` | `"missing_evidence: hop2"` *(atau `hop1`)* |
| **2 cabang kekurangan bukti (bertumpu pada $R_Q$)** | `"comparison"` | `[q1, q2]` | `[None, None]` | `hop1`, `hop2`, `original` | `"fallback"` | `"missing_evidence: hop1,hop2"` |
| **Decomposer gagal (`result.status == "fallback"`)** | `"comparison"` | `[question]` | `[]` | `original` | `"fallback"` | `"decomposition fallback: ..."` |

> Seluruh status `"ok"` maupun `"fallback"` yang menghasilkan `answer` non-kosong dinilai normal oleh `eval/scorer.py` (`Empty/Failed = 0`).

---

## 3. Panduan Integrasi untuk FINA-10 (Pipeline Orchestrator)

### Opsi A — Pemanggilan Langsung sebagai `Processor` (Bersama `runner.run_question`)
Cocok bila FINA-10 menyerahkan langkah dekomposisi + RecomposeNet langsung ke jalur comparison setelah `classify(question) == "comparison"`:

```python
from effichainqa.comparison import make_comparison_processor, process_comparison
from effichainqa.runner import run_question

# Memakai decomposer default (Qwen2.5-1.5B-Instruct), retriever BM25, dan reader FLAN-T5-small:
trace = run_question(item["id"], "recreate", item, process_comparison)

# Atau menyuntikkan fungsi custom untuk eksperimen / mode hybrid:
custom_proc = make_comparison_processor(
    decompose_fn=my_decompose_with_fallback,
    retrieve_fn=my_retrieve,
    read_fn=my_read,
)
trace = run_question(item["id"], "hybrid", item, custom_proc)
```

### Opsi B — Memanggil `run_comparison_subquestions()` Setelah Dekomposisi di FINA-10
Cocok bila FINA-10 menjalankan `decompose_with_fallback()` dan `apply_decomposition_result()` secara terpusat sebelum bercabang ke *bridge* / *comparison*:

```python
from effichainqa.comparison import run_comparison_subquestions
from effichainqa.decomposer import apply_decomposition_result, decompose_with_fallback

result = decompose_with_fallback(item["question"], "comparison")
apply_decomposition_result(trace, result)

if result.ok and result.q1 is not None and result.q2 is not None:
    run_comparison_subquestions(item, (result.q1, result.q2), trace)
```

---

## 4. Hasil Pengujian & Cara Menjalankan

### Hasil Uji 2 Soal `smoke` (`scripts/test_comparison.py`)
Diverifikasi pada environment Conda `research` (`torch 2.15.0+cpu`, `transformers 5.24.1`):

1. **`5abf08985542997719eab625`** (*jawaban akhir berbeda dari kedua subjawaban*):
   - $Q$: *"Which band was formed first, Circus Diablo or Magic Dirt?"*
   - `subquestions`: `['When was Circus Diablo formed?', 'When was Magic Dirt formed?']`
   - `subanswers`: `['2006', '1991']` $\rightarrow$ `final_answer`: `'Circus Diablo'` *(gold: `'Magic Dirt'`)*
   - `retrievals`: `hop1` (5 judul), `hop2` (5 judul), `original` (5 judul)
2. **`5a711ef85542994082a3e5ac`** (*jawaban akhir berbeda dari kedua subjawaban & cocok EM 100%*):
   - $Q$: *"Which hospital, the Psychiatric Institute of Washington or Howard University Hospital, is known for serving the African American community including former slaves?"*
   - `subquestions`: `['What is the Psychiatric Institute of Washington known for?', 'What is Howard University Hospital known for?']`
   - `subanswers`: `['Psychiatric Hospital', "Freedmen's Hospital"]` $\rightarrow$ `final_answer`: `'Howard University Hospital'` *(gold: `'Howard University Hospital'`)*
   - `retrievals`: `hop1` (5 judul), `hop2` (5 judul), `original` (5 judul)

Hasil penilaian langsung via `eval/scorer.py`:

| Mode | Split | N | EM (%) | F1 (%) | Empty/Failed | Median Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| recreate_comparison | overall | 2 | 50.00 | 50.00 | 0 | 926.11 |
| recreate_comparison | comparison | 2 | 50.00 | 50.00 | 0 | 926.11 |

### Perintah Menjalankan Pengujian
Aktifkan environment Conda `research` dan jalankan dari root repositori:

```powershell
conda activate research
python scripts/test_comparison.py
pytest scripts/test_comparison.py -v
```

Untuk menguji end-to-end dengan model decomposer nyata (`Qwen/Qwen2.5-1.5B-Instruct`):

```powershell
conda activate research
python scripts/test_comparison.py --live-decomposer
```
