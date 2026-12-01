# Dokumentasi Reader Module (FINA-14)

Modul `effichainqa/reader.py` menyediakan fungsi `read(question, passages, hints)` sesuai kontrak `Read` pada `effichainqa/contracts.py` (`Callable[[str, list[Passage], list[Hint]], str | None]`).

## 1. Spesifikasi Model, Versi, dan Parameter Inferensi

Seluruh konfigurasi dikunci secara eksplisit melalui `READER_CONFIG` dan dapat diambil saat runtime (termasuk versi pustaka & device) melalui `get_reader_metadata()`.

| Parameter | Nilai | Keterangan |
| :--- | :--- | :--- |
| `model_name` | `google/flan-t5-small` | Model instruksi seq2seq ringan (~77M parameter) |
| `model_revision` | `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab` | Commit hash Hugging Face Hub yang di-pin agar *reproducible* |
| `max_context_tokens` | `400` | Batas token khusus blok `Context` (identik di semua mode evaluasi) |
| `max_input_tokens` | `512` | Batas total token encoder bawaan FLAN-T5 |
| `max_new_tokens` | `16` | Panjang dekoder maksimum (selaras dengan panjang dekoder `16` pada Roh et al., 2024) |
| `num_beams` | `1` | *Greedy decoding* cepat dan deterministik |
| `do_sample` | `False` | Non-stokastik (hasil identik pada pemanggilan berulang) |
| Pustaka terverifikasi | `torch 2.15.0+cpu`, `transformers 5.24.1` | Diverifikasi pada environment Conda `research` |

Model dimuat secara *lazy singleton* dalam mode `.eval()` dengan presisi bawaan (`float32`) dan dijalankan di dalam blok `torch.no_grad()`.

```python
from effichainqa.reader import READER_CONFIG, get_reader_metadata

print(READER_CONFIG)          # Tanpa memuat model
print(get_reader_metadata())  # Termasuk device, torch_version, transformers_version
```

## 2. Format Instruksi, Batas Token Konteks Setara, & Status Gagal

### Format Instruksi Jawaban Singkat
Prompt dirancang agar model menghasilkan frasa jawaban singkat sesuai evaluasi *Exact Match* HotpotQA:

```text
Read the context and answer the question with a short, exact phrase.

Context:
[Title 1] Text 1
[Title 2] Text 2

Supporting hints:
- <sub_question> => <sub_answer>

Question: <question>
Answer:
```
*(Blok `Supporting hints:` hanya ditambahkan bila `hints` memuat pasangan `question` dan `answer` yang valid).*

### Kesetaraan Batas Token Konteks Antar-Mode
Sejalan dengan `docs/RETRIEVER.md`, seluruh mode evaluasi (`baseline`, `recreate`, maupun `hybrid`) menerima anggaran bukti yang **identik**:
1. `passages` dibersihkan dari entri tanpa `text` dan dideduplikasi berdasarkan `(title, text)` dengan mempertahankan urutan prioritas masuk.
2. **Khusus blok `Context`** dipotong lebih dulu ke `MAX_CONTEXT_TOKENS = 400` token sebelum digabung dengan instruksi, `Supporting hints`, dan `Question`.
3. Dengan pemotongan konteks di depan, jalur multi-hop yang menggabungkan beberapa tahap retrieval tidak mendapatkan kuota token konteks lebih besar dari mode `baseline`, sekaligus menjamin `Supporting hints` dan `Question` tidak pernah ikut terpotong oleh batas `MAX_INPUT_TOKENS = 512`.

### Perlakuan Konsisten Kondisi Tanpa Passage / Gagal
Kontrak `Read` mengembalikan **`None`** sebagai satu-satunya sinyal gagal yang konsisten:
- Jika `question` kosong/spasi saja $\rightarrow$ langsung mengembalikan `None` (tanpa memanggil model).
- Jika `passages` kosong (`[]`) atau seluruh passage memiliki `text` kosong $\rightarrow$ langsung mengembalikan `None` (mencegah halusinasi dari memori parametrik ketika tidak ada bukti).
- Jika keluaran dekoder setelah pembersihan kosong atau termasuk penanda tidak terjawab (`""`, `"unanswerable"`, `"unknown"`, `"n/a"`) $\rightarrow$ mengembalikan `None`.

Pemilik jalur (FINA-7, FINA-8, FINA-9) cukup memeriksa `if answer is None:` untuk memicu *fallback* atau mencatat `status="fallback"` / `"error"` pada `TraceRecord`.

---

## 3. Contoh Pemanggilan untuk Tim (FINA-7, FINA-8, FINA-9)

Seluruh jalur mengimpor fungsi yang sama:
```python
from effichainqa.contracts import Hint, Passage
from effichainqa.retriever import DEFAULT_TOP_K, retrieve
from effichainqa.reader import read
```

### A. Mode Baseline (FINA-7)
```python
def run_baseline(question: str, candidates: list[Passage]) -> str | None:
    passages = retrieve(question, candidates, k=DEFAULT_TOP_K)
    answer = read(question, passages, [])
    if answer is None:
        # Catat status gagal / fallback pada TraceRecord
        return None
    return answer
```

### B. Pemilik Jalur Bridge (FINA-8)
Pada jalur *bridge*, subpertanyaan 1 dijawab lebih dulu untuk mengisi entitas perantara pada subpertanyaan 2. Saat memanggil `read()` akhir, urutkan `hop2_passages` di depan agar bukti hop akhir mendapat prioritas di dalam batas `MAX_CONTEXT_TOKENS = 400`.

```python
def run_bridge(
    question: str,
    sub_q1: str,
    sub_q2_template: str,
    candidates: list[Passage],
) -> tuple[list[str | None], str | None]:
    # Hop 1: cari bukti & baca jawaban perantara
    hop1_passages = retrieve(sub_q1, candidates, k=DEFAULT_TOP_K)
    ans1 = read(sub_q1, hop1_passages, [])
    if ans1 is None:
        # Gagal pada hop 1 -> jalur dapat melakukan fallback ke baseline
        return [None], None

    # Hop 2: lengkapi subpertanyaan 2 menggunakan ans1
    sub_q2 = (
        sub_q2_template.replace("{bridge}", ans1)
        if "{bridge}" in sub_q2_template
        else f"{sub_q2_template} {ans1}"
    )
    hop2_passages = retrieve(sub_q2, candidates, k=DEFAULT_TOP_K)
    orig_passages = retrieve(question, candidates, k=DEFAULT_TOP_K)

    # Prioritas urutan: hop2 -> hop1 -> original (duplikat otomatis dihapus oleh read)
    combined_passages = hop2_passages + hop1_passages + orig_passages
    hints: list[Hint] = [{"question": sub_q1, "answer": ans1}]

    final_answer = read(question, combined_passages, hints)
    return [ans1], final_answer
```

### C. Pemilik Jalur Comparison (FINA-9)
Pada jalur *comparison*, kedua subpertanyaan diproses secara independen. Gabungkan passage secara **selang-seling (*interleaving*)** supaya bukti kedua entitas sama-sama masuk ke batas `MAX_CONTEXT_TOKENS = 400` sebelum dibandingkan.

```python
def run_comparison(
    question: str,
    sub_q1: str,
    sub_q2: str,
    candidates: list[Passage],
) -> tuple[list[str | None], str | None]:
    # Dua subpertanyaan diproses secara independen
    p1 = retrieve(sub_q1, candidates, k=DEFAULT_TOP_K)
    p2 = retrieve(sub_q2, candidates, k=DEFAULT_TOP_K)

    ans1 = read(sub_q1, p1, [])
    ans2 = read(sub_q2, p2, [])

    # Interleaving agar passage entitas 1 dan entitas 2 seimbang dalam batas 400 token
    interleaved: list[Passage] = (
        [p for pair in zip(p1, p2) for p in pair]
        + p1[len(p2) :]
        + p2[len(p1) :]
    )

    hints: list[Hint] = [
        {"question": sq, "answer": sa}
        for sq, sa in ((sub_q1, ans1), (sub_q2, ans2))
        if sa is not None
    ]
    final_answer = read(question, interleaved, hints)
    return [ans1, ans2], final_answer
```

---

## 4. Cara Menjalankan Pengujian

Aktifkan environment Conda `research` lalu jalankan dari root repositori:

```powershell
conda activate research
python scripts/test_reader.py
```

Atau menggunakan `pytest`:

```powershell
conda activate research
pytest scripts/test_reader.py -v
```
