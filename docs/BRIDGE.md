# Bridge Hop

Jalur bridge mengeksekusi dua hop berurutan:

1. `q1` → retrieve → reader → `a1`
2. `q2` dengan placeholder `{bridge}` diganti `a1` → retrieve → reader akhir

Modul: `effichainqa/bridge.py`.

## API

```python
from effichainqa.bridge import (
    apply_bridge_outcome,
    make_bridge_processor,
    run_bridge,
)

outcome = run_bridge(question, q1, q2_template, candidates)

trace["predicted_type"] = "bridge"
apply_bridge_outcome(trace, outcome)
```

Untuk runner:

```python
from effichainqa.runner import run_question

processor = make_bridge_processor(q1, q2_template)
trace = run_question(question_id, "recreate", row, processor)
```

`row` boleh memuat field tambahan pada candidate (mis. `sentences`); runner
menormalkannya menjadi `{title, text, score}` sebelum diproses.

## Alur dan fallback

| Kondisi | Perilaku | `status` |
|---|---|---|
| `a1` terisi dan `q2` punya tepat satu `{bridge}` | substitusi, retrieve hop2 + pertanyaan asli, merge, reader akhir | `ok` |
| reader hop1 mengembalikan `None`/kosong | jawab pertanyaan asli tanpa hop2, simpan alasan | `fallback` |
| `a1` masih mengandung `{bridge}` | fallback seperti di atas | `fallback` |
| `q2` tidak punya tepat satu placeholder | fallback seperti di atas | `fallback` |
| reader akhir mengembalikan `None` | tidak ada jawaban | `error` |
| fallback juga tidak menghasilkan jawaban | tidak ada jawaban | `error` |

Passage digabung dengan urutan **hop2 → hop1 → original** dan dideduplikasi
berdasarkan `(title, text)`. Urutan ini memberi prioritas bukti hop akhir di
dalam batas konteks reader.

## Pemetaan trace

| Informasi | Field |
|---|---|
| `q1` | `subquestions[0]` |
| `a1` | `subanswers[0]` |
| `q2` hasil substitusi | `subquestions[1]` dan `retrievals` stage `hop2` |
| judul bukti | `retrievals[].titles` (`hop1`, `hop2`, `original`) |
| jawaban akhir | `answer` |
| fallback | `status="fallback"`, `reason` |

## Verifikasi

Script `scripts/check_bridge.py` menjalankan dua soal bridge dari smoke set,
menyimpan `docs/bridge-smoke.json` (laporan + trace), dan menulis trace JSONL
ke `outputs/bridge-smoke-traces.jsonl`:

```powershell
.\.venv\Scripts\python.exe scripts/check_bridge.py
```

Setiap kasus memeriksa:

- `a1` terisi
- `{bridge}` hilang dari `q2`
- query hop2 berbeda dari template
- query hop2 tercatat di trace
- passage gabungan tidak duplikat
- jawaban akhir terisi
- trace memuat field kontrak runner

Hasil terakhir: 2/2 `status="ok"`, semua assertion lulus, latensi sekitar
0,8–1,3 detik per soal setelah model termuat. Metadata model, commit, branch,
dan device tersimpan di `docs/bridge-smoke.json`.

Catatan kualitas: reader kecil dapat menghasilkan `a1` berupa frasa majemuk
(mis. "Karl Marx and Frederick Engels"), sehingga substitusi tetap valid secara
mekanis tetapi query hop2 bisa terdengar janggal. Trace menyimpan `a1` agar
kasus seperti ini bisa ditelusuri.
