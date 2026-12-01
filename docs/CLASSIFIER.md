# Classifier tipe pertanyaan — FINA-4

Classifier memakai TF-IDF unigram dan bigram serta logistic regression
dengan bobot kelas dan seed 42. Input inferensi adalah teks pertanyaan.
Output-nya `bridge` atau `comparison`.

## Jalankan model yang disertakan

Jalankan dari root repo dengan virtual environment Python 3.12 aktif.

```cmd
python -m pip install -r requirements-classifier.txt
python -c "from effichainqa.classifier import load_classifier; classify = load_classifier('artifacts/fina04/classifier.joblib'); print(classify('Were Julie and James born in the same country?'))"
python -m scripts.check_classifier --model artifacts/fina04/classifier.joblib --output outputs/fina04-smoke-rerun.jsonl
```

Contoh pemuatan model mencetak `comparison`. Smoke test memuat model yang sama
dan menyimpan hasil run baru di `outputs/fina04-smoke-rerun.jsonl`.

## Artefak dan verifikasi

- [Model terlatih](../artifacts/fina04/classifier.joblib)
- [Konfigurasi dan metadata training](../artifacts/fina04/classifier_config.json)
- [Prediksi smoke per ID](../outputs/fina04-smoke.jsonl)

SHA-256 `classifier.joblib` adalah
`ed04bf2704d671d129d3c488f1f3b059eaa6095760073ec616391875a4f4db00`.
Model dibuat dengan Python **3.12.10**, scikit-learn **1.7.2**, dan joblib
**1.5.2**. Gunakan versi paket di `requirements-classifier.txt` untuk memuatnya.
Hash data train di metadata dihitung dari isi file train yang tersimpan di Git.

## Hasil smoke test

- Data train HotpotQA: 90.447 soal.
- Distribusi prediksi: 5 bridge dan 5 comparison.
- Prediksi benar: 10/10. Tidak ada salah klasifikasi pada sampel smoke.

## Latih ulang (opsional)

Gunakan direktori baru untuk hasil training ulang.

```cmd
python -m effichainqa.classifier --output-dir artifacts/fina04-retrained
python -m scripts.check_classifier --model artifacts/fina04-retrained/classifier.joblib --output outputs/fina04-smoke-retrained.jsonl
```

## Integrasi FINA-10

Muat model sekali sebelum memproses soal.

```python
from effichainqa.classifier import load_classifier

classify = load_classifier("artifacts/fina04/classifier.joblib")
predicted_type = classify(question)
```
