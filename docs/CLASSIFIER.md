# Classifier tipe pertanyaan — FINA-4

Classifier memakai TF-IDF unigram dan bigram serta logistic regression
dengan bobot kelas dan seed 42. Input inferensi adalah teks pertanyaan.
Output-nya `bridge` atau `comparison`.

## Cara menjalankan

Jalankan dari root repo dengan virtual environment Python 3.12 aktif.

```cmd
python -m pip install -r requirements-classifier.txt
python -m effichainqa.classifier --output-dir artifacts/fina04
python -m scripts.check_classifier --model artifacts/fina04/classifier.joblib --output outputs/fina04-smoke.jsonl
```

## Hasil smoke test

- Data train HotpotQA: 90.447 soal.
- Distribusi prediksi: 5 bridge dan 5 comparison.
- Prediksi benar: 10/10. Tidak ada salah klasifikasi pada sampel smoke.
- Model: `artifacts/fina04/classifier.joblib`.
- Konfigurasi: `artifacts/fina04/classifier_config.json`.
- Prediksi per ID: `outputs/fina04-smoke.jsonl`.

## Integrasi FINA-10

Muat model sekali sebelum memproses soal.

```python
from effichainqa.classifier import load_classifier

classify = load_classifier("artifacts/fina04/classifier.joblib")
predicted_type = classify(question)
```
