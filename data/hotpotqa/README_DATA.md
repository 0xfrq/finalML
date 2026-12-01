# Dokumentasi Dataset HotpotQA (FINA-2)

## 1. Sumber Data & Kandidat Passage
* **Dataset Resmi:** HotpotQA konfigurasi `fullwiki` (diambil melalui Hugging Face `datasets`: `hotpot_qa`, config `fullwiki`).
* **Split yang Digunakan:**
  * `train` (90.447 data): digunakan untuk menghasilkan `train_classifier.jsonl` (`id`, `question`, `type`).
  * `validation` / dev (7.405 data): digunakan untuk sampling evaluasi dan *smoke test*.
* **Sumber Kandidat Passage:** Diambil langsung dari field `context` resmi yang tersedia di setiap soal pada HotpotQA dev FullWiki (berisi 10 paragraf kandidat per soal).

## 2. Sampling Deterministik (`seed = 42`)
Seluruh data dev diurutkan terlebih dahulu berdasarkan `id` sebelum diacak dengan `random.Random(42)` agar hasil pemilihan ulang selalu identik:
* **Evaluasi (`eval_input.jsonl` & `eval_gold.jsonl`):** 100 soal (80 `bridge`, 20 `comparison`).
* **Smoke Test (`smoke_input.jsonl` & `smoke_gold.jsonl`):** 10 soal terpisah (5 `bridge`, 5 `comparison`), tanpa irisan dengan `eval` maupun `train`.

## 3. Batasan Tanpa Indeks Wikipedia Penuh
Pada paper asli *EffiChainQA* (Roh et al., 2024), konfigurasi FullWiki menggunakan dump Wikipedia Desember 2021 yang dipecah menjadi sekitar 37 juta paragraf dan diindeks dengan Contriever sebagai basis pengetahuan eksternal.

Pada proyek ini, kita **tidak membangun indeks Wikipedia penuh (~37 juta paragraf)** karena keterbatasan komputasi dan penyimpanan. Ruang pencarian (*retrieval*) dibatasi hanya pada kandidat passage resmi per soal. Konsekuensinya, skor evaluasi tidak sepenuhnya merepresentasikan pencarian *open-domain* berskala penuh seperti di paper asli, tetapi tetap valid untuk menguji alur modular *classifier–decomposer–RecomposeNet*.

## 4. Contoh Schema Input (`eval_input.jsonl` & `smoke_input.jsonl`)
Setiap baris mengikuti kontrak `QuestionInput` (`{id, question, candidates}`) dan `Passage` (`{title, text, score}`):

```json
{
  "id": "5a8b57f25542995d1e6f1371",
  "question": "Were Scott Derrickson and Ed Wood of the same nationality?",
  "candidates": [
    {
      "title": "Scott Derrickson",
      "sentences": ["Scott Derrickson (born July 16, 1966) is an American director..."],
      "text": "Scott Derrickson (born July 16, 1966) is an American director...",
      "score": null
    }
  ]
}