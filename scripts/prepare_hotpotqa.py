import json
import random
from pathlib import Path
from datasets import load_dataset

OUT_DIR = Path("data/hotpotqa")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42

def format_passages(context):
    """Mengubah format context HuggingFace menjadi list kandidat sesuai kontrak Passage."""
    candidates = []
    for title, sentences in zip(context["title"], context["sentences"]):
        candidates.append({
            "title": title,
            "sentences": sentences,
            "text": " ".join(sentences),
            "score": None,
        })
    return candidates

def split_input_and_gold(samples):
    inputs, golds = [], []
    for item in samples:
        inputs.append({
            "id": item["id"],
            "question": item["question"],
            "candidates": format_passages(item["context"]),
        })
        golds.append({
            "id": item["id"],
            "type": item["type"],
            "answer": item["answer"],
            "supporting_facts": {
                "title": item["supporting_facts"]["title"],
                "sent_id": item["supporting_facts"]["sent_id"],
            },
        })
    return inputs, golds

def save_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def deterministic_sample(dev_data, seed=42):
    # Urutkan berdasarkan ID dulu agar 100% deterministik di mesin mana pun
    bridges = sorted([x for x in dev_data if x["type"] == "bridge"], key=lambda x: x["id"])
    comparisons = sorted([x for x in dev_data if x["type"] == "comparison"], key=lambda x: x["id"])

    rng = random.Random(seed)
    rng.shuffle(bridges)
    rng.shuffle(comparisons)

    # 100 soal evaluasi (80 bridge, 20 comparison)
    eval_samples = bridges[:80] + comparisons[:20]
    # 10 soal smoke terpisah (5 bridge, 5 comparison)
    smoke_samples = bridges[80:85] + comparisons[20:25]

    # Acak urutan gabungan secara deterministik
    rng.shuffle(eval_samples)
    rng.shuffle(smoke_samples)
    return eval_samples, smoke_samples

def main():
    print("Mengunduh/memuat dataset resmi HotpotQA (fullwiki)...")
    ds = load_dataset("hotpotqa/hotpot_qa", "fullwiki")
    train_data = ds["train"]
    dev_data = ds["validation"]

    # 1. Sampling deterministik
    eval_samples, smoke_samples = deterministic_sample(dev_data, SEED)

    # Verifikasi determinisme (pemilihan ulang harus menghasilkan ID yang identik)
    eval_check, smoke_check = deterministic_sample(dev_data, SEED)
    assert [x["id"] for x in eval_samples] == [x["id"] for x in eval_check], "Sampling eval tidak deterministik!"
    assert [x["id"] for x in smoke_samples] == [x["id"] for x in smoke_check], "Sampling smoke tidak deterministik!"

    # 2. Pisahkan input dan gold
    eval_inputs, eval_golds = split_input_and_gold(eval_samples)
    smoke_inputs, smoke_golds = split_input_and_gold(smoke_samples)

    # 3. Siapkan data train untuk classifier (question & type)
    train_clf = [
        {"id": x["id"], "question": x["question"], "type": x["type"]}
        for x in train_data
    ]

    # 4. Verifikasi jumlah, ID unik, dan pemisahan train-dev
    eval_ids = [x["id"] for x in eval_samples]
    smoke_ids = [x["id"] for x in smoke_samples]
    train_ids = set(x["id"] for x in train_clf)

    assert len(eval_ids) == 100 and len(set(eval_ids)) == 100
    assert len(smoke_ids) == 10 and len(set(smoke_ids)) == 10
    assert sum(1 for x in eval_golds if x["type"] == "bridge") == 80
    assert sum(1 for x in eval_golds if x["type"] == "comparison") == 20
    assert sum(1 for x in smoke_golds if x["type"] == "bridge") == 5
    assert sum(1 for x in smoke_golds if x["type"] == "comparison") == 5
    assert set(eval_ids).isdisjoint(set(smoke_ids)), "Ada overlap antara eval dan smoke!"
    assert set(eval_ids).isdisjoint(train_ids), "Ada kebocoran ID antara train dan eval!"
    assert set(smoke_ids).isdisjoint(train_ids), "Ada kebocoran ID antara train dan smoke!"

    # 5. Simpan semua file
    (OUT_DIR / "eval_ids.json").write_text(json.dumps(eval_ids, indent=2), encoding="utf-8")
    (OUT_DIR / "smoke_ids.json").write_text(json.dumps(smoke_ids, indent=2), encoding="utf-8")
    save_jsonl(OUT_DIR / "eval_input.jsonl", eval_inputs)
    save_jsonl(OUT_DIR / "eval_gold.jsonl", eval_golds)
    save_jsonl(OUT_DIR / "smoke_input.jsonl", smoke_inputs)
    save_jsonl(OUT_DIR / "smoke_gold.jsonl", smoke_golds)
    save_jsonl(OUT_DIR / "train_classifier.jsonl", train_clf)

    print("Selesai! Semua verifikasi lolos.")
    print(f"Train classifier: {len(train_clf)} | Eval: {len(eval_ids)} | Smoke: {len(smoke_ids)}")

if __name__ == "__main__":
    main()