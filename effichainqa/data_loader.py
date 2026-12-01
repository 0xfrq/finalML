import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "hotpotqa"

def _load_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def load_eval_input(split: str = "eval"):
    """split: 'eval' (100 soal) atau 'smoke' (10 soal)."""
    return _load_jsonl(DATA_DIR / f"{split}_input.jsonl")

def load_gold(split: str = "eval"):
    """Mengembalikan dict {id: gold_record} untuk scorer."""
    rows = _load_jsonl(DATA_DIR / f"{split}_gold.jsonl")
    return {row["id"]: row for row in rows}

def load_train_classifier():
    """Mengembalikan list {id, question, type} dari split train."""
    return _load_jsonl(DATA_DIR / "train_classifier.jsonl")

if __name__ == "__main__":
    smoke = load_eval_input("smoke")
    gold = load_gold("smoke")
    sample = smoke[0]
    print("Loader OK! Contoh 1 item smoke input:")
    print(json.dumps({
        "id": sample["id"],
        "question": sample["question"],
        "num_candidates": len(sample["candidates"]),
        "sample_candidate_title": sample["candidates"][0]["title"],
        "sample_candidate_score": sample["candidates"][0]["score"],
        "gold_type": gold[sample["id"]]["type"],
    }, indent=2, ensure_ascii=False))