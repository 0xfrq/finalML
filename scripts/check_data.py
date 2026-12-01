import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from effichainqa.data_loader import load_eval_input

EXPECTED_RECORD_KEYS = {"id", "question", "candidates"}
REQUIRED_CANDIDATE_KEYS = {"title", "text", "score"}

def check_split(split: str, expected_count: int):
    rows = load_eval_input(split)
    assert len(rows) == expected_count, f"{split}: expected {expected_count}, got {len(rows)}"
    for i, row in enumerate(rows):
        assert set(row.keys()) == EXPECTED_RECORD_KEYS, (
            f"{split}[{i}] keys mismatch: {set(row.keys())}"
        )
        assert isinstance(row["candidates"], list) and len(row["candidates"]) > 0, (
            f"{split}[{i}] candidates kosong"
        )
        for j, cand in enumerate(row["candidates"]):
            missing = REQUIRED_CANDIDATE_KEYS - set(cand.keys())
            assert not missing, f"{split}[{i}].candidates[{j}] missing keys: {missing}"
    print(f"[OK] {split}: {len(rows)} records valid sesuai kontrak QuestionInput & Passage.")

if __name__ == "__main__":
    check_split("eval", 100)
    check_split("smoke", 10)