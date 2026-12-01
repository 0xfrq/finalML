import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from effichainqa.data_loader import load_eval_input, load_gold
from effichainqa.retriever import DEFAULT_TOP_K, retrieve


def test_edge_cases():
    # 1. Kandidat kosong
    assert retrieve("Who directed Inception?", [], k=5) == []

    # 2. Passage duplikat
    dup_candidates = [
        {"title": "A", "text": "Scott Derrickson is an American director.", "score": None},
        {"title": "A", "text": "Scott Derrickson is an American director.", "score": None},
        {"title": "B", "text": "Ed Wood was an American filmmaker.", "score": None},
    ]
    res_dup = retrieve("Scott Derrickson", dup_candidates, k=5)
    assert len(res_dup) == 2, f"Duplikat seharusnya dihapus, dapat {len(res_dup)}"
    assert res_dup[0]["title"] == "A"

    # 3. Bukti relevan tidak muncul (query tidak cocok dengan kandidat mana pun)
    res_miss = retrieve("quantum mechanics superconductor 2099", dup_candidates, k=2)
    assert len(res_miss) == 2
    assert all(r["score"] == 0.0 for r in res_miss)

    print("[OK] Edge cases (kosong, duplikat, bukti tidak muncul) lolos.")


def test_smoke_queries():
    smoke_inputs = load_eval_input("smoke")
    smoke_gold = load_gold("smoke")

    hits = 0
    total_sf = 0

    for item in smoke_inputs:
        q = item["question"]
        cands = item["candidates"]
        gold = smoke_gold[item["id"]]
        gold_titles = set(gold["supporting_facts"]["title"])

        # Uji konsistensi / determinisme
        r1 = retrieve(q, cands, k=DEFAULT_TOP_K)
        r2 = retrieve(q, cands, k=DEFAULT_TOP_K)
        assert r1 == r2, f"Hasil retrieve tidak konsisten untuk ID {item['id']}"

        # Cek kontrak output
        for p in r1:
            assert set(p.keys()) == {"title", "text", "score"}
            assert isinstance(p["score"], float)

        retrieved_titles = {p["title"] for p in r1}
        matched = gold_titles & retrieved_titles
        hits += len(matched)
        total_sf += len(gold_titles)

        print(
            f"[{gold['type']:10}] {item['id']} | "
            f"Top-1: {r1[0]['title']} ({r1[0]['score']}) | "
            f"Gold hit@{DEFAULT_TOP_K}: {len(matched)}/{len(gold_titles)}"
        )

    print(f"\n[OK] Smoke test selesai. Total gold title recall@{DEFAULT_TOP_K}: {hits}/{total_sf}")


if __name__ == "__main__":
    test_edge_cases()
    test_smoke_queries()