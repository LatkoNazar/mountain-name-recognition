from role_pairs import generate, read, pairs
from train import corpus, extra_training, partition


def test_pair_integrity():
    rows = read("role_pairs")
    assert len(rows) == 480 and rows == list(generate())
    assert sum(not r["entities"] for r in rows) == 180
    for a, b in zip(rows[::2], rows[1::2]):
        assert a["pair"] == b["pair"]
        assert a["entities"] or b["entities"]
        for r in (a, b):
            assert r["split"] == "train"
            assert all(
                e["label"] == "MOUNTAIN"
                and r["text"][e["start"] : e["end"]] == e["text"]
                for e in r["entities"]
            )
        if a["pair"] >= 160:
            assert a["entities"][0]["text"] in b["text"] and not b["entities"]
    data, _ = corpus()
    assert len(list(pairs(data, list(extra_training(data))))) == 480


def test_roles_are_not_rules():
    rows = read("role_pairs")
    assert any(
        "was climbed by" in r["text"] and r["entities"][0]["start"] == 0 for r in rows
    )
    assert any("climbed the stairs" in r["text"] and not r["entities"] for r in rows)
