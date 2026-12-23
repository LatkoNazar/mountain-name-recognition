from train import ROOT, corpus, annotated_examples, extra_training, names, partition
import json


def test_articles():
    rows = list(
        map(
            json.loads,
            (ROOT / "data/processed/articles.jsonl").read_text().splitlines(),
        )
    )
    base, _ = corpus()
    seen = set(base) | {" ".join(w).casefold() for w, t in extra_training(base)}
    assert len({r["source"] for r in rows}) == len(rows) == 534
    assert all(
        r["license"] and r["authors"] and (r.get("pmcid") or r.get("revision"))
        for r in rows
    )
    pairs = list(annotated_examples(seen, rows))
    for r, (w, t) in zip(rows, pairs, strict=True):
        assert (not r["entities"]) == (set(t) == {"O"})
        assert all(
            a["end"] <= b["start"] for a, b in zip(r["entities"], r["entities"][1:])
        )
    for split, size, negatives in [("train", 398, 303), ("test", 136, 103)]:
        sub = [r for r in rows if r["split"] == split]
        assert len(sub) == size
        assert sum(not r["entities"] for r in sub) == negatives
