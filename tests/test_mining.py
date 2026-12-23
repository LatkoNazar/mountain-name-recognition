import json
from train import corpus, extra_training, annotated_examples, ROOT
from inference import TOKEN


def test_mining():
    data, _ = corpus()
    known = set(data) | {" ".join(w).casefold() for w, t in extra_training(data)}
    sources = set()
    for f in ("articles", "natural", "mined", "travel_test"):
        rows = list(
            map(
                json.loads,
                (ROOT / f"data/processed/{f}.jsonl").read_text().splitlines(),
            )
        )
        pairs = list(annotated_examples(known, rows))
        for r, (words, tags) in zip(rows, pairs, strict=True):
            key = r["source"].casefold()
            assert key not in sources
            sources.add(key)
            known.add(" ".join(words).casefold())
            assert all(
                a["end"] <= b["start"] for a, b in zip(r["entities"], r["entities"][1:])
            )
            if f == "mined":
                assert r["split"] == "train"
                assert r["entities"] or r["mined_predictions"]
                for e in r["mined_predictions"]:
                    assert r["text"][e["start"] : e["end"]] == e["text"]
            if f == "travel_test":
                assert r["split"] == "test" and "mined_predictions" not in r
        if f == "mined":
            assert len(rows) == 285 and sum(not r["entities"] for r in rows) == 105
