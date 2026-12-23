"""Score all three CRFs on fixed, article-disjoint natural examples."""

from train import annotated_examples, corpus, extra_training, names, partition
from inference import MODEL, ROOT, recognize
import json


def dataset():
    data, _ = corpus()
    keys = set(data)
    keys.update(" ".join(w).casefold() for w, _ in extra_training(data))
    rows = list(
        map(
            json.loads, (ROOT / "data/processed/natural.jsonl").read_text().splitlines()
        )
    )
    pairs = list(annotated_examples(keys, rows))
    assert len(rows) == len({row["source"] for row in rows})
    assert all(row["revision"] and row["split"] in {"train", "test"} for row in rows)
    vocab = {split: set() for split in ("train", "test")}
    for row, pair in zip(rows, pairs):
        vocab[row["split"]].update(names(*pair))
    old_test = set().union(
        *(names(*pair) for k, pair in data.items() if partition(k) == "test")
    )
    assert not vocab["train"] & (old_test | vocab["test"])
    return [row for row in rows if row["split"] == "test"]


def evaluate(model, rows):
    tp = fp = fn = 0
    errors = []
    for row in rows:
        gold = {(e["start"], e["end"]) for e in row["entities"]}
        pred = {(e["start"], e["end"]) for e in recognize(row["text"], model)}
        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)
        if gold != pred:
            errors.append(
                dict(
                    source=row["source"],
                    missed=sorted(gold - pred),
                    extra=sorted(pred - gold),
                )
            )
    return dict(
        test=len(rows),
        tp=tp,
        fp=fp,
        fn=fn,
        f1=2 * tp / (2 * tp + fp + fn),
        errors=errors,
    )


if __name__ == "__main__":
    rows = dataset()
    results = {}
    for prefix in ("", "augmented_", "natural_"):
        model = MODEL.with_name(prefix + MODEL.name)
        score = evaluate(model, rows)
        results[model.name] = score
        print(model.name, {k: v for k, v in score.items() if k != "errors"})
    (ROOT / "results/natural_holdout.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
