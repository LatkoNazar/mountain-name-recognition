"""Rotate agent and voice changes without resampling validation data."""

from collections import defaultdict, Counter
from train import ROOT, annotated_examples
from real_data import blocked
from round_two import key, read
import json


def substitutions(train_rows):
    original = read("real5000")
    index = {
        r["pmcid"]: (i, r)
        for i, r in enumerate(original, len(train_rows) - len(original))
    }
    rows = list(
        map(
            json.loads,
            (ROOT / "data/augmentation/voice.jsonl").read_text().splitlines(),
        )
    )
    seen = blocked()[0] | {" ".join(words).casefold() for words, _ in train_rows}
    groups = defaultdict(list)
    for r, pair in zip(rows, annotated_examples(seen, rows), strict=True):
        i, src = index[r["parent"]]
        if (
            r["split"] != "train"
            or not r["synthetic"]
            or r["source"] != src["source"]
            or Counter(e["text"] for e in r["entities"])
            != Counter(e["text"] for e in src["entities"])
            or key(src["text"]) != " ".join(train_rows[i][0]).casefold()
        ):
            raise ValueError(r["parent"])
        groups[i].append(pair)
    return groups
