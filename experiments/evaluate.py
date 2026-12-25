"""Exact entity spans on the two frozen evaluation sets."""

import argparse
import json
from pathlib import Path

from src.bio import MODEL, ROOT
from src.data import load


def score(rows, predictions):
    tp = fp = fn = 0
    for row, output in zip(rows, predictions, strict=True):
        gold = set(zip(row["starts"], row["ends"], strict=True))
        found = set(map(tuple, output))
        tp += len(found & gold)
        fp += len(found - gold)
        fn += len(gold - found)
    return {
        "sentences": len(rows),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
    }


def evaluate(name, model_path, verify):
    rows = load()
    if name == "crf":
        from .crf import fit, predict

        tagger = fit(rows)

        def infer(texts):
            return [predict(tagger, text) for text in texts]
    else:
        import torch

        from inference import MountainNER

        torch.set_num_threads(4)
        ner = MountainNER(model_path)

        def infer(texts):
            result = []
            for text, entities in zip(texts, ner(texts), strict=True):
                if any(text[e["start"] : e["end"]] != e["text"] for e in entities):
                    raise ValueError("Offset error")
                result.append([[e["start"], e["end"]] for e in entities])
            return result

    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    predictions = {}
    for split in ("validation", "supplementary"):
        subset = [r for r in rows if r["split"] == split]
        predictions[split] = infer([r["text"] for r in subset])
        print(name, split, score(subset, predictions[split]), flush=True)
    (output / f"{name}.json").write_text(json.dumps(predictions) + "\n")
    if verify:
        reference = json.loads((ROOT / "experiments" / f"{name}.json").read_text())
        if json.loads(json.dumps(predictions)) != reference:
            raise ValueError("Predictions differ from the archived run")
        print("All 378 predictions reproduced.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--crf", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    evaluate("crf" if args.crf else "ettin", args.model, args.verify)
