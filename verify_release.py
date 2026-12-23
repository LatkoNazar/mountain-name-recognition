"""Validate the shipped checkpoint against saved offsets from both evaluations."""

import json, torch
from mountain import MountainNER, MODEL
from select_release import ROOT, D, read, sha, save


def check():
    lock = json.loads((D / "lock.json").read_text())
    assert sha(MODEL / "0/model.safetensors") == lock["inputs"]["voice-17"]
    assert sha(D / "protocol.md") == lock["protocol"]
    ner = MountainNER()
    assert ner("") == [] and ner([]) == []
    dev = [
        r
        for f in ("articles", "travel_test")
        for r in read(ROOT / f"data/processed/{f}.jsonl")
        if r["split"] == "test"
    ]
    s = ROOT / "research/dose_v1"
    raw = json.loads((s / "secondary_predictions.json").read_text())
    out = {}
    for name, rows, expected in [
        (
            "development",
            dev,
            json.loads((D / "predictions.json").read_text())[lock["best"]["name"]],
        ),
        (
            "S1",
            read(s / "secondary.jsonl"),
            raw["pred"][raw["doses"].index(0)][raw["seeds"].index(17)],
        ),
    ]:
        tp = fp = fn = alarms = 0
        errors = []
        for i, (row, ents, ref) in enumerate(
            zip(rows, ner([x["text"] for x in rows]), expected, strict=True)
        ):
            assert all(row["text"][e["start"] : e["end"]] == e["text"] for e in ents)
            p = {(e["start"], e["end"]) for e in ents}
            assert sorted(p) == sorted(map(tuple, ref)), (name, i, p, ref)
            g = {(e["start"], e["end"]) for e in row["entities"]}
            tp += len(p & g)
            fp += len(p - g)
            fn += len(g - p)
            alarms += int(not g and bool(p))
            if p != g:
                errors.append(dict(index=i, missed=sorted(g - p), extra=sorted(p - g)))
        out[name] = dict(
            n=len(rows),
            tp=tp,
            fp=fp,
            fn=fn,
            alarms=alarms,
            precision=tp / (tp + fp),
            recall=tp / (tp + fn),
            f1=2 * tp / (2 * tp + fp + fn),
        )
        print(name, out[name])
        save(D / (name + "_errors.json"), errors)
    save(D / "verified.json", out)


if __name__ == "__main__":
    torch.set_num_threads(4)
    check()
