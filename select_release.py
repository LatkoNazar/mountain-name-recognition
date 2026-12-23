"""Compare deployment candidates on development data only."""

import json, hashlib, sys
from pathlib import Path
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer
from train_encoder import ROOT, DEVICE, LABELS, TOKEN, batches, encode, spans

D = ROOT / "research/final"
FAMILIES = ["voice", "real", "dose64"]
TARGET = ROOT / "models/release"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return AutoModelForTokenClassification.from_pretrained(
        path, reference_compile=False, attn_implementation="sdpa"
    ).eval()


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def mean_model(paths):
    model = load(paths[0])
    if len(paths) > 1:
        state = model.state_dict()
        for path in paths[1:]:
            other = load(path).state_dict()
            for key, t in state.items():
                if t.is_floating_point():
                    t.add_(other[key])
                else:
                    assert torch.equal(t, other[key])
        for t in state.values():
            if t.is_floating_point():
                t.div_(len(paths))
    return model


def evaluate(rows):
    tok = AutoTokenizer.from_pretrained(
        ROOT / "models/ettin-voice", add_prefix_space=True
    )
    words = [list(TOKEN.finditer(x["text"])) for x in rows]
    data = encode(tok, [([m.group() for m in w], ["O"] * len(w)) for w in words])

    @torch.inference_mode()
    def run(model):
        model.to(DEVICE)
        out = []
        for b in batches(data, 32, tok):
            valid = b.pop("labels") != -100
            out.append(model(**b).logits[valid].cpu())
        return torch.cat(out)

    def score(z):
        pred = []
        tp = fp = fn = 0
        for row, w, ids in zip(
            rows, words, z.argmax(-1).split([len(w) for w in words]), strict=True
        ):
            gold = {(e["start"], e["end"]) for e in row["entities"]}
            p = {
                (w[i].start(), w[j - 1].end())
                for i, j in spans([LABELS[k] for k in ids.tolist()])
            }
            pred.append(sorted(p))
            tp += len(p & gold)
            fp += len(p - gold)
            fn += len(gold - p)
        return dict(
            tp=tp,
            fp=fp,
            fn=fn,
            precision=tp / (tp + fp),
            recall=tp / (tp + fn),
            f1=2 * tp / (2 * tp + fp + fn),
        ), pred

    return run, score, tok


def save(path, x):
    path.write_text(json.dumps(x, indent=2) + "\n")


def main():
    rows = [
        r
        for f in ("articles", "travel_test")
        for r in read(ROOT / f"data/processed/{f}.jsonl")
        if r["split"] == "test"
    ]
    assert len(rows) == 198 and sum(len(r["entities"]) for r in rows) == 66
    run, score, tok = evaluate(rows)
    paths = {}
    cache = {}
    results = []
    preds = {}

    def record(kind, keys, z):
        metrics, p = score(z)
        name = kind + "_" + "_".join(keys)
        results.append(
            dict(
                name=name,
                kind=kind,
                keys=keys,
                passes=len(keys) if kind == "logits" else 1,
                **metrics,
            )
        )
        preds[name] = p
        print(
            name,
            metrics["tp"],
            metrics["fp"],
            round(metrics["f1"] * 100, 2),
            flush=True,
        )

    for family in FAMILIES:
        for suffix in ["", "-17", "-73"]:
            key = family + suffix
            paths[key] = ROOT / "models" / ("ettin-" + key)
            cache[key] = run(load(paths[key]))
            record("single", [key], cache[key])
    for families in [[x] for x in FAMILIES] + [
        ["real", "voice"],
        ["voice", "dose64"],
        FAMILIES,
    ]:
        keys = [k for k in paths if k.split("-")[0] in families]
        record("logits", keys, torch.stack([cache[k] for k in keys]).mean(0))
        record("weights", keys, run(mean_model([paths[k] for k in keys])))
    best = max(results, key=lambda r: (r["f1"], -r["passes"], r["recall"]))
    print("Selected", best)
    save(D / "development.json", results)
    save(D / "predictions.json", preds)
    save(
        D / "lock.json",
        dict(
            best=best,
            inputs={k: sha(p / "model.safetensors") for k, p in paths.items()},
            protocol=sha(D / "protocol.md"),
        ),
    )
    export(best, paths, tok)


def export(best, paths, tok):
    keys = best["keys"]
    groups = [[k] for k in keys] if best["kind"] == "logits" else [keys]
    for i, group in enumerate(groups):
        mean_model([paths[k] for k in group]).save_pretrained(TARGET / str(i))
    tok.save_pretrained(TARGET)
    save(
        TARGET / "release.json",
        dict(candidate=best["name"], models=[str(i) for i in range(len(groups))]),
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
