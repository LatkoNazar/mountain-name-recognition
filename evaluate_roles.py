"""Check role confusions separately from exact-span F1 on fixed natural text."""

from collections import Counter
import json, statistics, sys
from train_encoder import ROOT, DEVICE, OUT
from transformers import AutoTokenizer, AutoModelForTokenClassification
import torch
from encoder_demo import recognize_batch
from evaluate_round2 import SEEDS, run
from round_two import key, read


def cases():
    names = list(
        dict.fromkeys(
            r["name"]
            for r in json.loads((ROOT / "results/people_probe.json").read_text())
            if r["name"] != "Mont Blanc"
        )
    )
    templates = [
        ("subject", "{} climbed Mont Blanc.", "Mont Blanc"),
        ("met", "We met {}.", None),
        ("object", "They climbed {}.", None),
        ("passive", "Mont Blanc was climbed by {}.", "Mont Blanc"),
        (
            "before",
            "Before {} arrived, the team had already climbed Mount Everest.",
            "Mount Everest",
        ),
        (
            "after",
            "On their way down from Mount Everest, the climbers stopped to help {}.",
            "Mount Everest",
        ),
        ("verb", "{} reached the top of Mount Everest yesterday.", "Mount Everest"),
        ("person_only", "The rescue team called {} after the storm.", None),
        ("peak", "The mountain was called {} by the survey team.", True),
        ("guide", "The guide was called {} by the survey team.", None),
    ]
    seen = {key(r["text"]) for r in read("role_pairs")}
    rows = []
    for n in names:
        for kind, fmt, expected in templates:
            text = fmt.format(n)
            assert key(text) not in seen
            val = n if expected is True else expected
            a = text.index(val) if val else None
            rows.append(
                dict(
                    name=n,
                    kind=kind,
                    text=text,
                    gold=None
                    if kind == "object"
                    else ([[a, a + len(val)]] if val else []),
                )
            )
    return rows


def probe(version, seed):
    path = OUT.with_name("ettin-" + version + ("" if seed == 42 else "-" + str(seed)))
    model = AutoModelForTokenClassification.from_pretrained(
        path, reference_compile=False, attn_implementation="sdpa"
    ).to(DEVICE)
    tok = AutoTokenizer.from_pretrained(path, add_prefix_space=True)
    rows = cases()
    preds = recognize_batch([r["text"] for r in rows], model, tok, 32)
    scores = Counter()
    for row, pred in zip(rows, preds, strict=True):
        row["pred"] = [[e["start"], e["end"]] for e in pred]
        if row["gold"] is None:
            scores["object_name_detected"] += int(
                any(e["text"] == row["name"] for e in pred)
            )
        else:
            scores[row["kind"]] += int(row["gold"] == row["pred"])
    print(version, seed, scores, flush=True)
    (ROOT / f"results/person_{version}_{seed}.json").write_text(
        json.dumps(dict(rows=rows, scores=scores), ensure_ascii=False, indent=1) + "\n"
    )


def summarize():
    report = {}
    for v in ["round2", "roles"]:
        metrics = [
            json.loads((ROOT / f"results/{v}-{s}.json").read_text())["stats"]
            for s in SEEDS
        ]
        scores = [
            json.loads((ROOT / f"results/person_{v}_{s}.json").read_text())["scores"]
            for s in SEEDS
        ]
        report[v] = {k: [r[k] for r in scores] for k in scores[0]}
        for k in ["original", "travel", "articles", "pooled"]:
            report[v][k] = {
                m: [r[k][m] for r in metrics]
                for m in ["precision", "recall", "f1", "alarm"]
            }
        print(v, report[v]["pooled"])
    (ROOT / "results/roles_summary.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    if len(sys.argv) > 1:
        seed = int(sys.argv[1])
        run("roles", seed)
        for v in ["round2", "roles"]:
            probe(v, seed)
    else:
        summarize()
