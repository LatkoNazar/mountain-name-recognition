"""Paired seeds on frozen test sets and a controlled name substitution probe."""

import argparse, json, statistics
from collections import Counter, defaultdict
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from train_encoder import OUT, DEVICE, encode, predict, mined_rows, article_rows
from train import (
    ROOT,
    corpus,
    partition,
    names,
    extra_training,
    annotated_examples,
    spans,
)
from evaluate_mining import travel
from round_two import extension, read

SEEDS = (42, 17, 73)


def inputs():
    data, _ = corpus()
    tr = [v for k, v in data.items() if partition(k) == "train"] + list(
        extra_training(data)
    )
    articles = article_rows(data, tr)
    tr += articles["train"] + list(mined_rows(data, "both"))
    v = set().union(*(names(*v) for v in tr))
    extra = list(extension(data, tr))
    updated = v.union(*(names(*v) for v in extra))
    probe = list(annotated_examples(data, read("name_probe")))
    for r, row in zip(read("name_probe"), probe, strict=True):
        assert (
            bool(names(*row) & v)
            == bool(names(*row) & updated)
            == (r["group"] == "seen")
        )
    return (
        {
            "original": [v for k, v in data.items() if partition(k) == "test"],
            "articles": articles["test"],
            "travel": travel(data),
            "probe": probe,
        },
        v,
        updated,
    )


def metrics(c):
    t, p, n = c["tp"], c["fp"], c["fn"]
    return dict(
        c,
        precision=t / max(t + p, 1),
        recall=t / max(t + n, 1),
        f1=2 * t / max(2 * t + p + n, 1),
    )


def run(version, seed):
    path = OUT.with_name("ettin-" + version + ("" if seed == 42 else "-" + str(seed)))
    model = AutoModelForTokenClassification.from_pretrained(
        path, reference_compile=False, attn_implementation="sdpa"
    ).to(DEVICE)
    tok = AutoTokenizer.from_pretrained(path, add_prefix_space=True)
    folds, base, updated = inputs()
    meta = read("name_probe")
    counts = defaultdict(Counter)
    guesses = {}
    for split, rows in folds.items():
        out = predict(model, tok, encode(tok, rows), 32)
        guesses[split] = []
        for i, ((words, tags), pred) in enumerate(zip(rows, out, strict=True)):
            a = set(spans(tags))
            b = set(spans(pred))
            guesses[split].append(sorted(b))
            if split == "probe":
                r = meta[i]
                g = r["group"]
                ctx = r["context"]
                n = r["length"]
                levels = [
                    g,
                    g + "_" + ctx,
                    g + "_" + str(n),
                    g + "_" + ctx + "_" + str(n),
                ]
            else:
                levels = [split]
                if split in ["articles", "travel"]:
                    levels.append("pooled")
                    for x, y in a:
                        name = " ".join(words[x:y]).casefold()
                        category = (
                            "seen"
                            if name in base
                            else "added"
                            if name in updated
                            else "unseen"
                        )
                        counts["real_" + category].update(
                            gold=1,
                            exact=int((x, y) in b),
                            partial=int(
                                (x, y) not in b and any(u < y and x < v for u, v in b)
                            ),
                        )
            for k in levels:
                counts[k].update(
                    tp=len(a & b),
                    fp=len(b - a),
                    fn=len(a - b),
                    neg=int(not a),
                    alarm=int(not a and bool(b)),
                    partial=sum(any(u < y and x < v for u, v in b) for x, y in a - b),
                )
    stats = {
        k: dict(c) if k.startswith("real_") else metrics(c) for k, c in counts.items()
    }
    print(version, seed, stats["pooled"], flush=True)
    (ROOT / f"results/{version}-{seed}.json").write_text(
        json.dumps(dict(stats=stats, predictions=guesses), indent=1) + "\n"
    )


def summarize():
    report = {}
    for version in ["mined-both", "round2"]:
        runs = [
            json.loads((ROOT / f"results/{version}-{s}.json").read_text())["stats"]
            for s in SEEDS
        ]
        report[version] = {}
        for k in runs[0]:
            report[version][k] = {}
            for m in runs[0][k]:
                values = [r[k][m] for r in runs]
                report[version][k][m] = dict(
                    mean=statistics.mean(values),
                    sd=statistics.stdev(values),
                    values=values,
                )
    (ROOT / "results/round2_summary.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    for k in report["round2"]:
        if k.startswith("real_"):
            print(
                k,
                [
                    (
                        r[k]["gold"]["mean"],
                        r[k]["exact"]["values"],
                        r[k]["partial"]["values"],
                    )
                    for r in report.values()
                ],
            )
        elif k.count("_") <= 1:
            print(
                k,
                *[
                    [
                        round(r[k][m]["mean"] * 100, 2)
                        for m in ["precision", "recall", "f1"]
                    ]
                    for r in report.values()
                ],
            )


if __name__ == "__main__":
    torch.set_num_threads(4)
    p = argparse.ArgumentParser()
    p.add_argument("--version", choices=["mined-both", "round2"])
    p.add_argument("--seed", type=int, choices=SEEDS)
    args = p.parse_args()
    if args.version:
        for s in [args.seed] if args.seed else SEEDS:
            run(args.version, s)
    else:
        summarize()
