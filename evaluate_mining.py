"""Paired evaluation of article baseline, extra positives, hard negatives and both."""

import json
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer
from evaluate_articles import evaluate
from train_encoder import (
    OUT,
    ROOT,
    DEVICE,
    corpus,
    partition,
    article_rows,
    extra_training,
    annotated_examples,
    dataset,
    TOKEN,
)


def travel(data):
    def read(name):
        return list(
            map(
                json.loads,
                (ROOT / "data/processed" / (name + ".jsonl")).read_text().splitlines(),
            )
        )

    old = read("articles") + read("natural") + read("mined")
    rows = read("travel_test")
    seen = {r["source"].casefold() for r in old}
    revisions = {str(r.get("revision")).split("oldid=")[-1] for r in old}
    keys = set(data) | {" ".join(w).casefold() for w, _ in extra_training(data)}
    keys.update(" ".join(TOKEN.findall(r["text"])).casefold() for r in old)
    for row in rows:
        src = row["source"].casefold()
        rev = row["revision"].split("oldid=")[-1]
        if src in seen or rev in revisions or row["split"] != "test":
            raise ValueError(src)
        revisions.add(rev)
        seen.add(src)
    return list(annotated_examples(keys, rows))


def compare():
    torch.set_num_threads(4)
    data, _ = corpus()
    folds = dict(
        articles=article_rows(data, list(extra_training(data)))["test"],
        pilot=list(annotated_examples(data, dataset())),
        original=[v for k, v in data.items() if partition(k) == "test"],
        travel=travel(data),
    )
    results = {}
    for name in ["articles", "mined-pos", "mined-neg", "mined-both"]:
        path = OUT.with_name("ettin-" + name)
        model = AutoModelForTokenClassification.from_pretrained(
            path, reference_compile=False, attn_implementation="sdpa"
        ).to(DEVICE)
        tok = AutoTokenizer.from_pretrained(path, add_prefix_space=True)
        results[name] = {}
        for fold, rows in folds.items():
            result = evaluate(rows, model, tok)
            results[name][fold] = result
            print(
                name,
                fold,
                *(result[k] for k in ["tp", "fp", "fn", "false_alarm_sentences"]),
                *(round(100 * result[k], 2) for k in ["precision", "recall", "f1"]),
            )
        del model
    (ROOT / "results/mining.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    compare()
