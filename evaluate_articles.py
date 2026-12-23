"""Compare exact span and negative-sentence errors on fixed folds."""

import json
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer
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
    encode,
    predict,
    spans,
)


def evaluate(rows, model, tok):
    pred = predict(model, tok, encode(tok, rows), 32)
    tp = fp = fn = neg = alarm = 0
    errors = []
    for i, ((words, gold), out) in enumerate(zip(rows, pred, strict=True)):
        a, b = set(spans(gold)), set(spans(out))
        tp += len(a & b)
        fp += len(b - a)
        fn += len(a - b)
        if not a:
            neg += 1
            alarm += bool(b)
        if a != b:
            errors.append(dict(row=i, extra=sorted(b - a), missed=sorted(a - b)))
    return dict(
        n=len(rows),
        tp=tp,
        fp=fp,
        fn=fn,
        negatives=neg,
        false_alarm_sentences=alarm,
        precision=tp / (tp + fp),
        recall=tp / (tp + fn),
        f1=2 * tp / (2 * tp + fp + fn),
        errors=errors,
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    data, _ = corpus()
    tests = dict(
        articles=article_rows(data, list(extra_training(data)))["test"],
        pilot=list(annotated_examples(data, dataset())),
        original=[v for k, v in data.items() if partition(k) == "test"],
    )
    results = {}
    for path in (
        OUT,
        OUT.with_name("ettin-positives"),
        OUT.with_name("ettin-articles"),
    ):
        model = AutoModelForTokenClassification.from_pretrained(
            path, reference_compile=False, attn_implementation="sdpa"
        ).to(DEVICE)
        tok = AutoTokenizer.from_pretrained(path, add_prefix_space=True)
        results[path.name] = {}
        for name, rows in tests.items():
            r = evaluate(rows, model, tok)
            results[path.name][name] = r
            print(path.name, name, {k: v for k, v in r.items() if k != "errors"})
        del model
    (ROOT / "results/article_comparison.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
