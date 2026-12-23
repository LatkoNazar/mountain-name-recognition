"""Rebuild the compact model and its entity-level test report."""

import json, hashlib, re
from collections import Counter
import pycrfsuite
from inference import features, spans, MODEL, ROOT, TOKEN


def corpus():
    seen = {}
    stats = Counter()
    for file in ["raw/generated.txt", "processed/converted_train.txt"]:
        data = (ROOT / "data" / file).read_text(encoding="utf-8-sig")
        for block in re.split(r"\n\s*\n", data.strip()):
            words, tags = [], []
            for line in block.splitlines():
                word, label = line.rsplit(None, 1)
                if label not in ("O", "B-MOUNTAIN", "I-MOUNTAIN"):
                    raise ValueError(line)
                for i, token in enumerate(TOKEN.findall(word)):
                    words.append(token)
                    tags.append("I-MOUNTAIN" if i and label.startswith("B") else label)
            key = " ".join(words).casefold()
            stats["input"] += 1
            if key in seen:
                stats["duplicates"] += 1
                if tags != seen[key][1]:
                    stats["conflicts"] += 1
                continue
            seen[key] = (words, tags)
    return seen, dict(stats)


def partition(key):
    return (
        "test"
        if int(hashlib.sha256(key.encode()).hexdigest(), 16) % 5 == 0
        else "train"
    )


def names(words, tags):
    return {" ".join(words[a:b]).casefold() for a, b in spans(tags)}


def train():
    data, stats = corpus()
    trainer = pycrfsuite.Trainer(verbose=False)
    vocab = set()
    for key, (words, tags) in data.items():
        if partition(key) == "train":
            trainer.append(features(words), tags)
            vocab.update(names(words, tags))
    trainer.set_params(
        {
            "c1": 0.05,
            "c2": 0.08,
            "max_iterations": 120,
            "feature.possible_transitions": True,
        }
    )
    MODEL.parent.mkdir(exist_ok=True)
    trainer.train(str(MODEL))
    tagger = pycrfsuite.Tagger()
    tagger.open(str(MODEL))
    tp = fp = fn = novel = found = 0
    test = []
    errors = []
    for key, (words, tags) in data.items():
        if partition(key) != "test":
            continue
        test.append(key)
        gold = set(spans(tags))
        predicted = set(spans(tagger.tag(features(words))))
        tp += len(gold & predicted)
        fp += len(predicted - gold)
        fn += len(gold - predicted)
        for a, b in gold:
            if " ".join(words[a:b]).casefold() not in vocab:
                novel += 1
                found += int((a, b) in predicted)
        if predicted != gold:
            errors.append(
                dict(tokens=words, gold=sorted(gold), predicted=sorted(predicted))
            )
    report = dict(
        **stats,
        train=len(data) - len(test),
        test=len(test),
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / (tp + fp),
        recall=tp / (tp + fn),
        f1=2 * tp / (2 * tp + fp + fn),
        unseen_gold=novel,
        unseen_correct=found,
    )
    for file, value in [("metrics", report), ("errors", errors)]:
        (ROOT / "results" / f"{file}.json").write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n"
        )
    return report


if __name__ == "__main__":
    print(train())
