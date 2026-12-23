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


def extra_training(data):
    rows = (ROOT / "data/processed/extra_train.jsonl").read_text().splitlines()
    yield from annotated_examples(data, map(json.loads, rows))


def annotated_examples(data, rows):
    seen = set(data)
    for row in rows:
        text = row["text"]
        tokens = list(TOKEN.finditer(text))
        words = [m.group() for m in tokens]
        key = " ".join(words).casefold()
        if key in seen:
            raise ValueError(f"Duplicate training example: {text}")
        seen.add(key)
        tags = ["O"] * len(words)
        for entity in row["entities"]:
            a, b = entity["start"], entity["end"]
            i = next(j for j, m in enumerate(tokens) if m.start() == a)
            stop = next(j + 1 for j, m in enumerate(tokens) if m.end() == b)
            if (
                entity["label"] != "MOUNTAIN"
                or text[a:b] != entity["text"]
                or stop <= i
                or any(t != "O" for t in tags[i:stop])
            ):
                raise ValueError(text)
            tags[i:stop] = ["B-MOUNTAIN"] + ["I-MOUNTAIN"] * (stop - i - 1)
        yield words, tags


def train(augmented=False, natural=False):
    augmented = augmented or natural
    prefix = "augmented_" if augmented else ""
    if natural:
        prefix = "natural_"
    model = MODEL.with_name(prefix + MODEL.name)
    data, stats = corpus()
    trainer = pycrfsuite.Trainer(verbose=False)
    vocab = set()
    for key, (words, tags) in data.items():
        if partition(key) == "train":
            trainer.append(features(words), tags)
            vocab.update(names(words, tags))
    extra = 0
    if augmented:
        for words, tags in extra_training(data):
            trainer.append(features(words), tags)
            vocab.update(names(words, tags))
            extra += 1
        stats["synthetic_added"] = extra
        stats["input"] += extra
    if natural:
        rows = [
            json.loads(line)
            for line in (ROOT / "data/processed/natural.jsonl").read_text().splitlines()
        ]
        stats["natural_added"] = 0
        for words, tags in annotated_examples(
            data, (r for r in rows if r["split"] == "train")
        ):
            trainer.append(features(words), tags)
            vocab.update(names(words, tags))
            extra += 1
            stats["input"] += 1
            stats["natural_added"] += 1
    trainer.set_params(
        {
            "c1": 0.05,
            "c2": 0.08,
            "max_iterations": 120,
            "feature.possible_transitions": True,
        }
    )
    MODEL.parent.mkdir(exist_ok=True)
    trainer.train(str(model))
    tagger = pycrfsuite.Tagger()
    tagger.open(str(model))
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
        train=len(data) - len(test) + extra,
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
        (ROOT / "results" / f"{prefix}{file}.json").write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n"
        )
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--augmented", action="store_true")
    parser.add_argument(
        "--natural",
        action="store_true",
        help="Use both synthetic and natural additions",
    )
    print(train(**vars(parser.parse_args())))
