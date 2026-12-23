"""Offline BIO decoding. Character intervals are half open, in Python code points."""

from pathlib import Path
import re, json, argparse
import pycrfsuite

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/mountain.crfsuite"
TOKEN = re.compile(r"\w+|[^\w\s]")


def features(tokens):
    rows = []
    for i, w in enumerate(tokens):
        row = {"bias": 1.0, "suffix": w.lower()[-3:], "prefix": w.lower()[:3]}
        for j in range(max(0, i - 2), min(i + 3, len(tokens))):
            t = tokens[j]
            row.update(
                {
                    f"{j - i}:word": t.casefold(),
                    f"{j - i}:cap": t[0].isupper(),
                    f"{j - i}:alpha": t.isalpha(),
                    f"{j - i}:upper": t.isupper(),
                }
            )
        row["first"] = i == 0
        row["last"] = i == len(tokens) - 1
        rows.append(row)
    return rows


def spans(tags):
    start = None
    for i, label in enumerate([*tags, "O"]):
        if start is not None and not label.startswith("I-"):
            yield start, i
            start = None
        if label.startswith("B-") or (label.startswith("I-") and start is None):
            start = i


def recognize(text, model=MODEL):
    matches = list(TOKEN.finditer(text))
    if not matches:
        return []
    tagger = pycrfsuite.Tagger()
    tagger.open(str(model))
    tags = tagger.tag(features([m.group() for m in matches]))
    entities = []
    for i, j in spans(tags):
        a, b = matches[i].start(), matches[j - 1].end()
        entities.append(dict(text=text[a:b], start=a, end=b, label="MOUNTAIN"))
    return entities


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    print(json.dumps(recognize(parser.parse_args().text), ensure_ascii=False, indent=2))
