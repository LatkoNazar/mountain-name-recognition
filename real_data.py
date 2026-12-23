"""Load attributed real-world sentences for training only."""
import json
from train import ROOT, annotated_examples, corpus
from round_two import key

PATH = ROOT / "data/processed/real5000.jsonl"


def blocked():
    texts = set(corpus()[0])
    urls, ids = set(), set()
    for path in PATH.parent.glob("*.jsonl"):
        if path == PATH:
            continue
        for line in path.read_text().splitlines():
            row = json.loads(line)
            texts.add(key(row["text"]))
            urls.add(row.get("source", "").casefold())
            ids.add(row.get("pmcid", ""))
    return texts, urls, ids


def validate(rows):
    texts, urls, ids = blocked()
    for r in rows:
        url = r["source"].casefold()
        if (r["split"] != "train" or r["license"] != "CC BY"
                or not url.startswith("https://doi.org/10.")
                or not r["pmcid"].startswith("PMC") or not r["authors"]
                or url in urls or r["pmcid"] in ids):
            raise ValueError(url)
        urls.add(url)
        ids.add(r["pmcid"])
    yield from annotated_examples(texts, rows)


def real_rows():
    rows = list(map(json.loads, PATH.read_text().splitlines()))
    if len(rows) != 5000:
        raise ValueError("Expected 5,000 real sentences")
    yield from validate(rows)
