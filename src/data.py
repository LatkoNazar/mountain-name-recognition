"""Read the frozen corpus and reconstruct each ordered training pass."""

import hashlib
import json
from collections import Counter

from .bio import LABELS, ROOT

HASHES = [
    "098fde38d7e35216e60895362f8c39d433a2902307a6f5b1dcda802ba978069c",
    "94557d9a37b26119c374f48cdf1033e9576ad76f82a345de00ce9129c26ec2c4",
    "0ad0d2c097cfde861b2b35d68e43910c9a15106aa04c87ceffe3c58ecdf3cd34",
    "94557d9a37b26119c374f48cdf1033e9576ad76f82a345de00ce9129c26ec2c4",
]


def load():
    path = ROOT / "data/mountain-ner.jsonl"
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if Counter(r["split"] for r in rows) != {
        "train": 10000,
        "augmentation": 926,
        "validation": 198,
        "supplementary": 180,
    }:
        raise ValueError("Unexpected corpus split sizes")
    return rows


def epoch(rows, number):
    if number not in range(1, 5):
        raise ValueError("Expected epoch 1 through 4")
    active = sorted((r for r in rows if number in r["epochs"]), key=lambda r: r["slot"])
    if [r["slot"] for r in active] != list(range(10000)):
        raise ValueError("Duplicate or missing training slot")
    pairs = [(r["tokens"], [LABELS[i] for i in r["ner_tags"]]) for r in active]
    digest = hashlib.sha256()
    for pair in pairs:
        digest.update((json.dumps(pair, ensure_ascii=False) + "\n").encode())
    if digest.hexdigest() != HASHES[number - 1]:
        raise ValueError(f"Epoch {number} differs from the selected training run")
    return pairs
