"""Unicode tokenization and half-open BIO spans."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/ettin-voice-17"
LABELS = ["O", "B-MOUNTAIN", "I-MOUNTAIN"]
TOKEN = re.compile(r"\w+|[^\w\s]")


def spans(tags):
    start = None
    for i, label in enumerate([*tags, "O"]):
        if start is not None and not label.startswith("I-"):
            yield start, i
            start = None
        if label.startswith("B-") or (label.startswith("I-") and start is None):
            start = i
