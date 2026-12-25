"""Offline English mountain extraction. One sentence per argument or line."""

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.bio import MODEL
from src.encoder import DEVICE, recognize_batch


class MountainNER:
    def __init__(self, path=MODEL):
        path = Path(path)
        if not (path / "config.json").is_file():
            raise FileNotFoundError(
                f"No Ettin checkpoint at {path}. Run python train.py first."
            )
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, add_prefix_space=True, local_files_only=True
        )
        self.model = (
            AutoModelForTokenClassification.from_pretrained(
                path,
                local_files_only=True,
                reference_compile=False,
                attn_implementation="sdpa",
            )
            .to(DEVICE)
            .eval()
        )

    def __call__(self, texts):
        if isinstance(texts, str):
            return recognize_batch([texts], self.model, self.tokenizer, 1)[0]
        return recognize_batch(texts, self.model, self.tokenizer, 32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sentences", nargs="*")
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    torch.set_num_threads(4)
    ner = MountainNER(args.model)
    from itertools import islice

    source = iter(args.sentences or (line.rstrip("\r\n") for line in sys.stdin))
    while batch := list(islice(source, 32)):
        for sentence, entities in zip(batch, ner(batch), strict=True):
            print(
                json.dumps({"text": sentence, "entities": entities}, ensure_ascii=False)
            )
