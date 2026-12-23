"""Offline English mountain extraction. One sentence per argument or line."""

import argparse, json, sys
from pathlib import Path
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer
from encoder_demo import recognize_batch

MODEL = Path(__file__).resolve().parent / "models/release"


class MountainNER:
    def __init__(self, path=None):
        if path is None:
            path = (
                MODEL
                if (MODEL / "0/config.json").is_file()
                else MODEL.with_name("ettin-voice-17")
            )
        path = Path(path)
        weights = path / "0" if (path / "0/config.json").is_file() else path
        if not (weights / "config.json").is_file():
            raise FileNotFoundError(
                "Run python train_encoder.py --voice --seed 17 first."
            )
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, add_prefix_space=True, local_files_only=True
        )
        self.model = (
            AutoModelForTokenClassification.from_pretrained(
                weights,
                local_files_only=True,
                reference_compile=False,
                attn_implementation="sdpa",
            )
            .to("cuda" if torch.cuda.is_available() else "cpu")
            .eval()
        )

    def __call__(self, texts):
        if isinstance(texts, str):
            return recognize_batch([texts], self.model, self.tokenizer, 1)[0]
        return recognize_batch(texts, self.model, self.tokenizer, 32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sentences", nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(4)
    ner = MountainNER()
    from itertools import islice

    source = iter(args.sentences or (line.rstrip("\r\n") for line in sys.stdin))
    while batch := list(islice(source, 32)):
        for sentence, entities in zip(batch, ner(batch), strict=True):
            print(
                json.dumps(dict(text=sentence, entities=entities), ensure_ascii=False)
            )
