"""Reproduce the four-epoch Ettin 68M fine-tune."""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.bio import LABELS, MODEL
from src.data import epoch, load
from src.encoder import DEVICE, batches, encode

SOURCE = "jhu-clsp/ettin-encoder-68m"
REV = "ac19ae4bc51093b31c475665ac872a936d056cc2"


def train(source, seed, out, bs=32):
    epochs = 4
    rows = load()
    inputs = [epoch(rows, i) for i in range(1, 5)]
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    opts = {"revision": REV} if source == SOURCE else {}
    tok = AutoTokenizer.from_pretrained(source, add_prefix_space=True, **opts)
    model = AutoModelForTokenClassification.from_pretrained(
        source,
        num_labels=3,
        id2label=dict(enumerate(LABELS)),
        label2id={v: i for i, v in enumerate(LABELS)},
        attn_implementation="sdpa",
        reference_compile=False,
        **opts,
    ).to(DEVICE)
    encoded = encode(tok, inputs[1])
    steps = (len(encoded) + bs - 1) // bs * epochs
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=5e-5, weight_decay=0.01, fused=DEVICE == "cuda"
    )
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    amp = DEVICE == "cuda" and torch.cuda.is_bf16_supported()
    report = {
        "seed": seed,
        "source": source,
        "revision": opts.get("revision"),
        "train": len(encoded),
        "batch": bs,
        "epochs": epochs,
        "bf16": amp,
        "loss": [],
        "steps": steps,
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    print(report, flush=True)
    start = time.perf_counter()
    for ep in range(epochs):
        model.train()
        losses = []
        epoch_data = encode(tok, inputs[ep]) if ep % 2 == 0 else encoded
        for batch in batches(epoch_data, bs, tok, True):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE, enabled=amp, dtype=torch.bfloat16):
                loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            scheduler.step()
            losses.append(loss.detach())
        report["loss"].append(torch.stack(losses).mean().item())
        print(ep + 1, report["loss"][-1], time.perf_counter() - start, flush=True)
    report["seconds"] = time.perf_counter() - start
    if DEVICE == "cuda":
        report["peak_allocated_MiB"] = torch.cuda.max_memory_allocated() / 2**20
    model.save_pretrained(out)
    tok.save_pretrained(out)

    (out / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", default=SOURCE, help="Pinned HF encoder or local copy"
    )
    parser.add_argument("--output", type=Path, default=MODEL)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    train(args.source, args.seed, args.output)
