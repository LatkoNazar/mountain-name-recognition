"""Shared first-subword alignment, padding and BIO decoding."""

import random

import torch

from .bio import LABELS, TOKEN, spans

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def encode(tok, rows):
    words, tags = zip(*rows)
    batch = tok(list(words), is_split_into_words=True, return_token_type_ids=False)
    data = []
    for i, ids in enumerate(batch["input_ids"]):
        y = []
        prev = None
        for j in batch.word_ids(i):
            y.append(-100 if j is None or j == prev else LABELS.index(tags[i][j]))
            prev = j
        assert sum(v != -100 for v in y) == len(words[i])
        data.append((ids, y))
    return data


def batches(data, bs, tok, shuffle=False):
    items = sorted(data, key=lambda r: len(r[0])) if shuffle else data
    chunks = [items[i : i + bs] for i in range(0, len(items), bs)]
    if shuffle:
        random.shuffle(chunks)
    for chunk in chunks:
        size = ((max(len(x) for x, _ in chunk) + 7) // 8) * 8

        def pad(seq, fill, size=size):
            return seq + [fill] * (size - len(seq))

        yield {
            "input_ids": torch.tensor(
                [pad(x, tok.pad_token_id) for x, _ in chunk], device=DEVICE
            ),
            "attention_mask": torch.tensor(
                [pad([1] * len(x), 0) for x, _ in chunk], device=DEVICE
            ),
            "labels": torch.tensor([pad(y, -100) for _, y in chunk], device=DEVICE),
        }


@torch.inference_mode()
def predict(model, tok, data, bs):
    model.eval()
    predictions = []
    for batch in batches(data, bs, tok):
        labels = batch.pop("labels")
        z = model(**batch).logits.argmax(-1)
        for row, mask in zip(z.tolist(), labels.tolist()):
            predictions.append([LABELS[i] for i, j in zip(row, mask) if j != -100])
    return predictions


def recognize_batch(texts, model, tok, bs):
    tokens = [list(TOKEN.finditer(text)) for text in texts]
    valid = [i for i, t in enumerate(tokens) if t]
    rows = [([m.group() for m in tokens[i]], ["O"] * len(tokens[i])) for i in valid]
    result = [[] for _ in texts]
    if not rows:
        return result
    data = encode(tok, rows)
    if any(len(ids) > model.config.max_position_embeddings for ids, _ in data):
        raise ValueError("Split long documents into sentences before inference.")
    for i, labels in zip(valid, predict(model, tok, data, bs), strict=True):
        for a, b in spans(labels):
            start = tokens[i][a].start()
            end = tokens[i][b - 1].end()
            result[i].append(
                {
                    "text": texts[i][start:end],
                    "start": start,
                    "end": end,
                    "label": "MOUNTAIN",
                }
            )
    return result
