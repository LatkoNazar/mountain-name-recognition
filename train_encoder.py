"""Fine-tune an English encoder for word-level mountain BIO tagging."""

import argparse, json, time, random
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    get_linear_schedule_with_warmup,
)
from train import corpus, partition, extra_training, annotated_examples
from inference import ROOT, spans, TOKEN
from evaluate_natural import dataset

SOURCE = "jhu-clsp/ettin-encoder-68m"
REV = "ac19ae4bc51093b31c475665ac872a936d056cc2"
LABELS = ["O", "B-MOUNTAIN", "I-MOUNTAIN"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = ROOT / "models" / "ettin-bio"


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

        def pad(seq, fill):
            return seq + [fill] * (size - len(seq))

        yield dict(
            input_ids=torch.tensor(
                [pad(x, tok.pad_token_id) for x, _ in chunk], device=DEVICE
            ),
            attention_mask=torch.tensor(
                [pad([1] * len(x), 0) for x, _ in chunk], device=DEVICE
            ),
            labels=torch.tensor([pad(y, -100) for _, y in chunk], device=DEVICE),
        )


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


def score(model, tok, rows, bs):
    pred = predict(model, tok, encode(tok, rows), bs)
    tp = fp = fn = 0
    for (_, gold), out in zip(rows, pred, strict=True):
        a, b = set(spans(gold)), set(spans(out))
        tp += len(a & b)
        fp += len(b - a)
        fn += len(a - b)
    return dict(
        sentences=len(rows), tp=tp, fp=fp, fn=fn, f1=2 * tp / (2 * tp + fp + fn)
    )


def article_rows(data, train_rows):
    path = ROOT / "data/processed/articles.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    known = set(data) | {" ".join(words).casefold() for words, _ in train_rows}
    pilot = list(
        map(
            json.loads, (ROOT / "data/processed/natural.jsonl").read_text().splitlines()
        )
    )
    known.update(" ".join(TOKEN.findall(r["text"])).casefold() for r in pilot)
    sources = {r["source"] for r in rows}
    assert len(rows) == len(sources) and sources.isdisjoint(r["source"] for r in pilot)
    result = {"train": [], "test": []}
    for row, pair in zip(rows, annotated_examples(known, rows), strict=True):
        result[row["split"]].append(pair)
    return result


def mined_rows(data, mode):
    seen = set(data) | {" ".join(w).casefold() for w, t in extra_training(data)}
    sources = set()
    for f in ["articles", "natural"]:
        for line in (ROOT / f"data/processed/{f}.jsonl").read_text().splitlines():
            row = json.loads(line)
            sources.add(row["source"].casefold())
            seen.add(" ".join(TOKEN.findall(row["text"])).casefold())
    rows = list(
        map(json.loads, (ROOT / "data/processed/mined.jsonl").read_text().splitlines())
    )
    for row in rows:
        src = row["source"].casefold()
        if (
            src in sources
            or row["split"] != "train"
            or (not row["entities"] and not row["mined_predictions"])
        ):
            raise ValueError(src)
        sources.add(src)
    for w, t in annotated_examples(seen, rows):
        if mode == "both" or (mode == "pos") == any(tag != "O" for tag in t):
            yield w, t


def train(
    source,
    bs,
    epochs,
    articles=False,
    positive_only=False,
    mining=None,
    seed=42,
    round2=False,
    roles=False,
    real=False,
    voice=False,
    homonym=False,
    dose=None,
):
    if dose is not None:
        if dose not in (64, 128, 256):
            raise ValueError(dose)
        homonym = True
    voice = voice or homonym
    real = real or voice
    roles = roles or real
    round2 = round2 or roles
    if round2:
        mining = "both"
    if mining and positive_only:
        raise ValueError("Choose just one experiment")
    articles = articles or bool(mining)
    articles = articles or positive_only
    out = OUT.with_name("ettin-articles") if articles else OUT
    if positive_only:
        out = OUT.with_name("ettin-positives")
    if mining:
        out = OUT.with_name("ettin-mined-" + mining)
    if round2:
        out = OUT.with_name("ettin-round2")
    if roles:
        out = OUT.with_name("ettin-roles")
    if real:
        out = OUT.with_name("ettin-real")
    if voice:
        out = OUT.with_name("ettin-voice")
    if homonym:
        out = OUT.with_name("ettin-homonym")
    if dose is not None:
        out = OUT.with_name(f"ettin-dose{dose}")
    if seed != 42:
        out = out.with_name(out.name + "-" + str(seed))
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
    data, _ = corpus()
    train_rows = [v for k, v in data.items() if partition(k) == "train"] + list(
        extra_training(data)
    )
    test = [v for k, v in data.items() if partition(k) == "test"]
    natural = list(annotated_examples(data, dataset()))
    if articles:
        additions = article_rows(data, train_rows)
        train_rows.extend(
            (w, t)
            for w, t in additions["train"]
            if not positive_only or any(label != "O" for label in t)
        )
    if mining:
        train_rows.extend(mined_rows(data, mining))
    if round2:
        from round_two import extension

        train_rows.extend(extension(data, train_rows))
    if roles:
        from role_pairs import pairs

        train_rows.extend(pairs(data, train_rows))
    if real:
        from real_data import real_rows

        train_rows.extend(real_rows())
    encoded = encode(tok, train_rows)
    alternatives = []
    if voice:
        from voice_data import substitutions

        groups = substitutions(train_rows)
        if homonym:
            from homonym_data import rotate

            full = rotate(train_rows)
            if dose is not None:
                from dose_plan import subset

                full = subset(full, dose)
            groups.update(full)
        for k in range(2):
            alt = encoded.copy()
            variants = encode(tok, [v[k % len(v)] for v in groups.values()])
            for i, x in zip(groups, variants, strict=True):
                alt[i] = x
            alternatives.append(alt)
    steps = (len(encoded) + bs - 1) // bs * epochs
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=5e-5, weight_decay=0.01, fused=DEVICE == "cuda"
    )
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    amp = DEVICE == "cuda" and torch.cuda.is_bf16_supported()
    report = dict(
        seed=seed,
        source=SOURCE,
        revision=REV,
        train=len(encoded),
        batch=bs,
        epochs=epochs,
        bf16=amp,
        loss=[],
        steps=steps,
        parameters=sum(p.numel() for p in model.parameters()),
    )
    print(report)
    start = time.perf_counter()
    for ep in range(epochs):
        model.train()
        losses = []
        epoch_data = alternatives[(ep // 2) % 2] if voice and ep % 2 == 0 else encoded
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
        print(ep + 1, report["loss"][-1], time.perf_counter() - start)
    report["seconds"] = time.perf_counter() - start
    if DEVICE == "cuda":
        report["peak_allocated_MiB"] = torch.cuda.max_memory_allocated() / 2**20
    model.save_pretrained(out)
    tok.save_pretrained(out)
    report["original"] = score(model, tok, test, bs)
    report["natural"] = score(model, tok, natural, bs)
    print(report)
    if articles:
        report["articles"] = score(model, tok, additions["test"], bs)
    name = "ettin_articles.json" if articles else "ettin.json"
    if positive_only:
        name = "ettin_positives.json"
    if mining:
        name = "ettin_mined_" + mining + ".json"
    if round2:
        name = "ettin_round2.json"
    if roles:
        name = "ettin_roles.json"
    if real:
        name = "ettin_real.json"
    if voice:
        name = "ettin_voice.json"
    if homonym:
        name = "ettin_homonym.json"
    if dose is not None:
        name = f"ettin_dose{dose}.json"
        report["dose"] = dose
    if seed != 42:
        name = name.replace(".json", f"_{seed}.json")
    (ROOT / "results" / name).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", default=SOURCE)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--articles", action="store_true")
    p.add_argument("--positive-only", action="store_true")
    p.add_argument("--mining", choices=["pos", "neg", "both"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--round2", action="store_true")
    p.add_argument("--roles", action="store_true")
    p.add_argument("--real", action="store_true")
    p.add_argument("--voice", action="store_true")
    p.add_argument("--homonym", action="store_true")
    p.add_argument("--dose", type=int, choices=[64, 128, 256])
    train(**vars(p.parse_args()))
