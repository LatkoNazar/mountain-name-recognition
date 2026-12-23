"""Run the trained encoder on a batch of English sentences, or time its inference."""

import argparse, json, time, torch
from transformers import AutoModelForTokenClassification, AutoTokenizer
from train_encoder import (
    DEVICE,
    OUT,
    ROOT,
    corpus,
    partition,
    spans,
    TOKEN,
    encode,
    predict,
)
from statistics import median
from inference import features, MODEL, pycrfsuite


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
                dict(text=texts[i][start:end], start=start, end=end, label="MOUNTAIN")
            )
    return result


def benchmark(model, tok):
    rows = [v for k, v in corpus()[0].items() if partition(k) == "test"]
    data = encode(tok, rows)
    times = {}

    def measure(name, fn):
        fn()
        elapsed = []
        for _ in range(3):
            start = time.perf_counter()
            res = fn()
            elapsed.append(time.perf_counter() - start)
        times[name] = round(len(rows) / median(elapsed), 1)
        print(name, times[name])
        return res

    crf = pycrfsuite.Tagger()
    crf.open(str(MODEL.with_name("augmented_mountain.crfsuite")))
    measure("crf_cpu", lambda: [crf.tag(features(words)) for words, _ in rows])
    ref = None
    for bs in [1, 16, 32, 64]:
        out = measure(f"encoder_{DEVICE}_{bs}", lambda: predict(model, tok, data, bs))
        if ref is None:
            ref = out
        elif ref != out:
            print("Differences from single", sum(x != y for x, y in zip(out, ref)))
    (ROOT / "results/encoder_speed.json").write_text(json.dumps(times, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "texts",
        nargs="*",
        default=["We climbed Mont Blanc.", "We saw Mount Everest from a distance."],
    )
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--articles", action="store_true")
    p.add_argument("--mining", choices=["pos", "neg", "both"])
    p.add_argument("--round2", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--roles", action="store_true")
    p.add_argument("--real", action="store_true")
    p.add_argument("--voice", action="store_true")
    p.add_argument("--homonym", action="store_true")
    args = p.parse_args()
    if args.articles:
        OUT = OUT.with_name("ettin-articles")
    if args.mining:
        OUT = OUT.with_name("ettin-mined-" + args.mining)
    if args.round2:
        OUT = OUT.with_name("ettin-round2")
    if args.roles:
        OUT = OUT.with_name("ettin-roles")
    if args.real:
        OUT = OUT.with_name("ettin-real")
    if args.voice:
        OUT = OUT.with_name("ettin-voice")
    if args.homonym:
        OUT = OUT.with_name("ettin-homonym")
    if args.seed != 42:
        OUT = OUT.with_name(OUT.name + "-" + str(args.seed))
    torch.set_num_threads(4)
    model = (
        AutoModelForTokenClassification.from_pretrained(
            OUT, reference_compile=False, attn_implementation="sdpa"
        )
        .to(DEVICE)
        .eval()
    )
    tok = AutoTokenizer.from_pretrained(OUT, add_prefix_space=True)
    print(
        json.dumps(recognize_batch(args.texts, model, tok, args.bs), ensure_ascii=False)
    )
    if args.benchmark:
        benchmark(model, tok)
