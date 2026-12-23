"""Change only the surroundings of the same nonce, then check span boundaries."""

from evaluate_round2 import SEEDS
from round_two import read
from encoder_demo import recognize_batch
from train_encoder import ROOT, DEVICE, OUT
from transformers import AutoTokenizer, AutoModelForTokenClassification
import json, torch
from collections import Counter


def probes():
    rows = []
    for r in read("name_probe"):
        if r["group"] != "nonce" or r["context"] != "explicit":
            continue
        n = r["entities"][0]["text"]
        for kind, fmt in [
            ("peak", "The expedition reached the summit of {} before dark."),
            ("village", "The expedition reached the village of {} before dark."),
            ("school", "I went to {} High School in September."),
            ("lower", "The expedition reached the summit of {} before dark."),
            ("border", "From the summit of {}, Mara could see Lake Arvo."),
        ]:
            name = n.lower() if kind == "lower" else n
            text = fmt.format(name)
            a = text.index(name)
            rows.append(
                dict(
                    name=n,
                    kind=kind,
                    length=r["length"],
                    text=text,
                    gold=[] if kind in ("school", "village") else [[a, a + len(name)]],
                )
            )
    return rows


def compare(version, seed, rows):
    path = OUT.with_name("ettin-" + version + ("" if seed == 42 else "-" + str(seed)))
    model = AutoModelForTokenClassification.from_pretrained(
        path, reference_compile=False, attn_implementation="sdpa"
    ).to(DEVICE)
    tok = AutoTokenizer.from_pretrained(path, add_prefix_space=True)
    pred = recognize_batch([r["text"] for r in rows], model, tok, 32)
    scores = Counter()
    for row, out in zip(rows, pred, strict=True):
        spans = [[e["start"], e["end"]] for e in out]
        row[version + str(seed)] = spans
        scores[row["kind"]] += int(spans == row["gold"])
    print(version, seed, scores, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    rows = probes()
    for version in ("mined-both", "round2"):
        for s in SEEDS:
            compare(version, s, rows)
    (ROOT / "results/contrast.json").write_text(
        json.dumps(rows, ensure_ascii=False) + "\n"
    )
