"""Controlled substitution and order probes held out of both fine-tuning arms."""

import sys, json, re
from homonym_data import NAMES, make, PATH
from real_data import blocked
from round_two import key, read
from evaluate_voice import run, probe, challenge
from encoder_demo import recognize_batch
from train_encoder import OUT, ROOT, DEVICE
from transformers import AutoModelForTokenClassification, AutoTokenizer
import torch

LANDMARKS = [
    "Everest",
    "Fuji",
    "Kilimanjaro",
    "Denali",
    "Aconcagua",
    "Merapi",
    "Mont Blanc",
    "Baxter Peak",
]
NEW = [
    "Velsaro",
    "Korveth",
    "Delmira",
    "Nalven",
    "Orsene",
    "Tavrix",
    "Lomeri",
    "Zanvay",
    "Liravo",
    "Fenvar",
    "Corvani",
    "Kelsinor",
    "Van Telvo",
    "De Lorvan",
    "Rin Valo",
    "Sen Varel",
]
PATTERNS = [
    ("PM", "{p} studied the glaciers of {m}."),
    ("MP", "The glaciers of {m} were studied by {p}."),
    ("PM", "During the descent, {p} took a core sample on {m}."),
    ("MP", "On {m}, a core sample was taken by {p} during the descent."),
    ("PM", "It was {p} who measured the height of {m}."),
    ("MP", "It was {m} whose height was measured by {p}."),
    ("PM", "When we reached Dr. {p}, the team was already halfway up {m}."),
    ("MP", "Halfway up {m}, the team received a call from Dr. {p}."),
    ("PP", "The ranger thanked {p} for the map that {p} had drawn."),
    ("PP", "When Dr. {p} spoke, everyone turned to face Dr. {p}."),
    ("MM", "Snow fell on {m} while the upper slopes of {m} were still exposed."),
    ("MM", "We scaled {m} in May and returned to the peak of {m} in July."),
    ("P", "The expedition appointed {p} as its new leader."),
    ("M", "A new route leads to the summit of {m} from the south."),
    ("P", "The avalanche report was signed by Dr. {p}."),
    ("M", "The mountain known as {m} has two distinct summits."),
]


def cases():
    blocked_text = blocked()[0] | {key(r["text"]) for r in read("real5000")}
    for path in [PATH, PATH.parent / "voice.jsonl"]:
        blocked_text.update(
            key(json.loads(l)["text"]) for l in path.read_text().splitlines()
        )
    all_text = "\n".join(blocked_text)
    assert not set(NAMES) & set(NEW + LANDMARKS)
    rows = []
    for name in LANDMARKS + NEW:
        if name in NEW:
            assert not re.search(
                r"(?<!\w)" + re.escape(key(name)) + r"(?!\w)", all_text
            ), name
        for i, (kind, fmt) in enumerate(PATTERNS):
            r = make(fmt, dict(m=name, p=name), {"m"}, i // 2)
            assert key(r["text"]) not in blocked_text, r["text"]
            blocked_text.add(key(r["text"]))
            spans = [list(m.span()) for m in re.finditer(re.escape(name), r["text"])]
            gold = [[e["start"], e["end"]] for e in r["entities"]]
            assert len(spans) == len(kind) and gold == [
                s for s, c in zip(spans, kind) if c == "M"
            ]
            rows.append(
                dict(
                    text=r["text"],
                    name=name,
                    group="novel" if name in NEW else "landmark",
                    kind=kind,
                    frame=i,
                    spans=spans,
                    gold=gold,
                )
            )
    return rows


def predict_cases(v, s, rows):
    folder = OUT.with_name("ettin-" + v + ("" if s == 42 else "-" + str(s)))
    tok = AutoTokenizer.from_pretrained(folder, add_prefix_space=True)
    model = AutoModelForTokenClassification.from_pretrained(
        folder, reference_compile=False, attn_implementation="sdpa"
    ).to(DEVICE)
    preds = recognize_batch([r["text"] for r in rows], model, tok, 32)
    out = [
        dict(r, pred=[[e["start"], e["end"]] for e in p])
        for r, p in zip(rows, preds, strict=True)
    ]
    (ROOT / f"results/repeated_{v}_{s}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1)
    )
    print(v, s, out[0], sum(r["gold"] == r["pred"] for r in out), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    rows = cases()
    v = sys.argv[1]
    for seed in map(int, sys.argv[2:]):
        predict_cases(v, seed, rows)
        if v == "homonym":
            run(v, seed)
            probe(v, seed)
            challenge(v, seed)
