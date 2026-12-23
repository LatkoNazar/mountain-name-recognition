"""Post-hoc paired probe with fixed verb and name positions, role nouns exchanged."""

import sys, json, re
from statistics import mean
import torch
from evaluate_homonym import (
    LANDMARKS,
    NEW,
    OUT,
    ROOT,
    AutoTokenizer,
    AutoModelForTokenClassification,
    recognize_batch,
    DEVICE,
)
from summarize_voice import read, SEEDS, RESULTS

CUES = [
    ("The expedition log mentions a {} named {x} and a {} named {x}.", "guide", "peak"),
    (
        "A {} known as {x} appears next to a {} known as {x} in the photo.",
        "surveyor",
        "volcano",
    ),
    (
        "The first entry describes the {} {x}, and the second describes the {} {x}.",
        "climber",
        "mountain",
    ),
    (
        "I found a drawing of {x} the {} beside a drawing of {x} the {}.",
        "explorer",
        "peak",
    ),
]


def examples():
    out = []
    for n in LANDMARKS + NEW:
        for i, (template, p, m) in enumerate(CUES):
            for first, second, kind in [(p, m, "PM"), (m, p, "MP")]:
                text = template.format(first, second, x=n)
                pos = [list(t.span()) for t in re.finditer(re.escape(n), text)]
                assert len(pos) == 2
                out.append(
                    dict(
                        name=n,
                        frame=i,
                        kind=kind,
                        text=text,
                        gold=[pos[kind.index("M")]],
                    )
                )
    return out


def run(v, s):
    path = OUT.with_name("ettin-" + v + ("" if s == 42 else "-" + str(s)))
    model = AutoModelForTokenClassification.from_pretrained(
        path, reference_compile=False, attn_implementation="sdpa"
    ).to(DEVICE)
    tok = AutoTokenizer.from_pretrained(path, add_prefix_space=True)
    rows = examples()
    for r, p in zip(
        rows, recognize_batch([r["text"] for r in rows], model, tok, 32), strict=True
    ):
        r["pred"] = [[e["start"], e["end"]] for e in p]
    (RESULTS / f"cues_{v}_{s}.json").write_text(json.dumps(rows, indent=1))
    print(v, s, score(rows), flush=True)


def score(rows):
    assert len(rows) == 192
    return dict(
        exact=mean(r["pred"] == r["gold"] for r in rows),
        pair=mean(
            all(r["pred"] == r["gold"] for r in rows[i : i + 2])
            for i in range(0, len(rows), 2)
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    for s in map(int, sys.argv[2:]):
        run(sys.argv[1], s)
