"""Same spelling, independent occurrence labels. Synthetic examples only."""

import json, random
from role_pairs import make
from train import ROOT, annotated_examples
from round_two import key, read
from real_data import blocked

PATH = ROOT / "data/augmentation/homonym.jsonl"
NAMES = (
    """Foster Hall Rivera Stone Brooks Taylor Blair Chen Dalton Cooper Silva Hallam Jensen Fischer Mercer Petrova Novak Patel Morgan Walker Grant Hill Ross Sutton Abbott Frost Lane Young Diaz Cruz Keller Clark Lawson Harper Costa Green Bell Dixon Fox Hayes Blake Reid Torres Scott Ward Gray Mason Turner""".split()
    + [
        "Van Horn",
        "De Leon",
        "Del Rio",
        "Le Roux",
        "Van Dyke",
        "De Silva",
        "Von Berg",
        "Du Pont",
    ]
)
# Each row has two slots. Neither identical spelling nor position determines its label.
FRAMES = [
    (
        "Dr. {p} surveyed the northern slopes of {m}.",
        "The northern slopes of {m} were surveyed by Dr. {p}.",
    ),
    (
        "{p} was the first person to climb {m}.",
        "The first ascent of {m} was made by {p}.",
    ),
    (
        "Our guide {p} pointed out the summit of {m}.",
        "From the summit of {m}, our guide {p} waved to us.",
    ),
    (
        "After interviewing {p}, we skied down {m}.",
        "After descending {m}, we interviewed {p}.",
    ),
    (
        "Professor {p} mapped the glaciers on {m}.",
        "The glaciers on {m} were mapped by Professor {p}.",
    ),
    (
        "{p} saw fresh snow on the peak of {m}.",
        "Fresh snow covered the peak of {m} when {p} arrived.",
    ),
    (
        "The climber called {p} reached the top of {m}.",
        "On the way up {m}, we passed a climber called {p}.",
    ),
    (
        "I asked {p} how high {m} was.",
        "How high is {m}, according to the geologist {p}?",
    ),
    (
        "{p} photographed the east face of {m}.",
        "The east face of {m} was photographed by {p}.",
    ),
    (
        "According to {p}, the volcano {m} is dormant.",
        "The volcano {m} is dormant, according to {p}.",
    ),
    (
        "In her field notes, {p} described the ascent of {m}.",
        "The ascent of {m} was described in a report by {p}.",
    ),
    (
        "{p} led an expedition to the summit of {m}.",
        "An expedition to the summit of {m} was led by {p}.",
    ),
]
CONTROL = [
    (
        "I recognized {p} when {p} spoke.",
        "We ascended {m} and camped on the summit of {m}.",
    ),
    (
        "Dr. {p} arrived before the lecture given by Dr. {p}.",
        "The summit of {m} was visible, but the base of {m} was hidden.",
    ),
    (
        "The guide was named {p}, and we paid {p} in cash.",
        "Our goal was to climb {m} and then ski down {m}.",
    ),
    (
        "When {p} returned, I asked {p} about the climb.",
        "The slopes of {m} are steep, and the summit of {m} is icy.",
    ),
]


def generate():
    rows = []
    for i, name in enumerate(NAMES):
        for j in range(3):
            pair = (i + 4 * j) % len(FRAMES)
            for k, fmt in enumerate(FRAMES[pair]):
                r = make(fmt, {"m": name, "p": name}, {"m"}, 4 * i + j)
                rows.append(
                    dict(
                        r,
                        kind=("PM", "MP")[k],
                        name=name,
                        synthetic=True,
                        source="synthetic-homonym",
                    )
                )
        for k, fmt in enumerate(CONTROL[i % len(CONTROL)]):
            r = make(fmt, {"m": name, "p": name}, {"m"}, 4 * i + 3)
            rows.append(
                dict(
                    r,
                    kind=("PP", "MM")[k],
                    name=name,
                    synthetic=True,
                    source="synthetic-homonym",
                )
            )
    random.Random(416).shuffle(rows)
    return rows


def rotate(train_rows):
    rows = list(map(json.loads, PATH.read_text().splitlines()))
    if rows != generate():
        raise ValueError("Unexpected homonym data")
    index = {" ".join(w).casefold(): i for i, (w, _) in enumerate(train_rows)}
    seen = blocked()[0] | set(index)
    seen.update(
        key(json.loads(l)["text"])
        for l in (PATH.parent / "voice.jsonl").read_text().splitlines()
    )
    slots = [index[key(r["text"])] for r in read("role_pairs")]
    random.Random(51).shuffle(slots)
    return {
        i: [pair]
        for i, pair in zip(
            slots[: len(rows)], annotated_examples(seen, rows), strict=True
        )
    }


if __name__ == "__main__":
    rows = generate()
    print(len(NAMES), len(rows))
    PATH.write_text("".join(json.dumps(r) + "\n" for r in rows))
