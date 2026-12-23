"""Counterfactual training examples. Supervise only explicit mountain mentions."""

import json
import random
from string import Formatter
from round_two import key, read
from train import ROOT, annotated_examples

FRAMES = [
    ("{p} climbed {m}.", "{m} was climbed by {p}."),
    (
        "{p} reached the summit of {m} at dawn.",
        "{p} reached the village below the summit at dawn.",
    ),
    ("I saw {p} on the way up {m}.", "I saw {p} on the way up the trail."),
    (
        "After the storm, {p} descended {m}.",
        "After the storm, {p} descended the north ridge.",
    ),
    ("{p} led the first ascent of {m}.", "The first ascent of {m} was led by {p}."),
    ("We photographed {m} from the valley.", "We photographed {p} in the valley."),
    ("{p} and I climbed {m} last May.", "Last May, {m} was climbed by {p} and me."),
    (
        "The guide introduced us to {p} near {m}.",
        "The guide introduced us to {p} near camp.",
    ),
    ("Did {p} climb {m} alone?", "Was {m} climbed by {p} alone?"),
    ("The climber in this picture is {p}.", "The peak in this picture is {m}."),
    ("{p} climbed the north face of {m}.", "{p} climbed the stairs at the lodge."),
    ("We met {p} at the foot of {m}.", "We met {p} at the foot of the stairs."),
    ("The route up {m} was mapped by {p}.", "{p} mapped the route up {m}."),
    (
        "It was {m} that {p} climbed that summer.",
        "It was {p} who climbed {m} that summer.",
    ),
    ("Our team climbed {m} with {p}.", "Our team trained with {p}."),
    (
        "At sunrise, {p} stood on top of {m}.",
        "At sunrise, {p} stood on top of the tower.",
    ),
]
# A fictional surname and a summit may have exactly the same spelling.
HOMONYMS = [
    ("The summit of {x} is covered in snow.", "The portrait of {x} is on the wall."),
    (
        "We took a photo of the peak called {x}.",
        "We took a photo of the guide called {x}.",
    ),
    ("Our destination was a mountain named {x}.", "Our guide was a climber named {x}."),
    ("The village lies below the peak of {x}.", "The village elected {x} as mayor."),
    ("The expedition reached the top of {x}.", "The expedition hired {x} as a guide."),
    ("{x} was first climbed in June.", "{x} first climbed the ridge in June."),
    (
        "The team surveyed the slopes of {x}.",
        "The team interviewed {x} after the climb.",
    ),
    (
        "I sketched the outline of the mountain, {x}.",
        "I sketched the face of our guide, {x}.",
    ),
]


def make(fmt, values, targets, pair):
    text = ""
    entities = []
    for part, k, _, _ in Formatter().parse(fmt):
        text += part
        if k:
            a = len(text)
            text += values[k]
            if k in targets:
                entities.append(
                    dict(text=values[k], start=a, end=len(text), label="MOUNTAIN")
                )
    return dict(
        text=text, entities=entities, split="train", pair=pair, source="synthetic-role"
    )


def generate():
    rng = random.Random(804)
    peaks = [r["entities"][0]["text"] for r in read("rare_train")]
    rng.shuffle(peaks)
    first = "Iryna Bohdan Mateo Kateryna Amir Fatima Vera Daniel Oscar Juan Hana Olga Ines Patrick Emily Ravi Tariq Lin Yulia Jun Mia Diego Kofi Ayla Hugo Beatriz Noah Ivan Bohdana Polina Kai Aditya Luca Freya Karim Kaito Marta Laila Anya Roman Tomas Pavel Felix Nika Yana Max Rosa Lev Oksana Artem".split()
    last = "Reed Mori Torres Koval Patel Chen García Horvat Wu Ito Lee Shevchenko Flores Kwon Malik Silva Wang Khan Müller Petrenko Vega Ali Bondar Kim Singh Novak Ibrahim Schmidt Brooks Sato Mehta Okafor Weber Lindberg Costa Choi Cruz Tymoshenko Diaz Ivanenko Hassan Rahman Ortiz Nowak Jensen Popov Laurent Zhang Morgan Varga".split()
    people = first + [
        " ".join(rng.sample(first, 2) + [rng.choice(last)])
        if j % 7 == 0
        else first[j % len(first)] + " " + last[(j * 7 + j // 50) % len(last)]
        for j in range(110)
    ]
    rng.shuffle(people)
    for i, (m, p) in enumerate(zip(peaks, people)):
        for fmt in FRAMES[i % len(FRAMES)]:
            yield make(fmt, dict(m=m, p=p), {"m"}, i)
    for i, m in enumerate(peaks[160:], 160):
        for j, fmt in enumerate(HOMONYMS[i % len(HOMONYMS)]):
            yield make(fmt, dict(x=m), {"x"} if j == 0 else set(), i)


def pairs(data, train_rows):
    seen = set(data) | {" ".join(w).casefold() for w, _ in train_rows}
    for f in ["articles", "natural", "travel_test", "name_probe"]:
        seen.update(key(r["text"]) for r in read(f))
    yield from annotated_examples(seen, read("role_pairs"))


if __name__ == "__main__":
    rows = list(generate())
    assert len(set(key(r["text"]) for r in rows)) == len(rows)
    (ROOT / "data/processed/role_pairs.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )
    print(len(rows), sum(not r["entities"] for r in rows))
