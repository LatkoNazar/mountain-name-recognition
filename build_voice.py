"""Create synthetic training variants from parsed Europe PMC sentences."""

import json, random, re, sys
from pathlib import Path
from collections import Counter
import spacy
from spacy.tokens import DocBin

ROOT = Path(__file__).resolve().parent
ACTORS = [
    "Mira Sato",
    "Iris Kovac",
    "Samir Nadir",
    "Owen Chen",
    "Noor Patel",
    "Lina Novak",
    "Diego Mora",
    "Aya Silva",
    "Robin Keller",
    "Dr. Vega",
    "Mina Park",
    "Jo Kim",
    "Tara Ali",
    "Theo Nguyen",
    "Lea Roth",
    "Eli Marin",
    "the research team",
    "the lead author",
]
PAST = set(
    "collected conducted used identified reported isolated observed assessed performed investigated recorded characterized studied examined evaluated tested detected obtained measured analyzed analysed sampled compared estimated surveyed explored selected calculated quantified monitored documented mapped reviewed interviewed extracted sequenced photographed recorded reconstructed modelled modeled determined deployed applied described established measured estimated simulated developed analysed found".split()
)


def first(t, upper):
    return t[:1].upper() + t[1:] if upper else t[:1].lower() + t[1:]


def variants(d, actor, team):
    s = d.text
    if ":" in s or re.search(
        r"\b(?:we are|we were|we have|we do|we ourselves|ours|our|ourselves)\b", s, re.I
    ):
        return
    if (
        not d.has_annotation("DEP")
        or len(list(d.sents)) != 1
        or re.search(r"\b(our|us|ourselves)\b", s, re.I)
    ):
        return
    v = next(t for t in d if t.dep_ == "ROOT")
    if v.pos_ != "VERB":
        return
    sub = next((t for t in v.children if t.dep_ in ("nsubj", "nsubjpass")), None)
    if sub is None:
        return
    c = list(v.children)
    if (
        sub.lower_ == "we"
        and sub.dep_ == "nsubj"
        and len(re.findall(r"\bwe\b", s, re.I)) == 1
    ):
        if sub.i and d[sub.i - 1].text != ",":
            return
        # Keep plural agreement even when the original is in the present tense.
        who = (
            actor
            if v.tag_ == "VBD" and not any(t.dep_ in ("aux", "conj") for t in c)
            else team
        )
        yield (
            "actor",
            s[: sub.idx] + (first(who, True) if not sub.i else who) + s[sub.idx + 2 :],
        )
        obj = next((t for t in c if t.dep_ == "dobj"), None)
        if (
            obj is None
            or v.text not in PAST
            or v.i != sub.i + 1
            or obj.left_edge.i != v.i + 1
            or obj.tag_ not in ("NN", "NNS")
            or any(
                t.dep_
                in ("conj", "aux", "neg", "ccomp", "advcl", "xcomp", "oprd", "prt")
                for t in c
            )
            or any(t.dep_ in ("conj", "relcl", "acl") for t in obj.subtree)
        ):
            return
        start = obj.left_edge
        if not start.text.islower() or obj.right_edge.i - start.i > 15:
            return
        end = obj.right_edge.idx + len(obj.right_edge)
        tail = s[end:]
        if tail != "." and not re.match(
            r" (in|at|on|from|during|across|near|using|with|along|between|for|throughout) ",
            tail,
        ):
            return
        if " by " in s or tail.startswith(" from ") or v.text == "used":
            return
        phrase = s[start.idx : end]
        if not sub.i:
            phrase = first(phrase, True)
        aux = "were" if obj.tag_ == "NNS" else "was"
        yield "passive", s[: sub.idx] + f"{phrase} {aux} {v.text} by {actor}" + tail
    elif sub.dep_ == "nsubjpass" and v.text in PAST:
        aux = next((t for t in c if t.dep_ == "auxpass"), None)
        if (
            not aux
            or aux.text not in ("was", "were")
            or aux.i + 1 != v.i
            or sub.left_edge.i != 0
            or sub.right_edge.i != aux.i - 1
            or any(t.dep_ in ("agent", "conj", "advcl", "ccomp", "oprd") for t in c)
            or re.search(r"\bby\b", s)
            or d[0].pos_ not in ("DET", "ADJ", "NOUN", "NUM")
            or d[0].is_upper
        ):
            return
        tail = s[v.idx + len(v) :]
        if not re.match(
            r" (in|at|on|from|during|across|near|using|with|along|between|for|throughout|to|as|based) ",
            tail,
        ):
            return
        obj = first(s[: aux.idx].strip(), False)
        yield "active", f"{first(actor, True)} {v.text} {obj}" + tail
        if tail.startswith(" from "):
            return
        yield "agent", s[: v.idx + len(v)] + " by " + actor + tail


def project(row, text):
    spans = []
    for name in dict.fromkeys(e["text"] for e in row["entities"]):
        matches = list(re.finditer(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text))
        if len(matches) != sum(e["text"] == name for e in row["entities"]):
            return None
        spans.extend(
            dict(text=name, start=m.start(), end=m.end(), label="MOUNTAIN")
            for m in matches
        )
    return sorted(spans, key=lambda e: e["start"])


def main():
    rows = list(map(json.loads, open(ROOT / "data/processed/real5000.jsonl")))
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    docs = (
        DocBin().from_disk(sys.argv[1]).get_docs(nlp.vocab)
        if len(sys.argv) > 1
        else nlp.pipe((r["text"] for r in rows), batch_size=64)
    )
    rng = random.Random(707)
    out = []
    for r, d in zip(rows, docs, strict=True):
        assert r["text"] == d.text
        for kind, text in variants(
            d, rng.choice(ACTORS), rng.choice(ACTORS[:-2]) + " and colleagues"
        ):
            spans = project(r, text)
            if spans is None or re.search(r"\b(?:i|we|our|us|my)\b", text, re.I):
                continue
            out.append(
                dict(
                    parent=r["pmcid"],
                    source=r["source"],
                    split="train",
                    kind=kind,
                    text=text,
                    entities=spans,
                    synthetic=True,
                )
            )
    print(
        Counter((r["kind"], bool(r["entities"])) for r in out),
        len(set(r["parent"] for r in out)),
    )
    (ROOT / "data/augmentation/voice.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in out)
    )


if __name__ == "__main__":
    main()
