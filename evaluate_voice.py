"""Minimal pairs derived only from held-out texts. No probe is used for fitting."""

from collections import Counter
import json, sys
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer
from evaluate_roles import probe
from evaluate_round2 import run
from train_encoder import DEVICE, OUT, ROOT
from encoder_demo import recognize_batch
from round_two import key, read
from real_data import blocked

# The bracketed words are the complete gold spans. The named agents are fictitious.
# (fold, test row, verb, object, adjunct)
FRAMES = [
    (
        "articles",
        9,
        "sampled",
        "375 plants",
        "along an elevation gradient on [Gongga Mountain]",
    ),
    (
        "articles",
        11,
        "isolated",
        "strain SED1 T",
        "from glacial samples collected on [Mount Deception]",
    ),
    (
        "articles",
        19,
        "reconstructed",
        "the eruptive history of [Kohala]",
        "from volcanic deposits",
    ),
    (
        "articles",
        20,
        "marked",
        "[Baxter Peak]",
        "as the northern end of the Appalachian Trail",
    ),
    ("articles", 23, "photographed", "[Pumori] and [Everest]", "during a ski trip"),
    ("articles", 25, "named", "the peak", "[Mount Townsend]"),
    (
        "articles",
        26,
        "examined",
        "the volcanic rocks on [Aconcagua]",
        "under a microscope",
    ),
    (
        "articles",
        28,
        "mapped",
        "the granite core of [Huascarán]",
        "in the [Cordillera Blanca]",
    ),
    (
        "articles",
        29,
        "renamed",
        "a summit in the [Premier Range]",
        "[Mount Pierre Elliott Trudeau]",
    ),
    (
        "articles",
        41,
        "measured",
        "the increase in precipitation intensity",
        "in the western [Qilian Mountains]",
    ),
    ("travel_test", 6, "recorded", "the highest temperature", "on [Mount Le Conte]"),
    (
        "travel_test",
        16,
        "surveyed",
        "the southwest side of [Whistler Mountain]",
        "from a gondola",
    ),
    ("travel_test", 24, "photographed", "the [Black Mountains]", "from [Sugar Loaf]"),
    ("travel_test", 26, "crossed", "the [Pyrenees]", "on the way to Spain"),
    ("travel_test", 44, "charted", "the [Carpathian Mountains]", "around Transylvania"),
    ("travel_test", 54, "climbed", "[Champagne Castle]", "at sunrise"),
    (
        "articles",
        1,
        "documented",
        "a series of explosive volcanic eruptions",
        "last year",
    ),
    (
        "articles",
        6,
        "tracked",
        "migrating birds",
        "between breeding and wintering sites",
    ),
    ("articles", 15, "counted", "47,939 herbarium records", "during the survey"),
    (
        "travel_test",
        1,
        "visited",
        "Joshua Tree National Park",
        "in the Southern California Desert",
    ),
    ("travel_test", 3, "left", "the vehicle", "at Hualapai Hilltop"),
    ("travel_test", 4, "explored", "Bryce Canyon National Park", "in Utah"),
    ("travel_test", 5, "photographed", "the mountains", "through Delicate Arch"),
    ("travel_test", 7, "reached", "Mount Desert Island", "via Ellsworth"),
    ("travel_test", 11, "visited", "Denali National Park", "last winter"),
    ("travel_test", 20, "checked", "the bus schedule", "at Inverness"),
    ("travel_test", 37, "mapped", "the trails", "above the valley floor"),
    (
        "travel_test",
        39,
        "examined",
        "the Zugspitze Railway timetable",
        "beside the station",
    ),
]
NAMES = ["Marta Reyes", "Jonas Reed", "Lin Wen", "Noah Laurent"]
TRAPS = ["Dr. Everest", "Ada Baker", "Prof. Fuji", "George Townsend"]


def cases():
    parents = {
        k: [r for r in read(k) if r["split"] == "test"]
        for k in ("articles", "travel_test")
    }
    known = blocked()[0] | {key(r["text"]) for r in read("real5000")}
    for l in (ROOT / "data/augmentation/voice.jsonl").read_text().splitlines():
        known.add(key(json.loads(l)["text"]))
    out = []
    for i, (fold, idx, v, obj, tail) in enumerate(FRAMES):
        src = parents[fold][idx]
        for kind, who in [
            ("generic", "the field team"),
            ("person", NAMES[i % 4]),
            ("tricky", TRAPS[i % 4]),
        ]:
            for voice in ["active", "passive"]:
                aux = (
                    "were"
                    if obj
                    in [
                        "375 plants",
                        "[Pumori] and [Everest]",
                        "the volcanic rocks on [Aconcagua]",
                        "the [Black Mountains]",
                        "the [Pyrenees]",
                        "the [Carpathian Mountains]",
                        "migrating birds",
                        "47,939 herbarium records",
                        "the mountains",
                        "the trails",
                    ]
                    else "was"
                )
                s = (
                    f"{who} {v} {obj} {tail}."
                    if voice == "active"
                    else f"{obj} {aux} {v} by {who} {tail}."
                )
                if voice == "passive" and v in ("named", "renamed", "marked"):
                    s = f"{obj} {aux} {v} {tail} by {who}."
                s = s[:1].upper() + s[1:]
                text = ""
                gold = []
                for part in s.split("["):
                    if "]" in part:
                        name, rest = part.split("]")
                        gold.append([len(text), len(text) + len(name)])
                        text += name + rest
                    else:
                        text += part
                assert key(text) not in known
                known.add(key(text))
                assert Counter(text[a:b] for a, b in gold) == Counter(
                    e["text"] for e in src["entities"]
                )
                out.append(
                    dict(
                        frame=i,
                        kind=kind,
                        voice=voice,
                        text=text,
                        gold=gold,
                        source=src["source"],
                        original=src["text"],
                    )
                )
    return out


def challenge(version, seed):
    path = OUT.with_name("ettin-" + version + ("" if seed == 42 else "-" + str(seed)))
    model = AutoModelForTokenClassification.from_pretrained(
        path, reference_compile=False, attn_implementation="sdpa"
    ).to(DEVICE)
    tok = AutoTokenizer.from_pretrained(path, add_prefix_space=True)
    rows = cases()
    for r, p in zip(
        rows, recognize_batch([r["text"] for r in rows], model, tok, 32), strict=True
    ):
        r["pred"] = [[e["start"], e["end"]] for e in p]
    (ROOT / f"results/syntax_{version}_{seed}.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1)
    )
    print(version, seed, sum(r["pred"] == r["gold"] for r in rows), len(rows))


if __name__ == "__main__":
    torch.set_num_threads(4)
    version = sys.argv[1]
    seed = int(sys.argv[2])
    run(version, seed)
    probe(version, seed)
    challenge(version, seed)
