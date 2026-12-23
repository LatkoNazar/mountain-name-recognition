"""Assistant labels assigned from reading the selected sentences, before S1 inference."""

from datetime import datetime, timezone
from collections import Counter
import hashlib, json
from pathlib import Path

D = Path(__file__).resolve().parent / "research/dose_v1"
# Every absent index was read and assigned no mountain spans.
labels = {
    0: "Mount Lebanon",
    1: "Beskydy Mountains",
    2: "Altai Mountains",
    5: "Tianshan Mountains|Altai Mountains",
    7: "Mount Huang",
    9: "Cordillera Central",
    10: "Mount Kenya",
    12: "Mount Elgon",
    13: "Carajás Mountain",
    14: "Carpathian Mountain",
    15: "Mount Cameroon",
    16: "Mount Kinabalu",
    18: "Changbai Mountain",
    21: "Hengduan Mountain",
    22: "San Bernardino Mountains",
    23: "Guatematan Cordillera",
    24: "Altai Mountain",
    27: "Mount Tara",
    29: "Mount Taibai",
    30: "Wuzhi Mountain",
    31: "Andes Mountains",
    32: "San Bernardino Mountains",
    33: "Nanling Mountain Range",
    34: "Rocky Mountain",
    39: "Sicani Mountains",
    43: "Mount Jinggangshan|Luoxiao Mountains",
    44: "Cordillera Negra",
    46: "Mt. Cameroon",
    47: "Mount Golija",
    50: "Mount Cameroon",
    51: "Himalaya Range",
    52: "Taibai Mountain|Qinling Mountain Ridge",
    53: "Mount Damavand",
    57: "Sierra Madre Oriental",
    58: "Mount Cameroon",
    60: "Andes",
    61: "Andes",
    64: "Western Alps",
    65: "Northern Calcareous Alps|Eastern Alps",
    66: "Andes",
    67: "Alps",
    68: "Alps",
    69: "European Alps",
    70: "Alps",
    71: "Andes",
    72: "Pyrenees",
    73: "Andes",
    74: "Alps",
    75: "Andes",
    76: "Andes",
    77: "Swiss Alps",
    78: "Pyrenees",
    79: "Andes",
    80: "Himalayas",
    81: "Andes",
    83: "Carnic Alps",
    84: "Alps",
    85: "Alps",
    86: "Himalayas",
    87: "Alps",
    88: "Alps",
    89: "Italian Alps",
    90: "Zillertal Alps",
    91: "Himalaya",
    93: "Italian Alps",
    95: "Pyrenees",
    96: "Alps",
    97: "Bavarian Alps",
    98: "French Alps",
    99: "Albanian Alps",
    100: "Italian Alps",
    101: "Andes",
    102: "Alps",
    103: "Andes",
    104: "Andes",
    105: "Alps",
    107: "Alps",
    108: "Andes",
    109: "Himalayas",
    111: "Andes",
    112: "Northern Apennines",
    113: "Andes",
    114: "Alps",
    116: "Alps",
    117: "Andes",
    118: "Himalaya",
    119: "Central Alps",
    135: "Ventania",
}
flags = {
    0: "Range vs region; snow context favours physical feature",
    3: "Project title containing range",
    6: "Capitalized regional unit",
    7: "Attributive use with bee population",
    10: "Attributive geographic use",
    13: "Lower-case range excluded",
    14: "Attributive population or taxon",
    18: "Volcano used as hazard scenario",
    21: "Singular Mountain followed by lower-case range",
    23: "Source spelling and adjacent highlands",
    24: "Singular Mountain followed by lower-case range",
    34: "Attributive regional use",
    36: "Capitalized area label",
    43: "Mountain name modifying lower-case region",
    48: "District only",
    50: "Mountain name modifying lower-case area",
    51: "Boundary of range name",
    52: "Boundary of ridge name",
    54: "Religious monument",
    56: "Populated region or range",
    58: "Mountain name modifying lower-case area",
    61: "Hyphenated transition",
    62: "Altai region only",
    65: "Two range names, subdivision boundaries",
    66: "Geographic qualifiers",
    79: "Hyphenated regional boundary",
    80: "Country qualifier",
    86: "Country qualifier",
    93: "Nested subregional qualifiers",
    101: "Regional qualifiers",
    104: "Species names joined to suffix by source markup",
    110: "Regional population label",
    112: "Named subdivision",
    119: "Named subdivision",
    128: "Fragment at abbreviation boundary",
    135: "Mountain belt followed by lower-case system",
    155: "Orogenic system vs range",
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze():
    src = D / "secondary_items.jsonl"
    registry = json.loads((D / "secondary_exclusions.json").read_text())
    assert sha(src) == registry["sample_sha256"]
    out = []
    for i, r in enumerate(map(json.loads, src.read_text().splitlines())):
        assert (
            r["id"] == i
            and r["pmcid"] not in registry["pmcids"]
            and r["source"].casefold() not in registry["dois"]
        )
        r["entities"] = []
        for name in labels[i].split("|") if i in labels else []:
            assert r["text"].count(name) == 1
            a = r["text"].index(name)
            r["entities"].append(
                dict(text=name, start=a, end=a + len(name), label="MOUNTAIN")
            )
        out.append(
            dict(r, annotation="assistant-context-review", flag=flags.get(i, ""))
        )
    assert (
        len({x["pmcid"] for x in out})
        == len(out)
        == len({x["source"].casefold() for x in out})
        == 180
    )
    f = D / "secondary.jsonl"
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    if f.exists():
        assert payload == f.read_text()
        return
    f.write_text(payload)
    info = dict(
        frozen_at=datetime.now(timezone.utc).isoformat(),
        sha256=sha(f),
        items=sha(src),
        protocol=sha(D / "secondary.md"),
        annotation_script=sha(Path(__file__)),
        rows=len(out),
        flagged=len(flags),
        positive=len(labels),
        mentions=sum(len(r["entities"]) for r in out),
    )
    (D / "secondary_lock.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    freeze()
