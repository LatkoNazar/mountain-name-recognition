"""Export the exact seed-17 voice training inputs as Hugging Face JSON Lines."""

import csv, hashlib, json, sys
from pathlib import Path
from dose_audit import (
    assemble,
    substitutions,
    read,
    ROOT,
    D,
    TOKEN,
    spans,
    annotated_examples,
)


def records(path):
    return list(map(json.loads, path.read_text().splitlines()))


def build(out):
    out.mkdir(exist_ok=True, parents=True)
    tr = assemble()
    subs = substitutions(tr)
    generated = set()
    for block in (
        (ROOT / "data/raw/generated.txt")
        .read_text(encoding="utf-8-sig")
        .strip()
        .split("\n\n")
    ):
        generated.add(
            " ".join(
                t
                for line in block.splitlines()
                for t in TOKEN.findall(line.rsplit(None, 1)[0])
            ).casefold()
        )
    parts = {k: [] for k in ("train", "augmentation", "validation", "supplementary")}

    def add(split, family, row, pair, slot, epochs):
        words, tags = pair
        text = row.get("text", " ".join(words))
        offsets = list(TOKEN.finditer(text))
        assert words == [m.group() for m in offsets] and len(words) == len(tags)
        starts = [offsets[i].start() for i, j in spans(tags)]
        ends = [offsets[j - 1].end() for i, j in spans(tags)]
        if "entities" in row:
            assert sorted(zip(starts, ends)) == sorted(
                (e["start"], e["end"]) for e in row["entities"]
            )
        parts[split].append(
            dict(
                slot=slot,
                epochs=epochs,
                component=family,
                text=text,
                tokens=words,
                ner_tags=[["O", "B-MOUNTAIN", "I-MOUNTAIN"].index(t) for t in tags],
                starts=starts,
                ends=ends,
                source=row.get("source", ""),
                authors=row.get("authors", ""),
                license=row.get("license", "undocumented"),
                revision=str(row.get("revision", "")),
                pmcid=row.get("pmcid", ""),
                annotation=row.get("annotation", ""),
                flag=row.get("flag") or "",
            )
        )

    for i, pair in enumerate(tr[:1634]):
        name = (
            "generated"
            if " ".join(pair[0]).casefold() in generated
            else "converted_train"
        )
        add(
            "train",
            name,
            dict(
                source="https://github.com/LatkoNazar/mountain-name-recognition/blob/0935b85/data/"
                + (
                    "raw/generated.txt"
                    if name == "generated"
                    else "processed/converted_train.txt"
                )
            ),
            pair,
            i,
            [1, 2, 3, 4],
        )
    for f in [
        "extra_train",
        "articles",
        "mined",
        "hard2",
        "rare_train",
        "role_pairs",
        "real5000",
    ]:
        for row in read(f):
            if row.get("split", "train") != "train":
                continue
            i = len(parts["train"])
            if f == "extra_train":
                row.update(
                    source="https://www.naturalearthdata.com/",
                    authors="Natural Earth and project templates",
                )
            if f == "role_pairs":
                row.update(
                    source="https://www.geonames.org/",
                    license="GeoNames CC BY 4.0",
                    authors="GeoNames and project templates",
                )
            add("train", f, row, tr[i], i, [2, 4] if i in subs else [1, 2, 3, 4])
    parents = {r["pmcid"]: r for r in parts["train"] if r["component"] == "real5000"}
    count = {}
    for r in records(ROOT / "data/augmentation/voice.jsonl"):
        parent = parents[r["parent"]]
        i = parent["slot"]
        k = count.get(i, 0)
        count[i] = k + 1
        r.update(
            authors=parent["authors"],
            license=parent["license"],
            pmcid=r["parent"],
            annotation=r["kind"],
        )
        add(
            "augmentation",
            "voice",
            r,
            subs[i][k],
            i,
            [1, 3] if len(subs[i]) == 1 else [1 + 2 * k],
        )
    for split, f, rows in [
        ("validation", f, [r for r in read(f) if r["split"] == "test"])
        for f in ("articles", "travel_test")
    ] + [("supplementary", "secondary", records(D / "secondary.jsonl"))]:
        for r, pair in zip(rows, annotated_examples({}, rows), strict=True):
            add(split, f, r, pair, -1, [])
    assert list(map(len, parts.values())) == [10000, 926, 198, 180]
    with (out / "mountain-ner.jsonl").open("w", encoding="utf-8") as stream:
        for name, rows in parts.items():
            for r in rows:
                stream.write(
                    json.dumps({"split": name, **r}, ensure_ascii=False) + "\n"
                )
    verify(out)


def verify(out):
    from collections import Counter

    rows = records(out / "mountain-ner.jsonl")
    assert Counter(r["split"] for r in rows) == dict(
        train=10000, augmentation=926, validation=198, supplementary=180
    )
    assert all(
        bool(r["epochs"]) == (r["split"] in {"train", "augmentation"}) for r in rows
    )
    with (D / "epoch_inputs.csv").open() as fp:
        checks = [r for r in csv.DictReader(fp) if r["dose"] == "0"]
    assert len(checks) == 4
    for check in checks:
        ep = int(check["epoch"])
        data = sorted((r for r in rows if ep in r["epochs"]), key=lambda r: r["slot"])
        assert [r["slot"] for r in data] == list(range(10000))
        h = hashlib.sha256()
        for r in data:
            tags = [["O", "B-MOUNTAIN", "I-MOUNTAIN"][n] for n in r["ner_tags"]]
            h.update(
                (json.dumps([r["tokens"], tags], ensure_ascii=False) + "\n").encode()
            )
        assert h.hexdigest() == check["sha256"]
        print(ep, h.hexdigest())


if __name__ == "__main__":
    build(Path(sys.argv[1]))
