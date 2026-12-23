"""Freeze one sentence per new scientific paper, without checkpoint predictions."""

import re, sys, json, html, hashlib
from pathlib import Path
from collections import Counter
from real_data import blocked
from round_two import key
from train import ROOT

D = ROOT / "research/dose_v1"
PAT = [
    re.compile(
        r"\b(?:Mount|Mt\.|(?:[A-Z][\w-]+ ){1,3}(?:Mountains?|Range|Peak|Volcano|Massif)|Cordillera|Sierra)\s?\b"
    ),
    re.compile(
        r"\b(?:Alps|Andes|Himalayas?|Kilimanjaro|Everest|Rockies|Appalachians|Carpathians|Caucasus|Pyrenees|Apennines|Karakoram|Dolomites|Etna|Merapi|Western Ghats|Hindu Kush|Tatra[s]?|Altai|Fuji|Zagros|Hengduan|Tian Shan|Urals)\b"
    ),
    re.compile(
        r"\b(?:glaciers?|alpine|himalayan|andean|mountainous|national park|volcanic|volcano|summit|ridge|valley|mountains?|climbing|peak)\b",
        re.I,
    ),
]


def clean(s):
    s = re.sub("<h[1-6][^>]*>.*?</h[1-6]>", " ", s, flags=re.I)
    s = " ".join(html.unescape(re.sub("<[^>]+>", "", s)).split())
    for t in re.split(
        r"(?<!Mt\.)(?<!St\.)(?<!Dr\.)(?<!sp\.)(?<!al\.)(?<!\b[A-Z]\.)(?<=\.) +(?=[A-Z])",
        s,
    ):
        if not (
            9 <= len(t.split()) <= 27
            and len(t) <= 163
            and re.fullmatch(r"[A-Z].*[a-z0-9)]\.", t)
        ):
            continue
        if t.count("(") != t.count(")") or re.search(
            r"\[|\]|[<>@{}=]|\b(?:et al|nov|spp?|subsp|etc|Fig|var|cf|vs|ca)\.$|\.\.\.|\bsp\. nov|(?:\s[.,])|\b[A-Z]+[a-z]*[a-z][A-Z][a-z]+",
            t,
        ):
            continue
        yield t


def getrows(p):
    return json.loads(p.read_bytes())["resultList"]["result"]


def grams(t):
    w = key(t).split()
    return set(zip(*(w[i:] for i in range(8))))


def sha(t):
    return hashlib.sha256(t.encode()).hexdigest()


def main(work):
    dest = D / "secondary_items.jsonl"
    if dest.exists():
        raise FileExistsError(dest)
    old, urls, ids = blocked()
    for f in [
        ROOT / "data/processed/real5000.jsonl",
        *(ROOT / "data/augmentation").glob("*.jsonl"),
    ]:
        for l in f.read_text().splitlines():
            r = json.loads(l)
            ids.add(r.get("pmcid", ""))
            urls.add(r.get("source", "").casefold())
            old.add(key(r["text"]))
    for p in [
        *work.glob("abstracts*.json"),
        *work.glob("mine?.json"),
        *(work / "second").glob("mine?.json"),
        *(work / "real").glob("j??.json"),
    ]:
        for a in getrows(p):
            ids.add(a.get("pmcid", ""))
            urls.add(("https://doi.org/" + a.get("doi", "")).casefold())
    old8 = set().union(*(grams(t) for t in old))
    registry = dict(
        pmcids=sorted(i for i in ids if i),
        dois=sorted(u for u in urls if u.startswith("https://doi.org/")),
    )
    candidates = {}
    files = {}
    for p in sorted((work / "dose/new").glob("s?.json")):
        files[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        for a in getrows(p):
            if (
                not all(
                    a.get(k)
                    for k in ["pmcid", "doi", "title", "authorString", "abstractText"]
                )
                or a["pmcid"] in ids
                or a.get("isRetracted") == "Y"
                or a.get("license") != "cc by"
            ):
                continue
            url = "https://doi.org/" + a["doi"]
            if url.casefold() in urls:
                continue
            for t in clean(a["abstractText"]):
                if key(t) in old or grams(t) & old8:
                    continue
                j = next((j for j, pat in enumerate(PAT) if pat.search(t)), None)
                if j is None:
                    continue
                candidates[(j, sha("D1-S1|" + a["pmcid"] + "|" + t))] = dict(
                    stratum=j,
                    text=t,
                    source=url,
                    authors=a["authorString"],
                    title=a["title"],
                    pmcid=a["pmcid"],
                    license="CC BY",
                    year=a.get("pubYear"),
                    split="secondary",
                )
    out = []
    sizes = Counter()
    for (j, h), r in sorted(candidates.items()):
        t = r["text"]
        url = r["source"].casefold()
        if (
            sizes[j] >= 60
            or url in urls
            or r["pmcid"] in ids
            or key(t) in old
            or grams(t) & old8
        ):
            continue
        ids.add(r["pmcid"])
        urls.add(url)
        old.add(key(t))
        old8.update(grams(t))
        sizes[j] += 1
        out.append(dict(id=len(out), **r))
    print(len(candidates), sizes)
    if len(files) != 7:
        raise ValueError("Missing input files")
    dest.write_text("".join(json.dumps(r) + "\n" for r in out))
    registry.update(
        retrieval_hashes=files,
        sample_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
        candidate_count=len(candidates),
        strata=sizes,
    )
    (D / "secondary_exclusions.json").write_text(json.dumps(registry, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
