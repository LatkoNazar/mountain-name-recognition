"""Collect candidate CC BY abstracts for S1 into a separate scratch folder."""

from pathlib import Path
import json, sys, subprocess, time

queries = [
    ("mountain range|mountains|mountain", 1990, 2013),
    (
        "Himalaya|Himalayas|Andes|Alps|Rockies|Cordillera|Carpathians|Pyrenees",
        1990,
        2016,
    ),
    ("mount|mountains|mountain range|Mt.|volcano", 2014, 2017),
    ("Himalayan|Andean|glacier|alpine|national park|mountainous", 2013, 2017),
    ("mount|volcano|stratovolcano|summit", 2018, 2020),
    ("mountains|mountain range|alpine zone|trekking|glaciers", 2019, 2021),
    (
        "Alps|Andes|Himalayas|Himalaya|Tibet|Hindu Kush|Cascade Range|Rocky Mountains|Sierra Nevada|Appalachians|Western Ghats|Dolomites|Pyrenees",
        2017,
        2020,
    ),
]


def main(root):
    for i, (terms, y, z) in enumerate(queries):
        p = root / f"s{i}.json"
        if p.exists():
            continue
        q = (
            "("
            + " OR ".join('TITLE_ABS:"' + x + '"' for x in terms.split("|"))
            + f') AND LICENSE:"cc by" AND HAS_ABSTRACT:Y AND LANG:eng AND FIRST_PDATE:[{y}-01-01 TO {z}-12-31] AND IN_PMC:Y'
        )
        cmd = [
            "curl",
            "-fsSLG",
            "--retry",
            "2",
            "--max-time",
            "45",
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            "--data-urlencode",
            "query=" + q,
            "-d",
            "format=json&resultType=core&pageSize=1000",
        ]
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode:
            print(i, r.stderr[:120])
            continue
        print(i, json.loads(r.stdout)["hitCount"])
        p.write_bytes(r.stdout)
        time.sleep(1)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
