"""Rebuild early experiments from saved reports. Never invent absent runs."""

from dose_report import read, save, fitinfo, SEEDS, D, RESULTS, ROOT
from statistics import mean, stdev
import json


def pool(x):
    if "travel" not in x:
        return None
    t, p, n = [sum(x[f][m] for f in ["articles", "travel"]) for m in ["tp", "fp", "fn"]]
    return 2 * t / (2 * t + p + n)


def history():
    items = []
    for p, stage in [
        ("", "CRF"),
        ("augmented_", "CRF + synthetic"),
        ("natural_", "CRF + pilot"),
    ]:
        original = read(p + "metrics")
        pilot = read("natural_holdout")[p + "mountain.crfsuite"]
        items.append(
            dict(
                variant=stage,
                train=original["train"],
                original=original["f1"],
                pilot=pilot["f1"],
                record=p + "metrics.json",
                seed_status="unrecorded",
            )
        )

    def add(stage, v, s, stats, ref):
        f = fitinfo(v, s)
        items.append(
            dict(
                variant=stage,
                train=f["train"],
                steps=f["steps"],
                seed=s,
                seed_status="logged"
                if "seed" in f
                else "inferred from named baseline and experiment docs",
                original=f["original"]["f1"],
                pilot=f["natural"]["f1"],
                articles=stats["articles"]["f1"],
                travel=stats.get("travel", {}).get("f1"),
                pooled=pool(stats),
                record=ref,
                train_seconds=f["seconds"],
                peak_MiB=f["peak_allocated_MiB"],
                **{f"loss_{i + 1}": x for i, x in enumerate(f["loss"])},
            )
        )

    comp = read("article_comparison")
    for stage, v, k in [
        ("Ettin + synthetic", "", "ettin-bio"),
        ("Positive articles", "positives", "ettin-positives"),
    ]:
        obj = read("ettin" + ("_" + v if v else ""))
        items.append(
            dict(
                variant=stage,
                train=obj["train"],
                steps=obj["steps"],
                seed=42,
                seed_status="inferred from experiment docs",
                original=obj["original"]["f1"],
                pilot=obj["natural"]["f1"],
                articles=comp[k]["articles"]["f1"],
                record="article_comparison.json",
                train_seconds=obj["seconds"],
                peak_MiB=obj["peak_allocated_MiB"],
                **{f"loss_{i + 1}": x for i, x in enumerate(obj["loss"])},
            )
        )
    old = read("mining")
    for k in ["articles", "mined-pos", "mined-neg"]:
        add(k, k, 42, old[k], "mining.json")
    for k in ["mined-both", "round2", "roles", "real", "voice", "homonym"]:
        for s in SEEDS:
            stats = read(f"{k}-{s}")["stats"]
            assert abs(pool(stats) - stats["pooled"]["f1"]) < 1e-10
            add(k, k, s, stats, f"{k}-{s}.json")
    save("history_runs.csv", items)
    stages = []
    for stage in dict.fromkeys(r["variant"] for r in items):
        a = [r for r in items if r["variant"] == stage]
        row = dict(
            variant=stage, runs=len(a), train=a[0]["train"], steps=a[0].get("steps")
        )
        for metric in ["original", "pilot", "articles", "travel", "pooled"]:
            if a[0].get(metric) != None:
                vals = [r[metric] for r in a]
                row[metric] = mean(vals)
                if len(vals) > 1:
                    row[metric + "_sd"] = stdev(vals)
        stages.append(row)
    save("history.csv", stages)
    # Explicit check for alternative URLs resolving to a common revision.
    allrows = [
        (path.stem, json.loads(t))
        for path in (ROOT / "data/processed").glob("*.jsonl")
        for t in path.read_text().splitlines()
        if '"revision"' in t
    ]

    def rev(r):
        return (r["source"].split("/")[2], str(r["revision"]).split("oldid=")[-1])

    collisions = [
        dict(
            test=ft,
            test_url=t["source"],
            train=fr,
            train_url=r["source"],
            revision=t["revision"],
        )
        for ft, t in allrows
        if t.get("split") == "test"
        for fr, r in allrows
        if r.get("split") == "train" and rev(r) == rev(t)
    ]
    assert not any(r["test"] in ("travel_test", "articles") for r in collisions)
    (D / "redirects.json").write_text(json.dumps(collisions, indent=2))


if __name__ == "__main__":
    history()
