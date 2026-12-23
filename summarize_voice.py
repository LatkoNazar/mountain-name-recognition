"""Summaries use the three paired training seeds as the replication unit."""

from statistics import mean
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SEEDS = (42, 17, 73)


def read(name):
    return json.loads((RESULTS / (name + ".json")).read_text())


def summarize(v, s):
    stats = read(f"{v}-{s}")["stats"]
    metrics = {
        k: stats["pooled"][k]
        for k in ("precision", "recall", "f1", "alarm", "tp", "fp", "fn", "partial")
    }
    metrics.update({k: stats[k]["f1"] for k in ("articles", "travel", "original")})
    people = read(f"person_{v}_{s}")["rows"]
    scored = [r for r in people if r["gold"] is not None]
    metrics["people"] = mean(r["pred"] == r["gold"] for r in scored)
    a = read(f"syntax_{v}_{s}")
    # Diagnostic after inspection: count rows with any predicted span on the human actor.
    errors = []
    for row in a:
        if row["kind"] != "tricky":
            continue
        person = ("Dr. Everest", "Ada Baker", "Prof. Fuji", "George Townsend")[
            row["frame"] % 4
        ]
        start = row["text"].index(person)
        stop = start + len(person)
        assert not any(i < stop and j > start for i, j in row["gold"])
        errors.append(any(i < stop and j > start for i, j in row["pred"]))
    assert len(errors) == 56
    metrics["actor_fp_rate"] = mean(errors)
    assert len(a) == 168 and len(scored) == 108
    for label, part in [
        ("challenge", a),
        ("neg", [r for r in a if not r["gold"]]),
        ("pos", [r for r in a if r["gold"]]),
    ] + [
        (name, [r for r in a if name in (r["voice"], r["kind"])])
        for name in ["passive", "active", "generic", "person", "tricky"]
    ]:
        metrics[label] = mean(r["gold"] == r["pred"] for r in part)
    # A pair passes only when both predictions have every gold span and no extras.
    metrics["pair"] = mean(
        all(r["gold"] == r["pred"] for r in a[i : i + 2]) for i in range(0, len(a), 2)
    )
    metrics["all_six"] = mean(
        all(r["gold"] == r["pred"] for r in a[i : i + 6]) for i in range(0, len(a), 6)
    )
    return metrics


def main():
    report = {}
    for v in ("real", "voice"):
        runs = {s: summarize(v, s) for s in SEEDS}
        report[v] = dict(
            runs=runs, mean={k: mean(row[k] for row in runs.values()) for k in runs[42]}
        )
    for k in report["real"]["mean"]:
        print(k, *[round(report[v]["mean"][k], 4) for v in report])
    for s in SEEDS:
        a, b = [report[v]["runs"][s] for v in report]
        print(s, *[round(r[k], 4) for k in ["f1", "challenge", "pair"] for r in (a, b)])
    (RESULTS / "voice_summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
