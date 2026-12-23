"""Per-seed comparison. Exact match includes both boundaries of all mentions."""

from statistics import mean
import json
from summarize_voice import RESULTS, SEEDS, read, summarize


def repeated(rows):
    assert len(rows) == 384

    def exact(r):
        return r["pred"] == r["gold"]

    def acc(group):
        return mean(exact(r) for r in group)

    mixed = [r for r in rows if r["kind"] in ("PM", "MP")]
    assert len(mixed) == 192
    metrics = {
        k: acc([r for r in rows if r["kind"] == k])
        for k in ["P", "M", "PM", "MP", "MM", "PP"]
    }
    for group in ["novel", "landmark"]:
        metrics[group] = acc([r for r in mixed if r["group"] == group])
    metrics["mixed"] = acc(mixed)
    metrics["all_repeated"] = acc([r for r in rows if len(r["kind"]) == 2])
    metrics["single"] = acc([r for r in rows if len(r["kind"]) == 1])
    metrics["overall"] = acc(rows)
    reverse = []
    for a, b in zip(mixed[::2], mixed[1::2], strict=True):
        assert (
            a["name"] == b["name"]
            and a["frame"] + 1 == b["frame"]
            and a["kind"] == "PM"
            and b["kind"] == "MP"
        )
        reverse.append(exact(a) and exact(b))
    metrics["both_orders"] = mean(reverse)

    def person_overlap(r):
        p, q = r["spans"][r["kind"].index("P")]
        return any(i < q and j > p for i, j in r["pred"])

    metrics["human_false_positive"] = mean(person_overlap(r) for r in mixed)
    metrics["missed_peak"] = mean(r["gold"][0] not in r["pred"] for r in mixed)
    metrics["example"] = acc(rows[:2])
    return metrics


def main():
    report = {}
    for v in ["voice", "homonym"]:
        runs = {}
        for s in SEEDS:
            extra = repeated(read(f"repeated_{v}_{s}"))
            cues = read(f"cues_{v}_{s}")
            assert len(cues) == 192
            extra["cue_exact"] = mean(r["pred"] == r["gold"] for r in cues)
            extra["cue_pair"] = mean(
                all(r["pred"] == r["gold"] for r in cues[i : i + 2])
                for i in range(0, len(cues), 2)
            )
            prev = summarize(v, s)
            runs[s] = {**extra, **prev}
        report[v] = {
            "runs": runs,
            "mean": {k: mean(r[k] for r in runs.values()) for k in runs[42]},
        }
    for k in report["voice"]["mean"]:
        print(k, *[round(report[v]["mean"][k], 5) for v in report])
    for s in SEEDS:
        print(
            s,
            *[
                round(report[v]["runs"][s][k], 4)
                for k in ["mixed", "both_orders", "f1"]
                for v in report
            ],
        )
    (RESULTS / "homonym_summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
