"""Render a text-only research report from the measured results."""

from pathlib import Path
import sys, csv, json, re
from statistics import mean

D = Path(__file__).resolve().parent / "research/dose_v1"


def get(k):
    return json.loads((D / (k + ".json")).read_text())


def csvdata(k):
    return list(csv.DictReader((D / (k + ".csv")).open()))


def table(header, rows):
    body = [header.split("|"), ["---"] + ["---:"] * header.count("|")] + rows
    assert all(len(a) == len(body[0]) for a in body)
    return "\n".join(
        "| " + " | ".join(str(v).replace("|", "/") for v in r) + " |" for r in body
    )


def pc(x):
    return f"{float(x) * 100:.2f}"


def signed(x):
    return f"{x:+.2f}"


def interval(v):
    return "[" + ", ".join(signed(x) for x in v) + "]"


def ci(a, k):
    return interval([a[k + "_lo_pp"], a[k + "_hi_pp"]]) if a["dose"] else "ref."


def main():
    d = get("summary")
    supp = get("secondary_summary")
    A = d["arms"]
    R = d["runs"]
    n = d["candidate"]
    best = next(a for a in A if a["dose"] == n)
    other = supp["all"]["arms"][1]["dose"]
    assert n in [0, other]
    history = csvdata("history")
    cov = csvdata("coverage")
    vals = {}
    vals["history"] = table(
        "Stage|Sentences|Steps|Article F1|Travel F1|Pooled F1",
        [
            [
                stage,
                a["train"],
                a["steps"],
                *[pc(a[k]) for k in ["articles", "travel", "pooled"]],
            ]
            for stage, a in zip(
                [
                    "First mining pass",
                    "Second mining pass",
                    "Role pairs",
                    "Scientific sentences",
                    "Voice baseline",
                    "448 replacements",
                ],
                history[-6:],
            )
        ],
    )
    vals["coverage"] = (
        table(
            "Training-label exposure|Mentions|Role pairs R|Scientific R|Voice R|448 R",
            [
                [label, g[0]["mentions"], *[pc(r["recall"]) for r in g]]
                for label, g in zip(
                    ["Already labeled", "First labeled in the 5,000", "Still absent"],
                    [cov[:4], cov[4:8], cov[8:]],
                )
            ],
        )
        + "\n\nR denotes exact mention recall in percent."
    )
    vals["exposure"] = (
        table(
            "Replacements|Distinct spellings¹|Share of exposures|Epoch 1 B|Epoch 1 I|All-O sentences in epoch 1",
            [
                [
                    r["dose"],
                    int(r["dose"]) // 8,
                    f"{int(r['dose']) / 200:.2f}%",
                    r["B"],
                    r["I"],
                    r["neg"],
                ]
                for r in csvdata("epoch_inputs")
                if r["epoch"] == "1"
            ],
        )
        + "\n\n¹ Distinct spellings used for the repeated-name intervention. Some may occur in other training contexts."
    )
    vals["main"] = table(
        "Dose|F1 ± SD|Δ F1|95% interval|Mixed ± SD|Δ mixed|95% interval",
        [
            [
                a["dose"],
                pc(a["f1"]) + " ± " + pc(a["f1_sd"]),
                signed(a["f1_delta_pp"]),
                ci(a, "f1"),
                pc(a["mixed"]) + " ± " + pc(a["mixed_sd"]),
                signed(a["mixed_delta_pp"]),
                ci(a, "mixed"),
            ]
            for a in A
        ],
    )
    vals["seeds"] = table(
        "Dose|F1 at 42|F1 at 17|F1 at 73|Mixed at 42|Mixed at 17|Mixed at 73",
        [
            [
                a["dose"],
                *[
                    pc(r[k])
                    for k in ["f1", "mixed"]
                    for r in R
                    if r["dose"] == a["dose"]
                ],
            ]
            for a in A
        ],
    )
    vals["errors"] = table(
        "Dose|Both orders|Invented names|Person hit ↓|Peak miss ↓|Person twice|Mountain twice|Cue pairs",
        [
            [
                a["dose"],
                *[
                    pc(a[k])
                    for k in [
                        "both_orders",
                        "novel",
                        "human_false_positive",
                        "missed_peak",
                        "PP",
                        "MM",
                        "cue_pair",
                    ]
                ],
            ]
            for a in A
        ],
    )
    vals["losses"] = table(
        "Dose|Seed|Epoch 1|Epoch 2|Epoch 3|Epoch 4|Seconds",
        [
            [
                r["dose"],
                r["seed"],
                *[f"{r['loss_' + str(i)]:.6f}" for i in range(1, 5)],
                f"{r['train_seconds']:.1f}",
            ]
            for r in R
        ],
    )
    vals["abstract"] = (
        f"The selection rule retained {n} replacements, with {pc(best['mixed'])}% mixed accuracy and {pc(best['f1'])}% natural F1."
        if n
        else "No nonzero condition preserved mean natural F1 within the specified one-point tolerance."
    )
    vals["decision"] = (
        (
            "The development rule selected **" + str(n) + " replacements**. "
            if n
            else "The rule retained the **baseline**. "
        )
        + f"The eligibility floor was {pc(A[0]['f1'] - 0.01)}% natural F1. The highest mean mixed-role accuracy was {pc(max(a['mixed'] for a in A))}%. The following seed-level results show how sensitive that comparison was to initialization and batch order."
    )
    vals["interpret"] = (
        f"At 256 replacements, mixed-role accuracy reached {pc(A[3]['mixed'])}%. The person hit rate was {pc(A[3]['human_false_positive'])}%, compared with {pc(A[0]['human_false_positive'])}% at baseline. The peak miss rate fell from {pc(A[0]['missed_peak'])}% to {pc(A[3]['missed_peak'])}%. Scoring the two error types together would conceal that difference. At 448 replacements the gain on cue pairs was {100 * (A[-1]['cue_pair'] - A[0]['cue_pair']):.2f} points, much smaller than the improvement on the order-reversal pairs."
    )
    natural = csvdata("natural_predictions")
    byid = {(int(r["dose"]), r["seed"], r["split"], r["index"]): r for r in natural}
    diffs = []
    for r in natural:
        if int(r["dose"]) != other:
            continue
        a = byid[0, r["seed"], r["split"], r["index"]]
        if a["exact"] != r["exact"]:
            diffs.append((a, r))
    good = [(a, r) for a, r in diffs if r["exact"] == "1"]
    bad = [(a, r) for a, r in diffs if r["exact"] == "0"]

    def example(x):
        a, r = x
        return [
            r["seed"],
            f"[{r['split']} {r['index']}]({r['source']})",
            r["gold"] or "∅",
            a["prediction"] or "∅",
            r["prediction"] or "∅",
        ]

    examples = [example(z) for p in [good, bad] for z in p[:2]]
    vals["examples"] = (
        f"Across the three seeds and 198 natural sentences, the {other}-replacement model corrected {len(good)} previously incorrect sentence predictions and broke {len(bad)} previously exact ones. These are repeated measurements of the same sentences. The table shows the first two changes in each direction in stored order. Offsets are character intervals and ∅ means no span.\n\n"
        + table(f"Seed|Source and row|Reference|Baseline|Dose {other}", examples)
    )
    vals["secondary"] = (
        table(
            "Sample|N|Mentions|Baseline F1|Dose "
            + str(other)
            + " F1|Δ F1|95% interval",
            [
                [
                    label,
                    r["n"],
                    r["mentions"],
                    *[pc(a["f1"]) for a in r["arms"]],
                    signed(r["delta_pp"]),
                    interval(r["ci_pp"]) if "ci_pp" in r else "—",
                ]
                for label, r in zip(
                    [
                        "All papers",
                        "Unflagged",
                        "Feature cues",
                        "Named features",
                        "Terrain vocabulary",
                    ],
                    supp.values(),
                )
            ],
        )
        + "\n\n"
        + table(
            "Dose|Precision|Recall|F1 at 42|F1 at 17|F1 at 73|Mean F1",
            [
                [
                    a["dose"],
                    pc(a["precision"]),
                    pc(a["recall"]),
                    *[pc(x) for x in a["seeds"]],
                    pc(a["f1"]),
                ]
                for a in supp["all"]["arms"]
            ],
        )
    )
    vals["secondary_comment"] = (
        (
            "The D1 candidate was compared only with the baseline. "
            if n
            else "Since zero won the development comparison, the closest nonzero arm by mean natural F1 was evaluated as a secondary check only. "
        )
        + f"The paired change was {signed(supp['all']['delta_pp'])} points on all papers and {signed(supp['unflagged']['delta_pp'])} after omitting flagged cases. Intervals use 10,000 resamples of papers within strata. Only {supp['stratum2']['mentions']} reference mention occurs in the terrain stratum, so its F1 is particularly unstable."
    )
    release = json.loads((D.parent / "final/development.json").read_text())
    scores = [f"{100*r['f1']:.2f}" for r in release]
    rows = []
    for i, name in enumerate(["V", "R", "H", "R + V", "V + H", "R + V + H"]):
        singles = scores[3*i:3*i+3] if i < 3 else ["—"]*3
        rows.append([name, *singles, *scores[9+2*i:11+2*i]])
    vals["release_table"] = table("Group|42 F1|17 F1|73 F1|Mean logits F1|Mean weights F1", rows)
    t = (D / "paper.md.in").read_text()
    for k, x in vals.items():
        t = t.replace("{{" + k + "}}", x)
    assert "{{" not in t
    (D / "paper.md").write_text(t)


if __name__ == "__main__":
    main()
