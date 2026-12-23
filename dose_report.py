"""D1 analysis from immutable prediction files. No checkpoint required."""

import csv, json, re, sys, hashlib
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean, stdev
import numpy as np
from summarize_voice import read, summarize, RESULTS, SEEDS, ROOT
from summarize_homonym import repeated

D = ROOT / "research/dose_v1"
ARMS = {0: "voice", 64: "dose64", 128: "dose128", 256: "dose256", 448: "homonym"}


def filename(v, s):
    return "ettin_" + v.replace("-", "_") + ("" if s == 42 else f"_{s}")


def rows(p):
    return [json.loads(l) for l in (ROOT / p).read_text().splitlines()]


def save(file, items):
    with (D / file).open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in items for k in r))
        )
        w.writeheader()
        w.writerows(items)


def dump(file, data):
    (D / file).write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )


def sem(t):
    return " ".join(re.findall(r"\w+|[^\w\s]", t)).casefold()


def folds():
    return {
        k: [
            r for r in rows("data/processed/" + file + ".jsonl") if r["split"] == "test"
        ]
        for k, file in [("articles", "articles"), ("travel", "travel_test")]
    }


def score_natural(v, s, data, known):
    report = read(f"{v}-{s}")
    detail = []
    for split, fold in data.items():
        for idx, (r, pred) in enumerate(
            zip(fold, report["predictions"][split], strict=True)
        ):
            t = r["text"]
            tokens = list(re.finditer(r"\w+|[^\w\s]", t))
            gold = {(e["start"], e["end"]) for e in r["entities"]}
            pp = {(tokens[i].start(), tokens[j - 1].end()) for i, j in pred}
            missed = gold - pp
            partial = sum(any(i < d and j > c for i, j in pp) for c, d in missed)
            seen = {e for e in gold if sem(t[slice(*e)]) in known}
            fmt = lambda vals: " | ".join(
                f"{t[i:j]} [{i},{j})" for i, j in sorted(vals)
            )
            detail.append(
                dict(
                    split=split,
                    index=idx,
                    tp=len(gold & pp),
                    fp=len(pp - gold),
                    fn=len(missed),
                    partial=partial,
                    alarm=int(not gold and bool(pp)),
                    known=len(seen),
                    known_hit=len(seen & pp),
                    new=len(gold - seen),
                    new_hit=len((gold - seen) & pp),
                    exact=int(gold == pp),
                    text=t,
                    source=r["source"],
                    gold=fmt(gold),
                    prediction=fmt(pp),
                    missed=fmt(missed),
                    extra=fmt(pp - gold),
                )
            )
    for part in ["articles", "travel", "pooled"]:
        subset = [r for r in detail if part in ("pooled", r["split"])]
        for k in ["tp", "fp", "fn", "partial", "alarm"]:
            assert sum(r[k] for r in subset) == report["stats"][part][k], (
                part,
                v,
                s,
                k,
            )
    extra = {
        k: sum(r[k] for r in detail)
        for k in ("known", "known_hit", "new", "new_hit", "exact")
    }
    assert (extra["known"], extra["new"]) == (42, 24)
    extra.update(
        known_recall=extra["known_hit"] / extra["known"],
        new_recall=extra["new_hit"] / extra["new"],
    )
    return detail, extra


def epoch_times(n, s):
    p = D / f"logs/{n}-{s}-fit.log"
    if not p.exists():
        return [""] * 4
    vals = [
        float(m[1])
        for m in re.finditer(r"^[1-4] [0-9.eE+-]+ ([0-9.]+)$", p.read_text(), re.M)
    ]
    assert len(vals) == 4
    return [x - y for x, y in zip(vals, [0] + vals)]


def fitinfo(v, s):
    obj = read(filename(v, s))
    assert obj.get("seed", 42) == s
    assert obj["revision"] == "ac19ae4bc51093b31c475665ac872a936d056cc2"
    return obj


def cluster_draws(rng, sizes, b):
    return np.concatenate(
        [rng.multinomial(n, np.full(n, 1 / n), size=b) for n in sizes], axis=1
    ).astype(float)


def bootstrap(nat, mix, B=10000):
    # order: arm, training seed, sentence, TP/FP/FN. One common draw per replicate.
    rng = np.random.default_rng(41651)
    W = cluster_draws(rng, [136, 62], B)
    V = cluster_draws(rng, [8, 16], B)
    counts = (W @ nat.transpose(2, 0, 1, 3).reshape(198, -1)).reshape(B, len(nat), 3, 3)
    t, p, n = counts.transpose(3, 0, 1, 2)
    assert np.all(t * 2 + p + n > 0)
    natural = (2 * t / (2 * t + p + n)).mean(axis=2)
    mixed = V @ mix.reshape(len(nat), 3, 24, 8).mean(axis=(1, 3)).T / 24
    return {
        key: np.quantile((x - x[:, [0]]) * 100, [0.025, 0.975], axis=0).T.tolist()
        for key, x in [("f1", natural), ("mixed", mixed)]
    }


def choose(agg):
    best = agg[0]["f1"]
    return max(
        (a for a in agg if a["f1"] >= best - 0.01),
        key=lambda a: (a["mixed"], -a["dose"]),
    )["dose"]


def compile_results(partial=False):
    known = set(json.loads((D / "seen_labels.json").read_text()))
    data = folds()
    runs = []
    records = []
    epochs = []
    analysis = {}
    synthetic = []
    raw = {}
    baseline_cases = read("repeated_voice_42")
    controls = read("cues_voice_42")
    strip = lambda r: {k: v for k, v in r.items() if k != "pred"}
    for n, v in ARMS.items():
        for s in SEEDS:
            if n in (64, 128, 256) and not (D / f"{n}-{s}.done").exists():
                if partial:
                    continue
                raise ValueError(f"Missing {n}-{s}")
            rowid = dict(dose=n, seed=s)
            f = fitinfo(v, s)
            assert (
                f["steps"],
                f["train"],
                f["batch"],
                f["epochs"],
                f["parameters"],
            ) == (1252, 10000, 32, 4, 68408835)
            if n in (64, 128, 256):
                assert f["dose"] == n
            detail, extra = score_natural(v, s, data, known)
            records.extend({**rowid, **r} for r in detail)
            rep = read(f"repeated_{v}_{s}")
            cues = read(f"cues_{v}_{s}")
            assert list(map(strip, rep)) == list(map(strip, baseline_cases))
            assert list(map(strip, cues)) == list(map(strip, controls))
            matched = [r for r in rep if r["kind"] in ("PM", "MP")]
            assert (
                len(matched) == 192
                and [r["group"] for r in matched] == ["landmark"] * 64 + ["novel"] * 128
            )
            assert list(Counter(r["name"] for r in matched).values()) == [8] * 24
            raw[n, s] = (
                [[r["tp"], r["fp"], r["fn"]] for r in detail],
                [r["gold"] == r["pred"] for r in matched],
            )
            metrics = {**summarize(v, s), **extra, **repeated(rep)}
            metrics.update(
                cue_exact=mean(r["gold"] == r["pred"] for r in cues),
                cue_pair=mean(
                    all(x["gold"] == x["pred"] for x in cues[i : i + 2])
                    for i in range(0, len(cues), 2)
                ),
            )
            for k in ["tp", "fp", "fn"]:
                assert f["articles"][k] == read(f"{v}-{s}")["stats"]["articles"][k]
            for test, cases in [("repeated", rep), ("cues", cues)]:
                for ix, r in enumerate(cases):
                    synthetic.append(
                        dict(
                            **rowid,
                            test=test,
                            idx=ix,
                            frame=r["frame"],
                            kind=r["kind"],
                            name=r["name"],
                            exact=int(r["gold"] == r["pred"]),
                            text=r["text"],
                            gold=json.dumps(r["gold"]),
                            prediction=json.dumps(r["pred"]),
                        )
                    )
            runs.append(
                dict(
                    **rowid,
                    version=v,
                    origin="reused" if n in (0, 448) else "new",
                    **metrics,
                    train_seconds=f["seconds"],
                    peak_MiB=f["peak_allocated_MiB"],
                    **{f"loss_{j}": x for j, x in enumerate(f["loss"], 1)},
                )
            )
            for ep, (loss, secs) in enumerate(
                zip(f["loss"], epoch_times(n, s), strict=True), 1
            ):
                epochs.append(
                    dict(
                        **rowid,
                        epoch=ep,
                        steps_end=313 * ep,
                        mean_batch_train_loss=loss,
                        seconds=secs,
                    )
                )
    save("runs.csv", runs)
    save("epochs.csv", epochs)
    save("natural_predictions.csv", records)
    save("controlled_predictions.csv", synthetic)
    print("Complete", len(runs), flush=True)
    if partial:
        return
    nat, mix = [
        np.array([[raw[n, s][i] for s in SEEDS] for n in ARMS]) for i in range(2)
    ]
    ci = bootstrap(nat, mix)
    agg = []
    diffs = []
    exclude = ["dose", "seed", "version", "origin"]
    for i, n in enumerate(ARMS):
        part = [r for r in runs if r["dose"] == n]
        row = {"dose": n}
        for k in part[0]:
            if k in exclude:
                continue
            a = [r[k] for r in part]
            row[k] = mean(a)
            row[k + "_sd"] = stdev(a)
            if k in ("mixed", "f1"):
                assert np.isclose(
                    row[k],
                    mix[i].mean()
                    if k == "mixed"
                    else np.mean(
                        [2 * t / (2 * t + p + fn) for t, p, fn in nat[i].sum(axis=1)]
                    ),
                )
                diff = [100 * (r[k] - b[k]) for r, b in zip(part, runs[:3])]
                row[k + "_delta_pp"] = mean(diff)
                row[k + "_lo_pp"], row[k + "_hi_pp"] = ci[k][i]
                diffs.append(
                    dict(
                        dose=n,
                        measure=k,
                        delta_pp=mean(diff),
                        seed_sd_pp=stdev(diff),
                        low_pp=ci[k][i][0],
                        high_pp=ci[k][i][1],
                        **{f"seed_{s}_pp": d for s, d in zip(SEEDS, diff)},
                    )
                )
        agg.append(row)
    save("averages.csv", agg)
    save("paired.csv", diffs)
    selected = choose(agg)
    dump("summary.json", dict(candidate=selected, arms=agg, runs=runs))
    print("Selected", selected)
    for r in agg:
        print(
            r["dose"],
            *[
                round(r[k] * 100, 2)
                for k in [
                    "f1",
                    "mixed",
                    "both_orders",
                    "known_recall",
                    "new_recall",
                    "cue_pair",
                ]
            ],
        )


if __name__ == "__main__":
    compile_results("--partial" in sys.argv)
