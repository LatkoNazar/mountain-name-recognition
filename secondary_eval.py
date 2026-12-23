"""One supplementary comparison, locked after D1 selection. No fitting or tuning."""

import sys, json, hashlib
from datetime import datetime, timezone
import numpy as np
from dose_report import D, ARMS, SEEDS, ROOT, cluster_draws, dump, save, choose


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load():
    lock = json.loads((D / "secondary_lock.json").read_text())
    assert lock["sha256"] == digest(D / "secondary.jsonl")
    assert lock["protocol"] == digest(D / "secondary.md")
    data = [json.loads(l) for l in (D / "secondary.jsonl").read_text().splitlines()]
    assert len(data) == 180
    return data


def selection():
    d = json.loads((D / "summary.json").read_text())
    assert choose(d["arms"]) == d["candidate"]
    n = d["candidate"]
    if not n:
        n = min(
            (a for a in d["arms"] if a["dose"]),
            key=lambda a: abs(a["f1"] - d["arms"][0]["f1"]),
        )["dose"]
    return n


def evaluate():
    import torch
    from train import annotated_examples
    from encoder_demo import recognize_batch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    records = load()
    assert len(list(annotated_examples({}, records))) == len(records)
    n = selection()
    assert all((D / f"{x}-{s}.done").exists() for x in (64, 128, 256) for s in SEEDS)
    if (D / "secondary_predictions.json").exists():
        raise FileExistsError("S1 predictions already recorded. Use --summarize.")
    info = dict(
        start=datetime.now(timezone.utc).isoformat(),
        comparison=[0, n],
        D1_sha256=digest(D / "summary.json"),
        lock_sha256=digest(D / "secondary_lock.json"),
    )
    dump("secondary_evaluation.json", info)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    info["device"] = device
    preds = []
    for dose in [0, n]:
        run = []
        for s in SEEDS:
            path = (
                ROOT / "models" / ("ettin-" + ARMS[dose] + ("" if s == 42 else f"-{s}"))
            )
            model = AutoModelForTokenClassification.from_pretrained(
                path, reference_compile=False, attn_implementation="sdpa"
            ).to(device)
            tok = AutoTokenizer.from_pretrained(path, add_prefix_space=True)
            batch = recognize_batch([r["text"] for r in records], model, tok, 32)
            run.append([[[e["start"], e["end"]] for e in a] for a in batch])
            del model
        preds.append(run)
    dump("secondary_predictions.json", dict(doses=[0, n], seeds=SEEDS, pred=preds))
    info.update(
        finish=datetime.now(timezone.utc).isoformat(),
        predictions_sha256=digest(D / "secondary_predictions.json"),
    )
    dump("secondary_evaluation.json", info)


def ratios(counts):
    t, p, n = counts.transpose(3, 0, 1, 2)
    return np.stack(
        (
            t / np.maximum(t + p, 1),
            t / np.maximum(t + n, 1),
            2 * t / np.maximum(2 * t + p + n, 1),
        ),
        axis=-1,
    )


def summarize():
    records = load()
    raw = json.loads((D / "secondary_predictions.json").read_text())
    assert raw["doses"] == [0, selection()] and raw["seeds"] == list(SEEDS)
    table = []
    scores = np.zeros((180, 2, 3, 3), dtype=int)
    for j, arm in enumerate(raw["pred"]):
        for k, vals in enumerate(arm):
            for i, (r, spans) in enumerate(zip(records, vals, strict=True)):
                a = {(e["start"], e["end"]) for e in r["entities"]}
                b = set(map(tuple, spans))
                t, p, n = len(a & b), len(b - a), len(a - b)
                scores[i, j, k] = [t, p, n]
                fmt = lambda z: " | ".join(
                    f"{r['text'][x:y]} [{x},{y})" for x, y in sorted(z)
                )
                table.append(
                    dict(
                        dose=raw["doses"][j],
                        seed=SEEDS[k],
                        id=i,
                        stratum=r["stratum"],
                        flag=r["flag"],
                        tp=t,
                        fp=p,
                        fn=n,
                        exact=int(a == b),
                        gold=fmt(a),
                        prediction=fmt(b),
                        text=r["text"],
                        source=r["source"],
                    )
                )
    save("secondary_predictions.csv", table)
    report = {}
    rng = np.random.default_rng(41651)
    for sample in ["all", "unflagged", "stratum0", "stratum1", "stratum2"]:
        idx = [
            i
            for i, r in enumerate(records)
            if (
                sample == "all"
                or (sample == "unflagged" and not r["flag"])
                or sample == "stratum" + str(r["stratum"])
            )
        ]
        x = scores[idx]
        counts = x.sum(axis=0)
        vals = ratios(counts[None])[0]
        obj = dict(
            n=len(idx),
            mentions=int(counts[0, 0, [0, 2]].sum()),
            negative=sum(not records[i]["entities"] for i in idx),
            arms=[],
        )
        for j, dose in enumerate(raw["doses"]):
            obj["arms"].append(
                dict(
                    dose=dose,
                    precision=float(vals[j, :, 0].mean()),
                    recall=float(vals[j, :, 1].mean()),
                    f1=float(vals[j, :, 2].mean()),
                    sd=float(vals[j, :, 2].std(ddof=1)),
                    seeds=vals[j, :, 2].tolist(),
                    tp_fp_fn=counts[j].tolist(),
                    alarms=[
                        sum(
                            not records[i]["entities"] and bool(scores[i, j, k, 1])
                            for i in idx
                        )
                        for k in range(3)
                    ],
                )
            )
        obj["delta_pp"] = float((vals[1, :, 2] - vals[0, :, 2]).mean() * 100)
        if sample in ["all", "unflagged"]:
            sizes = [sum(records[i]["stratum"] == g for i in idx) for g in range(3)]
            B = 10000
            w = cluster_draws(rng, sizes, B)
            scores_b = ratios((w @ x.reshape(len(idx), -1)).reshape(B, 2, 3, 3))[
                :, :, :, 2
            ].mean(axis=2)
            obj["ci_pp"] = np.quantile(
                100 * (scores_b[:, 1] - scores_b[:, 0]), [0.025, 0.975]
            ).tolist()
        report[sample] = obj
        print(
            sample,
            obj["n"],
            obj["mentions"],
            [round(a["f1"], 4) for a in obj["arms"]],
            obj.get("ci_pp", ""),
        )
    dump("secondary_summary.json", report)


if __name__ == "__main__":
    if "--summarize" not in sys.argv:
        evaluate()
    summarize()
