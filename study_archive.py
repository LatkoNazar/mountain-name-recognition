from pathlib import Path
import hashlib, csv, json, zipfile, sys
from dose_report import ARMS, SEEDS, ROOT, D, save


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(target):
    env = json.loads((D / "environment.json").read_text())
    for k, v in {**env["inputs"], **env["pipeline"]}.items():
        assert sha(ROOT / k) == v, k
    events = list(map(json.loads, (D / "events.jsonl").read_text().splitlines()))
    assert len(events) == 36
    for start, r in zip(events[::2], events[1::2]):
        assert start["status"] == "start" and r["status"] == "complete"
        assert (start["tag"], start["phase"]) == (r["tag"], r["phase"])
        assert sha(ROOT / start["entry"]) == start["sha256"]
        assert start["protocol"] == sha(D / "protocol.md")
        if r["status"] == "complete":
            assert (
                sha(D / "logs" / (r["tag"] + "-" + r["phase"] + ".log"))
                == r["log_sha256"]
            )
    assert len([r for r in events if r["status"] == "complete"]) == 18
    assert len(list(csv.DictReader((D / "runs.csv").open()))) == 15
    assert len(list(csv.DictReader((D / "natural_predictions.csv").open()))) == 2970
    assert len(list(csv.DictReader((D / "secondary_predictions.csv").open()))) == 1080
    for k, v in [
        ("summary.json", "D1_sha256"),
        ("secondary_predictions.json", "predictions_sha256"),
    ]:
        assert (
            sha(D / k) == json.loads((D / "secondary_evaluation.json").read_text())[v]
        ), k
    weight = []
    for n, v in ARMS.items():
        for seed in SEEDS:
            p = (
                ROOT
                / "models"
                / ("ettin-" + v + ("" if seed == 42 else "-" + str(seed)))
                / "model.safetensors"
            )
            weight.append(
                dict(
                    dose=n,
                    seed=seed,
                    model=str(p.relative_to(ROOT)),
                    sha256=sha(p),
                    bytes=p.stat().st_size,
                )
            )
    save("weights.csv", weight)
    files = set()
    for pat in [
        "*.py",
        "requirements-encoder.txt",
        "tests/test_dose.py",
        "tests/test_homonym.py",
        "tests/test_voice.py",
        "tests/test_real_data.py",
        "data/raw/generated.txt",
        "data/processed/*.jsonl",
        "data/processed/converted_train.txt",
        "data/augmentation/*.jsonl",
        "results/*.json",
        "research/dose_v1/**/*",
        "research/final/**/*",
        "docs/*.md",
    ]:
        for p in ROOT.glob(pat):
            if (
                p.is_file()
                and p.suffix
                in {
                    ".py",
                    ".json",
                    ".jsonl",
                    ".md",
                    ".csv",
                    ".txt",
                    ".in",
                    ".log",
                    ".done",
                }
                and p.stem
                not in {
                    "app",
                    "verify_browser",
                    "export_demo",
                    "trace_ner",
                    "Coursework_Report",
                    "Code_Documentation",
                }
                and p.name.isascii()
            ):
                files.add(p)
    entries = {str(p.relative_to(ROOT)): p.read_bytes() for p in sorted(files)}
    entries["README.md"] = (
        b"# Mountain NER\n\n[Paper](research/dose_v1/paper.md) / [Reproduction and file index](research/dose_v1/README.md) / [Observations](research/dose_v1/observations.md)\n"
    )
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in entries.items():
            z.writestr(k, v)
        z.writestr(
            "SHA256SUMS",
            "".join(
                hashlib.sha256(v).hexdigest() + "  " + k + "\n"
                for k, v in entries.items()
            ),
        )
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
    print("archive files", len(entries), "bytes", target.stat().st_size)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
