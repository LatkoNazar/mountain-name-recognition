"""Run from project root. Preserve existing results and fail closed on partial fits."""

import os, sys, json, hashlib, subprocess, time
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
HERE = ROOT / "research/dose_v1"


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def event(**kw):
    with (HERE / "events.jsonl").open("a") as f:
        print(json.dumps(dict(time=utc(), **kw)), file=f)


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else "jhu-clsp/ettin-encoder-68m"
    (HERE / "logs").mkdir(exist_ok=True, parents=True)
    for n, s in [
        (64, 42),
        (128, 17),
        (256, 73),
        (128, 42),
        (256, 17),
        (64, 73),
        (256, 42),
        (64, 17),
        (128, 73),
    ]:
        suffix = "" if s == 42 else f"_{s}"
        name = f"dose{n}"
        fit = ROOT / f"results/ettin_{name}{suffix}.json"
        path = ROOT / "models" / ("ettin-" + name + suffix.replace("_", "-"))
        tag = f"{n}-{s}"
        for phase, cmd in [
            (
                "fit",
                [
                    "train_encoder.py",
                    "--source",
                    source,
                    "--seed",
                    str(s),
                    "--dose",
                    str(n),
                ],
            ),
            ("eval", ["dose_eval.py", name, str(s)]),
        ]:
            log = HERE / "logs" / f"{tag}-{phase}.log"
            if phase == "fit" and fit.exists() and (path / "config.json").exists():
                continue
            if phase == "eval" and (HERE / f"{tag}.done").exists():
                continue
            if phase == "fit" and (fit.exists() or path.exists()):
                raise RuntimeError("Partial run " + tag)
            start = time.monotonic()
            event(
                tag=tag,
                phase=phase,
                status="start",
                entry=cmd[0],
                sha256=sha(ROOT / cmd[0]),
                protocol=sha(HERE / "protocol.md"),
            )
            with log.open("a") as f:
                print(utc(), tag, phase, file=f, flush=True)
                proc = subprocess.run(
                    [sys.executable, "-u", *cmd],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    cwd=ROOT,
                )
            event(
                tag=tag,
                phase=phase,
                status="failed" if proc.returncode else "complete",
                exit=proc.returncode,
                seconds=time.monotonic() - start,
                log_sha256=sha(log),
            )
            if proc.returncode:
                raise RuntimeError(str(log))
            if phase == "eval":
                (HERE / f"{tag}.done").write_text(utc())


if __name__ == "__main__":
    main()
