"""Reconstruct actual training mixtures, including substitutions, for D1."""

from pathlib import Path
import sys, platform, subprocess, json, csv, re, hashlib, importlib.metadata
from collections import Counter
from datetime import datetime, timezone
import torch
from train_encoder import ROOT, article_rows, mined_rows, REV, SOURCE
from train import (
    corpus,
    partition,
    extra_training,
    names,
    annotated_examples,
    spans,
    TOKEN,
)
from real_data import real_rows
from round_two import read, extension, key
from role_pairs import pairs
from voice_data import substitutions
from homonym_data import rotate, generate
from dose_plan import DOSES, selected, name_order, subset

D = ROOT / "research/dose_v1"


def write(n, x):
    (D / n).write_text(json.dumps(x, indent=2, ensure_ascii=False) + "\n")


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def hash_list(paths):
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths) if p.is_file()}


def tokens(row):
    return " ".join(row[0]).casefold()


def csvout(n, rows):
    with open(D / n, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def inventory(source):
    env = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        python=sys.version,
        platform=platform.platform(),
        device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        pytorch_cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        libs={
            x: importlib.metadata.version(x)
            for x in (
                "numpy",
                "torch",
                "transformers",
                "python-crfsuite",
                "tokenizers",
                "safetensors",
                "huggingface-hub",
                "scipy",
            )
        },
        base=SOURCE,
        revision=REV,
        local_files={f.name: sha(f) for f in source.iterdir() if f.is_file()},
    )
    env["gpu_driver"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).strip()
    env["git_head"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    env["working_tree"] = "uncommitted code included; refer to file hashes"
    env["inputs"] = hash_list(
        [
            ROOT / "data/raw/generated.txt",
            ROOT / "data/processed/converted_train.txt",
            *(ROOT / "data/processed").glob("*.jsonl"),
            *(ROOT / "data/augmentation").glob("*.jsonl"),
            ROOT / "results/people_probe.json",
            D / "protocol.md",
        ]
    )
    env["pipeline"] = hash_list(
        [
            ROOT / p
            for p in [
                "train_encoder.py",
                "train.py",
                "inference.py",
                "run_doses.py",
                "dose_eval.py",
                "dose_plan.py",
                "evaluate_cues.py",
                "evaluate_homonym.py",
                "evaluate_voice.py",
                "evaluate_round2.py",
                "evaluate_roles.py",
                "evaluate_mining.py",
                "evaluate_articles.py",
                "evaluate_natural.py",
                "encoder_demo.py",
                "homonym_data.py",
                "voice_data.py",
                "real_data.py",
                "round_two.py",
                "role_pairs.py",
            ]
        ]
    )
    write("environment.json", env)


def assemble():
    data, _ = corpus()
    base = [v for k, v in data.items() if partition(k) == "train"]
    tr = base + list(extra_training(data))
    tr += article_rows(data, tr)["train"]
    tr += list(mined_rows(data, "both"))
    tr += list(extension(data, tr))
    tr += list(pairs(data, tr))
    assert len(tr) == 5000
    tr += list(real_rows())
    assert len(tr) == 10000
    return tr


def audit():
    tr = assemble()
    groups = substitutions(tr)
    full = rotate(tr)
    assert set(groups).isdisjoint(full)
    paths = [
        "articles",
        "mined",
        "hard2",
        "rare_train",
        "role_pairs",
        "real5000",
        "extra_train",
    ]
    sources = [r for f in paths for r in read(f) if r.get("split", "train") == "train"]
    held = [
        r for f in ["articles", "travel_test"] for r in read(f) if r["split"] == "test"
    ]
    assert len(held) == 198

    def ids(rows, k):
        return {str(r[k]).casefold() for r in rows if r.get(k)}

    overlap = {
        k: sorted(ids(sources, k) & ids(held, k))
        for k in ("source", "pmcid", "revision")
    }
    heldkeys = {key(r["text"]) for r in held}
    testid = {tokens(v) for k, v in corpus()[0].items() if partition(k) == "test"}
    old_keys = {tokens(r) for r in tr}
    alltrain = old_keys | {
        tokens(r) for g in (groups, full) for items in g.values() for r in items
    }

    def grams(t):
        w = t.split()
        return set(zip(*(w[j:] for j in range(8))))

    shared = set().union(*(grams(k) for k in alltrain))
    near = [i for i, r in enumerate(held) if shared & grams(key(r["text"]))]
    gold = [e["text"] for r in held for e in r["entities"]]
    exposed = set().union(*(names(*r) for r in tr))
    exposed.update(n for items in groups.values() for r in items for n in names(*r))
    write("seen_labels.json", sorted(exposed))
    check = dict(
        natural_sentences=len(heldkeys),
        gold_spans=len(gold),
        unique_gold_spellings=len(set(gold)),
        gold_negative=sum(not r["entities"] for r in held),
        common_spellings=sum(key(n) in exposed for n in gold),
        source_overlap=overlap,
        train_unique=len(old_keys),
        union_unique=len(alltrain),
        exact_natural_overlap=sorted(heldkeys & alltrain),
        exact_original_overlap=sorted(testid & alltrain),
        eight_token_overlap_natural_indices=near,
    )
    assert not check["exact_natural_overlap"] and not check["exact_original_overlap"]
    assert not any(overlap.values())
    write("overlap.json", check)
    print(check)
    exposures = []
    replacements = []
    for n in DOSES:
        chosen = subset(full, n)
        introduced = set().union(*(names(*r[0]) for r in chosen.values())) - exposed
        for i, (slot, items) in zip(selected(n), chosen.items(), strict=True):
            old = tr[slot]
            new = items[0]
            info = generate()[i]
            assert tokens(new) == key(info["text"])
            replacements.append(
                dict(
                    dose=n,
                    row_zero_based=i,
                    train_slot_zero_based=slot,
                    name=info["name"],
                    type=info["kind"],
                    old_mentions=old[1].count("B-MOUNTAIN"),
                    new_mentions=new[1].count("B-MOUNTAIN"),
                )
            )
        for ep in range(4):
            rows = tr.copy()
            if ep % 2 == 0:
                for i, g in (groups | chosen).items():
                    rows[i] = g[(ep // 2) % len(g)]
            counts = Counter(t for w, tags in rows for t in tags)
            h = hashlib.sha256()
            for row in rows:
                h.update((json.dumps(row, ensure_ascii=False) + "\n").encode())
            exposures.append(
                dict(
                    dose=n,
                    epoch=ep + 1,
                    rows=len(rows),
                    words=sum(counts.values()),
                    B=counts["B-MOUNTAIN"],
                    I=counts["I-MOUNTAIN"],
                    O=counts["O"],
                    neg=sum("B-MOUNTAIN" not in tags for w, tags in rows),
                    voice_rows=len(groups) if ep % 2 == 0 else 0,
                    homonym_rows=n if ep % 2 == 0 else 0,
                    extra_gold_spellings="|".join(
                        sorted({x for x in gold if key(x) in introduced})
                    ),
                    sha256=h.hexdigest(),
                )
            )
    csvout("epoch_inputs.csv", exposures)
    csvout("replacement_map.csv", replacements)
    write("nested_names.json", {n: name_order()[: n // 8] for n in DOSES})


if __name__ == "__main__":
    if len(sys.argv) > 1:
        if (D / "environment.json").exists():
            raise FileExistsError("Preserve the captured environment")
        inventory(Path(sys.argv[1]))
    audit()
