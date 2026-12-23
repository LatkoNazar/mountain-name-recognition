"""Post-hoc vocabulary audit. Hold the partitions constant within each comparison."""

from dose_audit import assemble, substitutions, names, write, csvout
from dose_report import folds, sem, read, SEEDS
from statistics import mean
import re


def main():
    tr = assemble()
    vocab = lambda rows: set().union(*(names(*r) for r in rows))
    prior = vocab(tr[:5000])
    later = vocab(tr)
    assert prior <= later
    assert later == later.union(
        vocab([r for a in substitutions(tr).values() for r in a])
    )
    table = []
    for split, items in folds().items():
        reports = {
            (v, s): read(f"{v}-{s}")["predictions"][split]
            for v in ["roles", "real", "voice", "homonym"]
            for s in SEEDS
        }
        for i, r in enumerate(items):
            toks = list(re.finditer(r"\w+|[^\w\s]", r["text"]))
            for e in r["entities"]:
                name = sem(e["text"])
                grp = (
                    "prior"
                    if name in prior
                    else "introduced"
                    if name in later
                    else "absent"
                )
                for (v, s), p in reports.items():
                    hits = {(toks[a].start(), toks[b - 1].end()) for a, b in p[i]}
                    table.append(
                        dict(
                            split=split,
                            index=i,
                            start=e["start"],
                            end=e["end"],
                            mention=e["text"],
                            group=grp,
                            variant=v,
                            seed=s,
                            hit=int((e["start"], e["end"]) in hits),
                        )
                    )
    csvout("coverage_mentions.csv", table)
    totals = []
    for g in ["prior", "introduced", "absent"]:
        for v in ["roles", "real", "voice", "homonym"]:
            part = [r for r in table if r["variant"] == v and r["group"] == g]
            assert len(part) % 3 == 0
            totals.append(
                dict(
                    group=g,
                    variant=v,
                    mentions=len(part) // 3,
                    surfaces=len(set(r["mention"] for r in part)),
                    recall=mean(r["hit"] for r in part),
                    **{
                        f"seed_{s}": mean(r["hit"] for r in part if r["seed"] == s)
                        for s in SEEDS
                    },
                )
            )
    csvout("coverage.csv", totals)


if __name__ == "__main__":
    main()
