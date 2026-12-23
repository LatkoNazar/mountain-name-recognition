from contrast_probe import *

if __name__ == "__main__":
    torch.set_num_threads(4)
    rows = []
    for name in [
        "Mont Blanc",
        "Nazar Latko",
        "John Smith",
        "Anna",
        "Olena Kovalenko",
        "Maria Garcia",
        "Tom",
        "David Brown",
        "Michael Jordan",
        "Alice Walker",
        "James",
        "Nazar",
        "Sophia",
    ]:
        for kind, fmt in [
            ("climbed", "We climbed {}."),
            ("summit", "We reached the summit of {}."),
            ("person", "{} climbed Mont Blanc."),
            ("met", "We met {}."),
        ]:
            if name == "Mont Blanc" and kind in ("person", "met"):
                continue
            text = fmt.format(name)
            target = "Mont Blanc" if kind == "person" else name
            a = text.index(target)
            rows.append(
                dict(
                    text=text,
                    name=name,
                    kind=kind,
                    gold=[] if kind == "met" else [[a, a + len(target)]],
                )
            )
    for v in ("mined-both", "round2"):
        for seed in SEEDS:
            compare(v, seed, rows)
    for row in rows:
        del row["gold"]
    (ROOT / "results/people_probe.json").write_text(json.dumps(rows, indent=1) + "\n")
