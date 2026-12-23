from dose_plan import DOSES, selected, subset, name_order
from homonym_data import generate, NAMES
from collections import Counter
from dose_report import choose, bootstrap, D
from secondary_eval import load, ratios
import numpy as np
from train import annotated_examples
import json, csv


def test_nested_slots():
    g = generate()
    assert sorted(name_order()) == sorted(NAMES)
    last = set()
    for n in DOSES:
        idx = selected(n)
        sub = subset({448 - i: i for i in range(448)}, n)
        assert len(idx) == len(sub) == n
        assert last <= set(idx)
        assert list(sub.values()) == idx
        assert len({g[i]["name"] for i in idx}) == n // 8
        assert Counter(g[i]["kind"] for i in idx) == Counter(
            PM=n * 3 // 8, MP=n * 3 // 8, PP=n // 8, MM=n // 8
        )
        assert len([i for i in idx if " " in g[i]["name"]]) == 8 * (
            n // 64 if n < 448 else 8
        )
        last = set(idx)


def test_identity_intervals():
    x = np.ones((2, 3, 198, 3))
    y = np.ones((2, 3, 192))
    for j in bootstrap(x, y, B=100).values():
        assert np.allclose(j, 0)
    y[1, :, :] = 0
    x[1, :, :, 1:] = 0
    val = bootstrap(x, y, B=100)
    assert np.allclose(val["mixed"][1], [-100, -100]) and np.allclose(
        val["f1"][1], [50, 50]
    )
    assert np.allclose(ratios(np.ones((1, 2, 3, 3))), 0.5)


def test_selection():
    a = [
        dict(dose=n, f1=f, mixed=m)
        for n, f, m in [
            (0, 0.85, 0.5),
            (64, 0.84, 0.7),
            (128, 0.845, 0.7),
            (256, 0.839, 0.9),
        ]
    ]
    assert choose(a) == 64
    assert choose([a[0], a[-1]]) == 0


def test_secondary_frozen():
    a = load()
    assert len(list(annotated_examples({}, a))) == 180
    assert sum(len(r["entities"]) for r in a) == 92
    assert sum(bool(r["flag"]) for r in a) == 37
    assert len({r["source"] for r in a}) == 180
    assert len({r["pmcid"] for r in a}) == 180
    assert [r["stratum"] for r in a] == [0] * 60 + [1] * 60 + [2] * 60
    assert not set(r["pmcid"] for r in a) & set(
        json.loads((D / "secondary_exclusions.json").read_text())["pmcids"]
    )


def test_epoch_mixture():
    data = list(csv.DictReader((D / "epoch_inputs.csv").open()))
    assert len(data) == 20
    assert len(set(r["sha256"] for r in data if r["epoch"] in ("2", "4"))) == 1
    for r in data:
        assert int(r["homonym_rows"]) == (
            int(r["dose"]) if r["epoch"] in ("1", "3") else 0
        )
        assert int(r["rows"]) == 10000
        assert int(r["words"]) == sum(int(r[k]) for k in ["B", "I", "O"])
