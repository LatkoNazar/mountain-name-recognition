import json
from collections import Counter
from real_data import PATH, real_rows
from train import spans


def test_real_training_data():
    raw = list(map(json.loads, PATH.read_text().splitlines()))
    rows = list(real_rows())
    assert len(rows) == 5000
    assert Counter(bool(r["entities"]) for r in raw) == {False: 2500, True: 2500}
    assert sum(len(list(spans(tags))) for _, tags in rows) == 2615
    for row, (_, tags) in zip(raw, rows, strict=True):
        assert len(row["entities"]) == len(list(spans(tags)))
