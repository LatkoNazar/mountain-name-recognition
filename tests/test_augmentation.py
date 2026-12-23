import json
from augment import OUTPUT, generate
from train import corpus, extra_training, names, partition, spans


def test_training_extension():
    rows = [json.loads(line) for line in OUTPUT.read_text().splitlines()]
    assert rows == list(generate())
    data, _ = corpus()
    test_names = set().union(
        *(names(*v) for k, v in data.items() if partition(k) == "test")
    )
    extra = list(extra_training(data))
    assert len(extra) == len(rows) == 1792
    assert sum(not row["entities"] for row in rows) == 240
    labels = set()
    for row, (words, tags) in zip(rows, extra):
        assert len(list(spans(tags))) == len(row["entities"])
        labels.update(names(words, tags))
    assert len(labels) == 621
    assert not labels & test_names
