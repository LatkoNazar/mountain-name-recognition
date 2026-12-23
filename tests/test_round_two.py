from train import corpus, partition, extra_training, annotated_examples, names
from round_two import key, read, extension
from collections import Counter


def test_new_material():
    data, _ = corpus()
    tr = [v for k, v in data.items() if partition(k) == "train"] + list(
        extra_training(data)
    )
    for f in ["mined", "articles"]:
        tr.extend(
            annotated_examples(data, [r for r in read(f) if r["split"] == "train"])
        )
    extra = list(extension(data, tr))
    assert len(tr) == 4109 and len(extra) == 411
    assert sum(set(t) == {"O"} for w, t in extra) == 149
    vocab = set().union(*(names(*v) for v in tr))
    new = set().union(*(names(*v) for v in extra))
    probe = read("name_probe")
    assert len(probe) == len({key(r["text"]) for r in probe}) == 720
    assert set(
        Counter((r["group"], r["length"], r["context"]) for r in probe).values()
    ) == {40}
    for r in probe:
        e = r["entities"][0]
        assert r["text"][e["start"] : e["end"]] == e["text"]
        assert (
            (key(e["text"]) in vocab)
            == (key(e["text"]) in (vocab | new))
            == (r["group"] == "seen")
        )
    assert all(key(r["entities"][0]["text"]) not in vocab for r in read("rare_train"))
    for r in read("hard2"):
        if not r["entities"]:
            assert r["mined_predictions"]
        for e in r["mined_predictions"]:
            assert r["text"][e["start"] : e["end"]] == e["text"]
