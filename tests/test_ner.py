import json

import pytest
import torch

from experiments.evaluate import score
from src.bio import MODEL, ROOT, TOKEN, spans
from src.data import epoch, load
from src.encoder import encode, recognize_batch


@pytest.fixture(scope="module")
def rows():
    return load()


def test_corpus(rows):
    for r in rows:
        tokens = list(TOKEN.finditer(r["text"]))
        assert [t.group() for t in tokens] == r["tokens"]
        assert len(tokens) == len(r["ner_tags"])
        assert bool(r["epochs"]) == (r["split"] in ("train", "augmentation"))
        assert all(i in (0, 1, 2) for i in r["ner_tags"])
        assert all(1 <= i <= 4 for i in r["epochs"])
        assert sorted(zip(r["starts"], r["ends"], strict=True)) == [
            (tokens[a].start(), tokens[b - 1].end())
            for a, b in spans(
                [["O", "B-MOUNTAIN", "I-MOUNTAIN"][i] for i in r["ner_tags"]]
            )
        ]


def test_schedule(rows):
    for i in range(1, 5):
        assert len(epoch(rows, i)) == 10000
    with pytest.raises(ValueError):
        epoch(rows[1:], 1)


def test_bio():
    assert list(
        spans(["I-MOUNTAIN", "O", "B-MOUNTAIN", "B-MOUNTAIN", "I-MOUNTAIN"])
    ) == [(0, 1), (2, 3), (3, 5)]


@pytest.mark.parametrize(
    "name,counts",
    [("ettin", [(56, 3, 10), (80, 31, 12)]), ("crf", [(53, 4, 13), (80, 34, 12)])],
)
def test_paper_results(rows, name, counts):
    outputs = json.loads((ROOT / f"experiments/{name}.json").read_text())
    for split, expected in zip(["validation", "supplementary"], counts, strict=True):
        metrics = score([r for r in rows if r["split"] == split], outputs[split])
        assert tuple(metrics[k] for k in ("tp", "fp", "fn")) == expected


def test_subword_alignment():
    class Encoding(dict):
        def word_ids(self, i):
            return [None, 0, 1, 1, 2, None]

    def tokenizer(*args, **kwargs):
        return Encoding(input_ids=[list(range(6))])

    _, labels = encode(
        tokenizer, [(["We", "climbed", "Everest"], ["O", "O", "B-MOUNTAIN"])]
    )[0]
    assert labels == [-100, 0, 0, -100, 1, -100]


def test_empty():
    assert recognize_batch(["", "  "], None, None, 2) == [[], []]


def test_local_inference(tmp_path):
    from inference import MountainNER

    with pytest.raises(FileNotFoundError):
        MountainNER(tmp_path)
    if not (MODEL / "model.safetensors").exists():
        return
    torch.set_num_threads(4)
    ner = MountainNER()
    text = "We climbed Mont Blanc."
    result = ner(text)
    assert ner([text, ""]) == [result, []]
    assert result == [
        {"text": "Mont Blanc", "start": 11, "end": 21, "label": "MOUNTAIN"}
    ]


def test_batch_offsets_without_checkpoint():
    """Exercise padding and offsets in CI with a controlled token classifier."""
    from types import SimpleNamespace

    from src.encoder import DEVICE

    class Batch(dict):
        def word_ids(self, i):
            return [None, *range(len(self["input_ids"][i]) - 2), None]

    class Tokenizer:
        pad_token_id = 0

        def __call__(self, words, **kwargs):
            ids = {"Mont": 1, "Blanc": 2}
            return Batch(
                input_ids=[[0, *[ids.get(w, 0) for w in line], 0] for line in words]
            )

    class Classifier:
        config = SimpleNamespace(max_position_embeddings=64)

        def eval(self):
            pass

        def __call__(self, input_ids, attention_mask):
            assert input_ids.device.type == DEVICE
            assert input_ids.shape == attention_mask.shape
            return SimpleNamespace(logits=torch.nn.functional.one_hot(input_ids, 3))

    texts = ["Été — Mont Blanc, Mont Blanc.", "", "No peaks."]
    results = recognize_batch(texts, Classifier(), Tokenizer(), 2)
    assert results[1:] == [[], []]
    assert [texts[0][e["start"] : e["end"]] for e in results[0]] == [
        "Mont Blanc",
        "Mont Blanc",
    ]
    assert [e["start"] for e in results[0]] == [6, 18]
