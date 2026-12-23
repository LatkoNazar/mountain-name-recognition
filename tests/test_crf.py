from inference import recognize, spans
from train import corpus, partition


def test_unicode_offsets():
    text = "🏔 We climbed Mount Everest and Mont Blanc."
    found = recognize(text)
    assert [text[x["start"] : x["end"]] for x in found] == [
        "Mount Everest",
        "Mont Blanc",
    ]


def test_empty():
    assert recognize("") == recognize("I read a book.") == []


def test_bio():
    assert list(spans(["I-MOUNTAIN", "B-MOUNTAIN", "I-MOUNTAIN"])) == [(0, 1), (1, 3)]


def test_split():
    d, _ = corpus()
    assert len(d) == 2030
    assert sum(partition(k) == "test" for k in d) == 396
