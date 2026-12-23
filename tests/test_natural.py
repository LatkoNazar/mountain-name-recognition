from evaluate_natural import dataset
from trace_ner import trace, MODEL


def test_natural_split():
    rows = dataset()
    assert len(rows) == 27
    assert sum(len(r["entities"]) for r in rows) == 32


def test_trace():
    rows = trace(
        "We climbed Mont Blanc.", MODEL.with_name("augmented_mountain.crfsuite")
    )
    assert [r[3] for r in rows] == [0, 0, 1, 2, 0]
    assert rows[2][1] == (11, 15)
    assert rows[3][1] == (16, 21)
