from collections import Counter
from real_data import real_rows
from voice_data import substitutions
from evaluate_voice import cases


def test_voice_rotation():
    original = list(real_rows())
    groups = substitutions(original)
    assert len(groups) == 827
    assert sum(map(len, groups.values())) == 926
    assert set(map(len, groups.values())) == {1, 2}
    for i, items in groups.items():
        for words, tags in items:
            assert words != original[i][0]
            assert tags.count("B-MOUNTAIN") == original[i][1].count("B-MOUNTAIN")


def test_held_out_syntax():
    rows = cases()
    assert len(rows) == 168
    assert len(set(r["text"] for r in rows)) == 168
    for i in range(0, len(rows), 6):
        frame = rows[i : i + 6]
        assert Counter(r["voice"] for r in frame) == {"active": 3, "passive": 3}
        assert Counter(r["kind"] for r in frame) == {
            "generic": 2,
            "person": 2,
            "tricky": 2,
        }
        assert len(set(r["source"] for r in frame)) == 1
        assert (
            len({tuple(sorted(r["text"][a:b] for a, b in r["gold"])) for r in frame})
            == 1
        )
