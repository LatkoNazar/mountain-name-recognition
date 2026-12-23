from collections import Counter
import json, re
from evaluate_homonym import cases
from homonym_data import PATH, generate, rotate, read, annotated_examples
from summarize_homonym import repeated


def test_occurrences():
    rows = list(map(json.loads, PATH.read_text().splitlines()))
    assert rows == generate()
    assert Counter(r["kind"] for r in rows) == dict(PM=168, MP=168, PP=56, MM=56)
    for r in rows:
        spans = [m.span() for m in re.finditer(re.escape(r["name"]), r["text"])]
        assert len(spans) == 2 and r["synthetic"] and r["split"] == "train"
        assert [a for a, k in zip(spans, r["kind"]) if k == "M"] == [
            (e["start"], e["end"]) for e in r["entities"]
        ]
    originals = list(annotated_examples({}, read("role_pairs")))
    subs = rotate(originals)
    assert len(subs) == 448 and max(subs) < 480
    assert all(len(variants) == 1 for variants in subs.values())


def test_reversal():
    examples = cases()
    assert len({r["name"] for r in examples}) == 24
    perfect = repeated([dict(r, pred=r["gold"]) for r in examples])
    assert perfect["mixed"] == perfect["both_orders"] == 1
    first = repeated([dict(r, pred=r["spans"][:1]) for r in examples])
    assert first["mixed"] == 0.5 and first["both_orders"] == 0
    assert first["PP"] == first["MM"] == 0 and first["human_false_positive"] == 0.5


def test_role_cue_exchange():
    from evaluate_cues import examples
    from round_two import key, read
    from real_data import blocked

    rows = examples()
    seen = blocked()[0] | {key(r["text"]) for r in read("real5000")}
    for path in [PATH, PATH.parent / "voice.jsonl"]:
        seen.update(key(json.loads(l)["text"]) for l in path.read_text().splitlines())
    assert len(rows) == 192
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert Counter(key(a["text"]).split()) == Counter(key(b["text"]).split())
        for r in [a, b]:
            assert key(r["text"]) not in seen
            seen.add(key(r["text"]))
            spans = [
                list(m.span()) for m in re.finditer(re.escape(r["name"]), r["text"])
            ]
            assert r["gold"] == [spans[r["kind"].index("M")]]
