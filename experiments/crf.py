"""Linear-chain reference for the paper, independent of transformers."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pycrfsuite

from src.bio import TOKEN, spans
from src.data import epoch


def features(tokens):
    rows = []
    for i, w in enumerate(tokens):
        row = {"bias": 1.0, "suffix": w.lower()[-3:], "prefix": w.lower()[:3]}
        for j in range(max(0, i - 2), min(i + 3, len(tokens))):
            t = tokens[j]
            row.update(
                {
                    f"{j - i}:word": t.casefold(),
                    f"{j - i}:cap": t[0].isupper(),
                    f"{j - i}:alpha": t.isalpha(),
                    f"{j - i}:upper": t.isupper(),
                }
            )
        row["first"] = i == 0
        row["last"] = i == len(tokens) - 1
        rows.append(row)
    return rows


def fit(rows):
    trainer = pycrfsuite.Trainer(verbose=False)
    for i in range(1, 5):
        for words, tags in epoch(rows, i):
            trainer.append(features(words), tags)
    trainer.set_params(
        {
            "c1": 0.05,
            "c2": 0.08,
            "max_iterations": 120,
            "feature.possible_transitions": True,
        }
    )
    with TemporaryDirectory() as folder:
        path = Path(folder) / "control.crfsuite"
        trainer.train(str(path))
        tagger = pycrfsuite.Tagger()
        tagger.open_inmemory(path.read_bytes())
    return tagger


def predict(tagger, text):
    tokens = list(TOKEN.finditer(text))
    labels = tagger.tag(features([m.group() for m in tokens]))
    return [(tokens[i].start(), tokens[j - 1].end()) for i, j in spans(labels)]
