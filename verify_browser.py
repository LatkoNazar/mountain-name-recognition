"""Check JS against the reference decoder on the full test fold. Requires Node."""

import json
import subprocess
from inference import ROOT, MODEL, features, spans, pycrfsuite
from train import corpus, partition


def verify():
    tagger = pycrfsuite.Tagger()
    tagger.open(str(MODEL))
    texts, expected = [], []
    for key, (words, _) in corpus()[0].items():
        if partition(key) == "test":
            texts.append(" ".join(words))
            expected.append(
                [" ".join(words[i:j]) for i, j in spans(tagger.tag(features(words)))]
            )
    script = "\n".join(
        (ROOT / "web" / x).read_text() for x in ["weights.js", "decode.js"]
    )
    script += (
        "\nconsole.log(JSON.stringify("
        + json.dumps(texts)
        + ".map(x=>decode(x).map(i=>i.text))))"
    )
    actual = json.loads(subprocess.check_output(["node"], input=script.encode()))
    if actual != expected:
        raise ValueError("Browser predictions differ from the Python reference")
    print(f"{len(actual)} test sentences matched")


if __name__ == "__main__":
    verify()
