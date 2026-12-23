"""Export the compact model for a no-network JavaScript Viterbi decoder."""

from inference import MODEL, ROOT, pycrfsuite, json

tagger = pycrfsuite.Tagger()
tagger.open(str(MODEL))
info = tagger.info()
weights = {}
transition = [[0.0] * 3 for _ in range(3)]
for (feature, tag), val in info.state_features.items():
    weights.setdefault(feature, [0.0] * 3)[int(info.labels[tag])] = val
for (a, b), val in info.transitions.items():
    transition[int(info.labels[a])][int(info.labels[b])] = val
(ROOT / "web/weights.js").write_text(
    "const model = " + json.dumps(dict(weights=weights, transition=transition)) + ";\n"
)
