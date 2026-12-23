"""Show the actual token labels, model IDs and character offsets."""

import argparse
from inference import TOKEN, MODEL, features, pycrfsuite, recognize


def trace(text, model):
    tokens = list(TOKEN.finditer(text))
    if not tokens:
        return []
    tagger = pycrfsuite.Tagger()
    tagger.open(str(model))
    ids = tagger.info().labels
    labels = tagger.tag(features([m.group() for m in tokens]))
    return [
        (m.group(), m.span(), label, int(ids[label]))
        for m, label in zip(tokens, labels)
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("text", nargs="?", default="We climbed Mont Blanc.")
    p.add_argument(
        "--model", choices=["base", "augmented", "natural"], default="augmented"
    )
    args = p.parse_args()
    model = (
        MODEL
        if args.model == "base"
        else MODEL.with_name(args.model + "_" + MODEL.name)
    )
    print(model.name, args.text)
    for token, span, label, idx in trace(args.text, model):
        print(f"{token:16s} [{span[0]:2d},{span[1]:2d})  {label:12s} {idx}")
    print(recognize(args.text, model))
