"""Train-only extension with mined negatives and gazetteer examples."""

import json
from train import ROOT, TOKEN, annotated_examples


def read(name):
    return list(
        map(
            json.loads, (ROOT / f"data/processed/{name}.jsonl").read_text().splitlines()
        )
    )


def key(s):
    return " ".join(TOKEN.findall(s)).casefold()


def extension(data, train_rows):
    prior = read("articles") + read("natural") + read("mined") + read("travel_test")
    blocked = (
        set(data)
        | {" ".join(w).casefold() for w, _ in train_rows}
        | {key(r["text"]) for r in prior + read("name_probe")}
    )
    urls = {r["source"].casefold() for r in prior}
    for r in read("hard2") + read("rare_train"):
        url = r["source"].casefold()
        if (
            url in urls
            or r["split"] != "train"
            or not (r["entities"] or r.get("mined_predictions"))
        ):
            raise ValueError(url)
        urls.add(url)
    yield from annotated_examples(blocked, read("hard2") + read("rare_train"))
