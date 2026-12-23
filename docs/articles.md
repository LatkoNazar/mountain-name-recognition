# Article experiment

The file data/processed/articles.jsonl has one selected English sentence per source. Only text is model input. Titles, authors, links, partitions and offsets are metadata. For example a title about a peak can have a negative sentence. Authors and DOI links identify 459 CC BY article abstracts indexed by Europe PMC. The remaining 75 excerpts are contributed by English Wikipedia and Wikivoyage editors under CC BY-SA 4.0. Follow each source for credits and its revision field for the version used. These are cleaned excerpts with added annotations. The annotated collection is shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), retaining attribution to the original authors.

## Sampling and labels

The search covered glaciers, volcanic activity, mountains, the Andes and Himalayas. Short sentences with place names were preferred. Encyclopedic articles include summit lists and volcanoes. This is a selected sample and does not represent prevalence in ordinary English. Sampled abstracts can include ecological or biomedical language. The assistant assigned labels using names and sentence context. 343 screened-negative examples used capitalization and candidate screening with selective context review. Review these before treating the data as gold. No independent human annotation. The older pilot and original data are separate.

Mark the full proper name of a peak, volcano or mountain range, including integral prefixes. Exclude surrounding punctuation, generic descriptions, people, trails, parks, glaciers, institutions and collective lists like Seven Summits. Each mention has its own [start,end) interval in Unicode code points. Require text[start:end] == entity.text. A negative example has an empty entities array. The loader creates O on every word and punctuation token, then assigns B to the first token of a mention and I to its remaining tokens. The encoder ignores special tokens, continuation pieces and padding.

## Evaluation

The split is stratified by genre and presence. There are 95 positives and 303 negatives for training, 33 positives and 103 negatives for testing. Sources and normalized sentences are disjoint between splits. Place names may recur. All runs start at the same pinned base model with seed 42 and use four epochs, batch size 32. Training set sizes differ, so optimizer step counts also differ. A false alarm means one or more predictions on a sentence with no gold spans. F1 counts exact entity boundaries.

Run from the repository root after installing requirements-encoder.txt. Only the articles checkpoint is needed for inference.

```bash
python encoder_demo.py --articles "We climbed Mont Blanc." "We walked through the park."
python train_encoder.py
python train_encoder.py --positive-only
python train_encoder.py --articles
python evaluate_articles.py
```

Training overwrites each corresponding local experiment. Comparison requires all three checkpoints. See results/article_comparison.json for exact metrics. Error offsets there are token indices within the specified test fold.
