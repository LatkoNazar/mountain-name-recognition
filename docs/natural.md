# Natural English pilot
The 58 excerpts in data/processed/natural.jsonl are from contributors to English Wikipedia and English Wikivoyage. Each source URL links to the article and its contributor history. For the exact revision append ?oldid= followed by the revision field. Text and annotations are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Excerpts were selected from paragraphs, stripped of reference markers, whitespace-normalized and annotated by an AI assistant. No independent human review. Annotate named peaks, volcanoes and ranges. Exclude parks, passes, trails and other landmarks. Offsets are zero-based Unicode character positions with an exclusive end.

One sentence per article, 31 training and 27 held out. Names in the original test were excluded from new training labels. The pilot test covers 32 mentions, with possible overlap of names with previous training corpora. This is a selected challenge set, not a population estimate.

Run from the repository root with python-crfsuite installed.

```bash
python train.py --natural
python evaluate_natural.py
python trace_ner.py "We climbed Mont Blanc." --model augmented
```

Training requires the original project data. Inference and tracing only require the Python files and corresponding trained weights. Original and synthetic models are unchanged. File results/natural_metrics.json evaluates the new model on the 396 original test sentences. File results/natural_holdout.json compares all three models on the separate 27 examples.
