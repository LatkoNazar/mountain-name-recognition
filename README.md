**English · [Українська](README.uk.md)**

# Mountain name recognition

Find peaks and mountain ranges in English text. The model returns each mention and its exact character offsets, so you can highlight a name without changing the original sentence.

[Try your own text](https://latkonazar.github.io/mountain-name-recognition/) · [Demo notebook](notebooks/demo.ipynb) · [Evaluation and next experiments (PDF)](docs/report.pdf) · [Weights](models/mountain.crfsuite)

[![We climbed Mount Everest and Mont Blanc. Predicted intervals are 11–24 and 29–39, excluding each end.](docs/example.svg)](https://latkonazar.github.io/mountain-name-recognition/)

## How well does it generalize?

On 396 held-out sentences, **115 of 126** annotated mentions matched both boundaries. There were four extra predictions. The harder subset contains 34 mentions whose exact name never appeared as a labeled training span. The model found **26 of 34**.

| Exact match | Precision | Recall | F1 |
|---|---:|---:|---:|
| All mountain mentions | 96.64% | 91.27% | 93.88% |

Inspect the [counts](results/metrics.json) and [every sentence with an error](results/errors.json). For example, the model missed *Etna* in “The Etna volcano erupted again.” Generated sentences can share templates across folds. Expect lower recall on unfamiliar names, informal text and different languages.

## Run on CPU

Python 3.12. The CLI only needs python-crfsuite and the included weights. No external model download or API key is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install python-crfsuite==0.9.12
python inference.py "We climbed Mount Everest and Mont Blanc."
```

Each JSON object contains text, start, end and label. Python slicing with `text[start:end]` recovers the original mention. Error logs instead use token indices. For the interactive local app, notebooks and tests install the full default environment.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
streamlit run app.py
```

## Reproduce the experiment

1. Follow the [dataset notebook](notebooks/dataset.ipynb). The [source CSV](data/raw/mountain_dataset_with_markup.csv) contains character annotations. Its [BIO conversion](data/processed/converted_train.txt) contributes 1,584 sequences. Another 449 come from [generated examples](data/raw/generated.txt). Original CSV licensing and authorship were not recorded. Check rights before redistribution.
2. Run `python train.py` to regenerate the weights, metrics and errors. We split punctuation, case-fold token sequences and keep the first occurrence of each. Three duplicates were removed. SHA-256 of the normalized sentence modulo five reserves bucket zero for testing and leaves 1,634 training sentences. Names can recur across splits.
3. A linear-chain conditional random field learns local context, capitalization, affixes and transitions. Viterbi decoding selects the BIO path. B starts a mountain name, I continues it and O marks other tokens.
4. Run `python export_demo.py` after retraining. Open [web/index.html](web/index.html) locally. The browser uses exported weights and performs inference on your device. With Node installed, run `python verify_browser.py` to compare predicted names on all 396 token-normalized test sentences.
5. The original multilingual BERT experiments remain in [NER](NER/) and [notebooks](notebooks/). Use `requirements-bert.txt` separately. Historical scores are not comparable to this exact-span evaluation. The old external checkpoint was unavailable, so the demo uses the included CRF.

The static site is a copy of the web directory on the gh-pages branch. The Python implementation is the reference for Unicode handling.
