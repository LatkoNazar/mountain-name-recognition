**English · [Українська](README.uk.md)**

# Mountain name recognition

Ettin 68M extracts peaks and mountain ranges from English sentences. Each result includes the original text and character offsets. The selected checkpoint scored **89.60% exact-span F1** on 198 development sentences and **78.82%** on 180 scientific excerpts. The latter had 31 extra predictions and 12 missed mentions. People and geographic modifiers remain difficult.

[Paper](research/dose_v1/paper.md) · [Dataset](https://huggingface.co/datasets/LatkoNazar/mountain-name-recognition) · [Reproduction](research/final/README.md)

All 11,304 sentences are in [one JSONL file](https://huggingface.co/datasets/LatkoNazar/mountain-name-recognition/resolve/main/data/mountain-ner.jsonl?download=true). The `split` column identifies each row’s purpose. Filter by `epochs` to recover the original training schedule. Run `python export_dataset.py out` to rebuild the file and check all four epoch hashes.

## Train and run

Use Python 3.12. Training downloads the pinned Ettin base encoder and builds 10,000 sentences from the repository. Epochs 1 and 3 replace 827 sentences with variants. Weights are written to `models/ettin-voice-17/`. The video below shows the earlier CRF.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-encoder.txt
python train_encoder.py --voice --seed 17
python mountain.py "We climbed Mount Everest and Mont Blanc."
```

## Earlier CRF baseline and video

[Notebook](notebooks/demo.ipynb) · [CRF](models/mountain.crfsuite)

[Download MP4](https://raw.githubusercontent.com/LatkoNazar/mountain-name-recognition/master/demo/mountain-name-recognition.mp4?v=dark1) · 15 seconds · 1920 × 1080 · 30 FPS · silent

https://github.com/user-attachments/assets/68978d39-560e-40e2-9f77-a069df444e53

### How well does it generalize?

On 396 held-out sentences, **115 of 126** annotated mentions matched both boundaries. There were four extra predictions. The harder subset contains 34 mentions whose exact name never appeared as a labeled training span. The model found **26 of 34**.

| Exact match | Precision | Recall | F1 |
|---|---:|---:|---:|
| All mountain mentions | 96.64% | 91.27% | 93.88% |

Inspect the [counts](results/metrics.json) and [every sentence with an error](results/errors.json). For example, the model missed *Etna* in “The Etna volcano erupted again.” Generated sentences can share templates across folds. Expect lower recall on unfamiliar names, informal text and different languages.

### Run on CPU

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
python -m pip install -r requirements-encoder.txt
python train.py --augmented
python -m pytest -q
streamlit run app.py
```

### Reproduce the experiment

1. Follow the [dataset notebook](notebooks/dataset.ipynb). The [source CSV](data/raw/mountain_dataset_with_markup.csv) contains character annotations. Its [BIO conversion](data/processed/converted_train.txt) contributes 1,584 sequences. Another 449 come from [generated examples](data/raw/generated.txt). Original CSV licensing and authorship were not recorded. Check rights before redistribution.
2. Run `python train.py` to regenerate the weights, metrics and errors. We split punctuation, case-fold token sequences and keep the first occurrence of each. Three duplicates were removed. SHA-256 of the normalized sentence modulo five reserves bucket zero for testing and leaves 1,634 training sentences. Names can recur across splits.
3. A linear-chain conditional random field learns local context, capitalization, affixes and transitions. Viterbi decoding selects the BIO path. B starts a mountain name, I continues it and O marks other tokens.
4. Run `python export_demo.py` after retraining. Open [web/index.html](web/index.html) locally. The browser uses exported weights and performs inference on your device. With Node installed, run `python verify_browser.py` to compare predicted names on all 396 token-normalized test sentences.
5. The original multilingual BERT experiments remain in [NER](NER/) and [notebooks](notebooks/). Use `requirements-bert.txt` separately. Historical scores are not comparable to this exact-span evaluation. The old external checkpoint was unavailable, so the demo uses the included CRF.

The Python implementation is the reference for Unicode handling.
