**English** · [Українська](README.uk.md)

# Mountain name recognition with Ettin 68M

[Watch the NER demo and explore the results](https://latkonazar.github.io/mountain-name-recognition/)

This named entity recognition (NER) model finds peaks and mountain ranges in English text. It returns each mention with its original spelling and character offsets, including repeated names.

[Paper](PAPER.md) · [Dataset](https://huggingface.co/datasets/LatkoNazar/mountain-name-recognition) · [Download MP4](assets/ettin-68m.mp4) · 18 seconds · 1080p · silent

https://github.com/user-attachments/assets/1a7988fb-9a43-4197-9f11-a1d23fa61a41

The video replays a prediction from the selected checkpoint. The cursor follows the words for readability. The encoder sees the whole passage at once. Gold marks the first token of a name, turquoise marks its continuation and gray marks other tokens.

## Run without training

Download the [fine-tuned Ettin 68M checkpoint](https://huggingface.co/LatkoNazar/mountain-ner-ettin-68m) from Hugging Face. From the repository root in a Python 3.12 environment, run

```bash
python -m pip install -r requirements.txt "huggingface_hub>=0.34,<1"
hf download LatkoNazar/mountain-ner-ettin-68m --local-dir models/hf-ettin
python inference.py --model models/hf-ettin "We climbed Mont Blanc and Mount Everest."
```

## Train and run

Use Python 3.12. The corpus is included. Training downloads the pinned [Ettin encoder](https://huggingface.co/jhu-clsp/ettin-encoder-68m) and writes the fine-tuned model to `models/ettin-voice-17/`. Inference runs offline after training.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python inference.py "We climbed Mont Blanc and Mount Everest."
```

The first result is `Mont Blanc` at `[11, 21)`. Python slicing with `text[start:end]` recovers the name. For batches, run `python inference.py < sentences.txt > mentions.jsonl` with one sentence per line.

## Exact-span evaluation

| Sample | Correct | Extra | Missed | F1 |
|---|---:|---:|---:|---:|
| Development · 198 sentences | 56 | 3 | 10 | 89.60% |
| Scientific excerpts · 180 sentences | 80 | 31 | 12 | 78.82% |

We selected seed 17 on the development set. The scientific excerpts were previously inspected and lack independent annotation review. The model sometimes labels people as peaks. [Selection and CRF comparison](PAPER.md#appendix-b-linear-chain-crf-comparison)

The [single JSONL file](data/mountain-ner.jsonl) contains 11,304 records. Each epoch uses 10,000 slots. In epochs 1 and 3, variants replace 827 originals. The loader verifies the order and labels against the original training hashes. Source terms vary and the original CSV rights are undocumented. Review the [dataset card](https://huggingface.co/datasets/LatkoNazar/mountain-name-recognition#sources-and-terms) before reuse.

## Verify

```bash
python -m pip install pytest
python -m pytest -q
python -m experiments.evaluate
python -m experiments.evaluate --crf --verify
```

The last command refits the paper baseline. To recreate the video, install Pillow, FFmpeg with libx264, URW Base 35 and Liberation fonts on Linux and run `python -m experiments.render`.
