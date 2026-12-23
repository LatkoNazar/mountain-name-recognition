# Mountain NER · Ettin 68M

Extract named peaks and ranges from English sentences. GitHub includes the training data and code. The separate offline bundle includes a checkpoint. Use Python 3.12. Training downloads the pinned pretrained encoder once. Inference runs offline. For GPU training use the appropriate PyTorch build instead of the CPU wheel below.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-encoder.txt
# Skip training if using the offline bundle.
python train_encoder.py --voice --seed 17
python mountain.py "We climbed Mount Everest and Mont Blanc."
```

For batch inference use `python mountain.py < sentences.txt > mentions.jsonl`. Supply one sentence per line. The output uses Unicode character offsets with an exclusive end. In Python, load once with `from mountain import MountainNER` and `ner = MountainNER()`. Call `ner(text)` or `ner(list_of_sentences)`.

The model returns Mount Everest [11,24) and Mont Blanc [29,39) in the example above. It can mistake people for peaks. In “Nazar arrived in Paris.” it marked Nazar. Verify ambiguous names before using them as geographic facts.

The selected model uses the voice augmentation with seed 17. Exact-span F1 was 89.60% on the 198 sentences used for selection and 78.82% on 180 previously assessed scientific excerpts. Labels on the latter have no independent human review. See the Markdown paper for the full study. Original CSV rights are undocumented. Review provenance before redistribution.
