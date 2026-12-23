# English mountain BIO tagging with Ettin
Local experiment based on [jhu-clsp/ettin-encoder-68m](https://huggingface.co/jhu-clsp/ettin-encoder-68m) at ac19ae4bc51093b31c475665ac872a936d056cc2. See the upstream model card for terms and attribution. Model weights are stored locally. The original CSV has undocumented provenance, so review data rights before redistributing.

Run in the project root with Python 3.12. The measured setup used torch 2.6.0+cu124 on an RTX 3050 Laptop GPU. CPU inference also works.

```bash
python -m pip install -r requirements-encoder.txt
python encoder_demo.py "We climbed Mont Blanc." "Where is Mount Everest?"
python encoder_demo.py --benchmark
```

To retrain, run python train_encoder.py --bs 32 --epochs 4. This replaces the local Ettin checkpoint. The training script downloads the pinned checkpoint by default. A local copy of that exact base checkpoint can be passed via --source.

The input is a list of English sentences. Preserve word and punctuation offsets with inference.TOKEN. Use the fast tokenizer's word IDs to assign labels O=0, B-MOUNTAIN=1 and I-MOUNTAIN=2 to the first piece of each token. Set subsequent pieces, special tokens and batch padding to -100 for cross-entropy. Sort training examples by length, shuffle batches and pad to a multiple of eight. Fine-tune the full ModernBERT encoder and prediction head with AdamW, learning rate 5e-5, linear decay, 10% warm-up, BF16 autocast on supported CUDA hardware and seed 42. Independent argmax predictions are merged with the same span routine as the CRF. An orphan I starts a new span.

The fixed run uses 1,634 original and 1,792 synthetic training examples. No natural training supplement. Exact span F1 is 96.85% on the original 396 sentences and 64.37% on the 27 selected natural examples. The latter have 28 TP, 27 FP and 4 FN. See natural.md for attribution and limitations. No validation-based checkpoint selection. One seed only.

The speed file reports sentences per second on the original test fold after warm-up, median of three passes. The GPU run uses FP32 inference on pretokenized inputs including padding and host transfers. CRF includes feature extraction from word tokens. These are model pipeline timings, not end-to-end application latency.
