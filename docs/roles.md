# Role pairs for mountain recognition

Keep one type, MOUNTAIN. Annotators select every complete mountain name and leave people unmarked. Empty entities means a reviewed sentence without mountains. Store Unicode character spans [start, end). The trainer derives BIO labels. Keep diagnostic exports separate from training data.

The experimental arm adds 240 template pairs (300 positive sentences and 180 negatives) to the 4,520 round-two examples. Both arms use Ettin 68M with token cross-entropy for four epochs. The larger dataset also gets more optimization steps (628 vs 568). This comparison does not isolate the effect of pairing.

| Metric | Round two | With pairs |
|---|---:|---:|
| Whole sentences correct on synthetic probes, summed over seeds | 249/324 | 311/324 |
| Natural precision | 78.69% | 75.85% |
| Natural recall | 75.76% | 77.78% |
| Natural F1 | 77.16% | 76.79% |

Natural scores are means of seed-level exact-span micro scores over the same 198 article and travel sentences. Synthetic probes reuse 108 sentences across seeds, including familiar templates. All models tagged the object in all 12 ambiguous “They climbed NAME” probes, excluded from accuracy. Keep round two as baseline.

## Repeat

Install requirements-encoder.txt in a compatible Python environment. Run from the repository root. The archive includes baseline reports and probe predictions. Weights are omitted.

```sh
python role_pairs.py
for seed in 42 17 73; do
  python train_encoder.py --round2 --seed "$seed"
  python train_encoder.py --roles --seed "$seed"
  python evaluate_roles.py "$seed"
done
python evaluate_roles.py
```
