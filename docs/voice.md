# Agent and grammatical voice experiment

The baseline uses 10,000 English sentences. In the experimental arm, epochs 1 and 3 substitute variants of 827 Europe PMC training sentences. Epochs 2 and 4 restore every original. Where two variants are available the two substitution epochs use different versions. The frozen file data/augmentation/voice.jsonl contains 926 synthetic variants. Use the parent PMCID to recover the source, author credits, and CC BY metadata from data/processed/real5000.jsonl. Named agents in transformed texts are fictional. The augmented statements must not be cited as factual descriptions of the research.

| Change | Count |
| --- | ---: |
| Replace subject we | 741 |
| Passive to active | 86 |
| Active to passive | 31 |
| Add agent to a passive clause | 68 |

spaCy dependency analysis restricts which clauses can change. Word order, subject agreement and boundaries are handled by rules. We discard variants if the mention counts or strings cannot be recovered, rederive BIO tags and reject duplicates. These automatic checks cannot guarantee natural grammar, unchanged meaning or complete original silver labels. A subject substitution usually changes a factual claim. All variants still train the same single-type MOUNTAIN tagger. The loss is token cross-entropy. The experiment combines several operations and does not isolate the effect of any one operation.

## Comparison

Both arms use the pinned Ettin encoder, 68M parameters, seeds 42, 17 and 73, batch size 32, four epochs and 1,252 optimizer steps. Each seed starts from the pretrained checkpoint. Length-based batch grouping can change with substitutions. Training may vary across hardware.

- Pooled precision, recall and F1 are per-seed micro scores on exact entity boundaries for 136 article and 62 travel sentences. These are previously used development benchmarks. The report averages the three seeds. Alarm counts refer to the 140 sentences without gold spans.
- The additional diagnostic covers 28 test-derived scenarios with 3 actors and 2 grammatical voices each. Agents include invented people with geographic surnames. The 168 generated examples are correlated. They never enter the trainer. Exact sentence accuracy requires all gold spans and no extra predictions. Pair success requires correct active and passive predictions for one actor. All-six success requires correct predictions in every version of a scenario.
- The post-hoc actor_fp_rate is the fraction of the 56 geographic-surname sentences where at least one predicted mountain span overlaps the human actor. Lower is better.
- The earlier people probe has 108 scored examples per seed. Twelve ambiguous object uses are excluded. The historical round-two name strata are obsolete for this experiment.
- Results measure output behavior on these examples. They cannot establish semantic understanding or guarantee a gain on new domains.

## Reproduction

Use requirements-encoder.txt for the frozen experiment. Rebuilding the variants separately uses spaCy 3.8.7 and en_core_web_sm 3.8.0 with Python 3.12 and build_voice.py. The scripts write experiment-specific local models and reports. The downloadable archive excludes weights.

```sh
for seed in 42 17 73; do
  python train_encoder.py --real --seed "$seed"
  python train_encoder.py --voice --seed "$seed"
  python evaluate_voice.py real "$seed"
  python evaluate_voice.py voice "$seed"
done
python summarize_voice.py
python encoder_demo.py --voice "Mira Sato collected samples from the Retezat Mountains."
```

The comparison viewer presents the synthetic variants alongside their source and both models' test predictions. Its filters highlight exact corrections and regressions for individual seeds.

## Observed scores

| Metric | Baseline | Voice |
|---|---:|---:|
| precision | 86.07% | 90.78% |
| recall | 84.34% | 83.84% |
| f1 | 85.20% | 87.16% |
| articles | 85.45% | 85.71% |
| travel | 84.90% | 88.91% |
| original | 98.02% | 96.44% |
| challenge | 81.15% | 82.14% |
| active | 76.19% | 78.17% |
| passive | 86.11% | 86.11% |
| tricky | 80.95% | 81.55% |
| actor_fp_rate | 1.19% | 2.38% |
| pair | 75.79% | 77.78% |
| all_six | 73.81% | 75.00% |
| people | 95.99% | 95.99% |

| Seed | Baseline F1 | Voice F1 | Baseline pair | Voice pair |
|---|---:|---:|---:|---:|
| 42 | 87.02% | 85.94% | 70.24% | 75.00% |
| 17 | 83.08% | 89.60% | 80.95% | 78.57% |
| 73 | 85.50% | 85.94% | 76.19% | 79.76% |
