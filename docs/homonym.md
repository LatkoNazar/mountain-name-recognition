# One spelling, different mentions

This local experiment compares the prior voice model with a paired MOUNTAIN-only BIO variant. The new examples are synthetic English. They describe fictional situations. Names do not assert that a particular place or person exists. PM means a person followed by a mountain, MP the opposite. These codes are evaluation metadata. People get the ordinary O tag. Labels are assigned by placeholder occurrence with half-open character offsets. Only the first word of each mountain span gets B-MOUNTAIN.

## Controlled training budget

Both arms start from the same pinned 68M encoder, at seeds 42, 17 and 73. The optimizer and schedule stay fixed at four epochs of 10,000 rows and 1,252 updates altogether. The voice substitutions remain active in epochs 1 and 3. In those epochs the new arm also substitutes 448 of the 480 earlier synthetic role examples. Original examples return in epochs 2 and 4. This changes the example mix and length-based batches. The comparison measures the whole substitution policy.

Each of 56 strings gets three different pairs with opposite role order and two controls. Across all strings there are 168 PM, 168 MP, 56 PP and 56 MM sentences. Training examples are frozen in data/augmentation/homonym.jsonl. The generator uses a fixed random order.

## Evaluation

The primary diagnostic has 24 held-out strings and 16 test frames per string. Eight strings are familiar mountain names which may occur elsewhere in training, including Everest. The other 16 spellings were checked against the local fine-tuning text, including prior variants. Pretraining data are not covered by that check. The templates and strings are shared within the test set. These are correlated stress tests. No score is evidence of general semantic understanding.

- Mixed means exact sentence accuracy on 192 sentences with one person and one mountain sharing a spelling. Both orders requires both versions of each of 96 pairs to be fully correct. Novel and landmark refer to the 128 and 64 mixed sentences respectively.
- Human false positive counts a mixed sentence if any prediction overlaps the human occurrence. Missed peak counts a mixed sentence if its exact mountain span is absent. The errors can overlap.
- PP and MM each contain 48 same-role sentences. There are 96 single-mention controls. The overall diagnostic contains 384 rows.
- The supplementary cue test is a post-hoc check with four more pairs per name. Each pair swaps two role nouns without moving the names in token order. Its 192 sentences are separate from the primary diagnostic. Cue pair requires both sentences to be correct.
- Natural F1 uses exact entity spans in 198 unchanged sentences, including the previously used 136 article and 62 travel examples. Treat this as development evidence. The historical seen-name breakdown in evaluate_round2.py predates these models and is not used here. Each reported mean gives all seeds equal weight.

## Local commands

Use requirements-encoder.txt. Frozen inputs and reports are included. Checkpoints are excluded. Training writes version-specific files. The viewer can be rebuilt without training.

```sh
python homonym_data.py
for seed in 42 17 73; do
  for version in voice homonym; do
    python train_encoder.py --"$version" --seed "$seed"
    if [ "$version" = voice ]; then python evaluate_voice.py voice "$seed"; fi
    python evaluate_homonym.py "$version" "$seed"
    python evaluate_cues.py "$version" "$seed"
  done
done
python summarize_homonym.py
python work/twins/render.py
python encoder_demo.py --homonym "Everest studied the glaciers of Everest."
```

## Measured percentages

| Metric | Voice | Homonym |
|---|---:|---:|
| mixed | 52.78% | 71.70% |
| both_orders | 40.97% | 58.33% |
| landmark | 71.35% | 80.21% |
| novel | 43.49% | 67.45% |
| human_false_positive | 8.68% | 8.33% |
| missed_peak | 37.85% | 18.75% |
| PM | 50.69% | 64.93% |
| MP | 54.86% | 78.47% |
| PP | 90.97% | 96.53% |
| MM | 99.31% | 100.00% |
| single | 99.65% | 100.00% |
| overall | 75.09% | 85.42% |
| cue_exact | 73.96% | 74.83% |
| cue_pair | 63.19% | 65.62% |
| precision | 90.78% | 86.77% |
| recall | 83.84% | 82.32% |
| f1 | 87.16% | 84.47% |
| articles | 85.71% | 83.79% |
| travel | 88.91% | 85.32% |
| original | 96.44% | 97.09% |
| challenge | 82.14% | 83.93% |
| people | 95.99% | 99.07% |

| Seed | Voice mixed | Homonym mixed | Voice natural F1 | Homonym natural F1 |
|---|---:|---:|---:|---:|
| 42 | 50.52% | 72.40% | 85.94% | 85.71% |
| 17 | 57.81% | 74.48% | 89.60% | 84.62% |
| 73 | 50.00% | 68.23% | 85.94% | 83.08% |
