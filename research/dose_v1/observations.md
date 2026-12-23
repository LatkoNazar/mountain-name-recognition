# Lab notebook • English mountain mention recognition

The earlier phases below are reconstructed from local reports. New D1 runs have fit and evaluation timestamps in events.jsonl. This ledger separates observations from interpretations. Original reports and disagreements remain available. Never compare pilot F1 directly with a score on the larger natural set.

## A. Data and supervision

One tag set throughout the encoder experiments: O, B-MOUNTAIN, I-MOUNTAIN. A positive entity is a named peak, volcano or range. Mentions of a park, university or disease alone are negatives. The underlying data contain English text. Character offsets are zero-based and half-open. The input tokens are word sequences and separate punctuation. The model computes cross-entropy on the first subpiece of each token, with continuation pieces, padding and special tokens ignored. Exact entity boundaries matter. The downstream decoder reconstructs spans and applies no person-name blacklist. The decoder in inference.py treats an isolated I as the start of a new mention.

Legacy data contained 2,033 records before three duplicates were dropped. Normalized text was deterministically hashed into 1,634 training and 396 evaluation sentences. The latter includes repeated name spellings and synthetic style. It is a regression check, not a realistic deployment estimate. The 27-item pilot is retired from selection. The pilot Mount Kilimanjaro page and the training Kilimanjaro National Park link both resolved to revision 5344350. See redirects.json for direction. No matching page revision was found for the main 198.

## B. Chronology of evidence

1. CRF. Adding 1,792 synthetic records moved F1 on the 396-sentence legacy fold from 93.88% to 95.62%. Including 31 more pilot training examples moved it to 94.40%. CRF scores are single runs. The initial encoder obtained 96.85% on that fold but 33.55% on the 136 article sentences. Strong in-domain performance did not transfer reliably.
2. Training distribution. The first Ettin article comparison added either 95 positive examples or all 398 examples. Article F1 was 33.55%, 52.63%, and 71.05% respectively. Training volume and optimizer steps also changed. These historical encoder reports carry a default seed assumption when their JSON omits it. See history_runs.csv.
3. First mining pass. The 285 additional rows contain 180 positives and 105 negatives selected after inference on abstracts and travel text. The negative-only arm added fewer examples but improved pooled F1 more than positive-only in the single-seed comparison. Both arms together reached 75.38% on seed 42. Some annotations are weak. This design does not identify an optimal positive ratio.
4. Further mining. Adding 171 hard examples and 240 synthesized examples using additional peak names took three-seed pooled F1 from 77.02% to 77.16%. Mean precision rose from 77.81% to 78.69%, recall slipped from 76.26% to 75.76%. These name strings were new to the previous labeled training partition. Global rarity is unknown.
5. Role pairs. The 480 synthetic sentences varied subjects, passive clauses and names in separate contexts. Exact sentence accuracy on the 108-item role diagnostic rose from 249/324 to 311/324 predictions summed over three seeds. The inputs are repeated across seeds. Pooled F1 moved from 77.16% to 76.79%. The intentionally ambiguous object form was omitted from accuracy. A context like “They climbed Nazar” does not specify the real-world referent.
6. Scientific language. One sentence per 5,000 CC BY papers was selected from Europe PMC. Half were annotated as negative. Rules, previous models and selective review yielded silver labels. Training volume doubled and updates rose from 628 to 1,252. Three-seed F1 moved from 76.79% to 85.20%, less than the impression from seed 42 alone. Extra exposure, lexical coverage and domain adaptation remain confounded.
7. Voice and agent. At fixed step count 926 variants of 827 source sentences rotated in epochs 1 and 3. Pooled F1 rose from 85.20% to 87.16% and precision from 86.07% to 90.78%. Recall moved from 84.34% to 83.84%. Earlier paired diagnostics are synthetic, role substitutions may change factual meaning and the names of inserted actors are fictional.
8. Repeated spellings. A full 448 substitutions were tested in the same two epochs. Mean mixed-role sentence accuracy rose from 52.78% to 71.70%. Natural F1 fell from 87.16% to 84.47%. Mixed-sentence peak misses fell from 37.85% to 18.75%, while overlap with a human mention changed from 8.68% to 8.33%. The biggest change concerned recovery of mountains. The post-hoc noun-swap test gained much less. This motivated the smaller D1 substitutions, not a claim of semantic understanding.

## C. Post-hoc checks

- Before the 5,000 scientific rows, 36 of 66 natural gold mentions were already represented by a token-normalized label in training. Six more gained an exact label match. Twenty-four remained unmatched. For these fixed groups recall shifted from 75.93% to 86.11%, 77.78% to 100%, and 80.56% to 77.78% respectively. The last group reached 73.61% under voice and full repeated-name augmentation. These small strata are descriptive. Base encoder pretraining and aliases are not covered. See coverage_mentions.csv.
- Across D1 arms no additional complete gold spelling was introduced. Epochs 2 and 4 are identical before shuffling. In epoch 1 the 448-row arm contains 173 extra B tags, 173 fewer I tags and 117 fewer all-O sentences than the baseline. The same optimization budget still changes token composition, lexical variety and batch grouping. The mean train loss is the unweighted average of batch losses, not token-weighted likelihood.
- The supplemental S1 reading was added after the first intermediate result. The sample and ambiguity decisions were frozen before S1 inference. This is within-domain evidence. It is not independently adjudicated. Repeated development evaluations, unseen pretraining overlap, an English-only sample and only three training seeds limit inference.

## D1 decision and S1 follow-up

All nine new fits completed. Across seeds 42, 17 and 73 the baseline scored 87.16 natural F1. The closest alternative (64) scored 85.80, missing the one-point tolerance by 0.36 points. Mixed-role exact accuracy rose from 52.78% to 65.45% at 64 and 71.70% at 448. At 448 most of the shift was in recovering peaks. Person false hits fell by just 0.35 points.

The 64-versus-zero difference on S1 was −0.46 F1 points across 180 papers and +0.84 across 143 unflagged papers. Both intervals include zero. Keep the baseline. Adjudicate the flagged cases independently before interpreting the direction of the difference.

## Local release

Of 21 development candidates, voice seed 17 ranked first (89.60 F1). The best ensemble required six passes for 88.71. On the previously examined S1 set the selected model scored 78.82. It falsely tagged Nazar in a separate smoke test. The final directory records the selection protocol, predictions, errors and checkpoint hashes. CPU reproduction matched every saved span.
