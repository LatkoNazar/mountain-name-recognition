# When the same name refers to a person and a mountain

*An exploratory study of English mountain-name recognition with Ettin 68M*

## Abstract

In “Everest studied the glaciers of Everest,” only the second occurrence names a mountain. A tagger can identify that occurrence either by interpreting the sentence or by exploiting regularities in familiar names and sentence patterns. We tested how the predictions change when the same spelling has different roles within a sentence. We replaced 0, 64, 128, 256 or 448 training sentences during two of four epochs, keeping the number of parameter updates fixed. Across three seeds, the full intervention increased exact accuracy on 192 synthetic mixed-role sentences from 52.78% to 71.70%. It reduced missed mountain mentions by 19.10 percentage points but reduced false hits on people by only 0.35 points. Exact-span F1 on 198 natural sentences fell from 87.16% to 84.47%. No nonzero condition preserved mean natural F1 within the specified one-point tolerance. With 64 replacements, natural F1 fell by 1.36 points. On a separate set of 180 scientific excerpts the corresponding difference was −0.46 points (95% paired bootstrap interval −1.87 to +0.88). We retain Ettin with voice augmentation and zero homonym replacements for natural text. Appendix B compares the selected checkpoint with a linear-chain CRF.

## 1. Research question

We ask whether repeated-name training improves the decision at each occurrence while retaining accuracy on ordinary text. The annotation target is the complete name of a peak, volcano or range. People, parks, institutions and other non-target entities receive the same outside label as the rest of the sentence. We do not apply a list of prohibited surnames.

[Dai and Adel (2020)](https://aclanthology.org/2020.coling-main.343/) evaluated simple augmentation methods for named entity recognition. [Lin et al. (2020)](https://aclanthology.org/2020.emnlp-main.592/) examined how name regularity, mention coverage and context diversity influence generalization. We hold the spelling fixed within each diagnostic sentence and score two occurrences separately. This allows a model to fail even when it knows the spelling of every target.

Consider two held-out examples. Brackets show the reference spans. They were absent from the input.

> Velsaro studied the glaciers of [Velsaro].
> The glaciers of [Velsaro] were studied by Velsaro.

The first sentence labels only the second occurrence. The second reverses the order. A model that always marks the first occurrence can achieve 50% sentence accuracy on balanced mixed cases and 0% success on both orders together.

## 2. Data and training

### 2.1 From synthetic examples to scientific text

The shared training set contains 10,000 sentences. The first 5,000 comprise 1,634 legacy training records, 1,792 synthetic additions, 398 article excerpts, 285 first-round mining examples, 171 second-round hard cases, 240 synthetic contexts with additional peak names and 480 role examples. The other 5,000 are English sentences sampled from separate scientific papers indexed by [Europe PMC](https://europepmc.org/RestfulWebService). The latter comprise 2,500 positives and 2,500 screened negatives, with 2,615 labeled mentions and 240 distinct strings.

The scientific labels are silver annotations. Rules, candidate names, predictions from earlier models and selective review guided selection. Medical and institutional uses such as *Mount Fuji sign* illustrate why a string match alone can produce an incorrect label. The balanced training distribution does not estimate prevalence. Source identifiers, author credits, licenses and character intervals are retained in the accompanying records.

The following results motivated the study. Each F1 is computed from pooled mention counts within a seed, then averaged across seeds. Each row uses three runs. Early stages have different training budgets, so differences between rows cannot isolate the effect of adding a particular data source.

| Stage | Sentences | Steps | Article F1 | Travel F1 | Pooled F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| First mining pass | 4109 | 516 | 78.33 | 75.50 | 77.02 |
| Second mining pass | 4520 | 568 | 79.84 | 73.98 | 77.16 |
| Role pairs | 5000 | 628 | 78.32 | 75.00 | 76.79 |
| Scientific sentences | 10000 | 1252 | 85.45 | 84.90 | 85.20 |
| Voice baseline | 10000 | 1252 | 85.71 | 88.91 | 87.16 |
| 448 replacements | 10000 | 1252 | 83.79 | 85.32 | 84.47 |

The addition of 5,000 scientific sentences coincided with an 8.41-point gain in natural F1. It also nearly doubled the number of optimization steps. We checked whether this gain extended to mention spellings that remained absent from the labels.

| Training-label exposure | Mentions | Role pairs R | Scientific R | Voice R | 448 R |
| --- | ---: | ---: | ---: | ---: | ---: |
| Already labeled | 36 | 75.93 | 86.11 | 87.96 | 85.19 |
| First labeled in the 5,000 | 6 | 77.78 | 100.00 | 100.00 | 100.00 |
| Still absent | 24 | 80.56 | 77.78 | 73.61 | 73.61 |

R denotes exact mention recall in percent.

The three groups contain the same 66 natural mentions throughout. Matching uses case-folded token sequences. The 24 unmatched mentions span 24 distinct strings. The aggregate gain concentrated in mentions with labeled spellings. The small unmatched group provides little evidence for improved recall on unfamiliar spellings. Exposure during pretraining is unknown.

### 2.2 Intervention

The baseline already changes the actor or grammatical voice of 827 scientific sentences during epochs 1 and 3, drawing on 926 variants. Every experimental arm preserves these changes. We additionally replace a subset of the 480 older role examples in the same two epochs. In epochs 2 and 4 all original sentences return.

Each new spelling appears in three pairs with opposite person and mountain order, a sentence with two person mentions and a sentence with two mountain mentions. A placeholder marks each target occurrence before tokenization. For multiword targets the first word receives B-MOUNTAIN and subsequent words receive I-MOUNTAIN.

| Replacements | Distinct spellings¹ | Share of exposures | Epoch 1 B | Epoch 1 I | All-O sentences in epoch 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0.00% | 5914 | 4643 | 4563 |
| 64 | 8 | 0.32% | 5938 | 4619 | 4547 |
| 128 | 16 | 0.64% | 5959 | 4597 | 4534 |
| 256 | 32 | 1.28% | 6020 | 4548 | 4489 |
| 448 | 56 | 2.24% | 6087 | 4470 | 4446 |

¹ Distinct spellings used for the repeated-name intervention. Some may occur in other training contexts.

The subsets are nested. Each added block of eight names balances four template families. A row retained across conditions always replaces the same older row. The intervention therefore varies the number of spellings, the displaced examples and the mixture of token labels together. The 448 condition has 173 more B tags and 117 fewer all-O sentences than the baseline in epoch 1. It changes 2.24% of the 40,000 sentence presentations.

### 2.3 Model and optimization

All runs start from [jhu-clsp/ettin-encoder-68m](https://huggingface.co/jhu-clsp/ettin-encoder-68m), revision `ac19ae4bc51093b31c475665ac872a936d056cc2`. The token classifier has 68,408,835 parameters including the classification head. We split words and punctuation with the Unicode pattern `\w+|[^\w\s]`. Only the first subpiece of each token contributes to cross-entropy. The decoder treats an isolated I as the start of a mention. Character spans use zero-based half-open offsets.

We use AdamW with learning rate 0.00005, weight decay 0.01, 125 linear warmup steps followed by linear decay, gradient clipping at 1.0, BF16 autocast, batches of 32 and four epochs. All models finish 1,252 updates. We evaluate the final checkpoint. We match training seeds 42, 17 and 73 across conditions. The batch sampler groups by sequence length and shuffles batches, so equal seeds do not imply identical batch membership. The new fits ran on an NVIDIA GeForce RTX 3050 Laptop GPU.

## 3. Evaluation design

**Natural development set.** We combine 136 article sentences and 62 travel sentences, with 37 and 29 reference spans respectively. Of the 198 sentences, 140 have no target. An exact hit requires both boundaries. Micro F1 equals `2 TP / (2 TP + FP + FN)`. No normalized sentence or contiguous eight-token sequence in this set matched the reconstructed training mixture. We also checked supplied source identifiers and revisions. The older 27-item pilot was excluded because two URLs resolved to the same Wikivoyage revision. The 396-sentence legacy test is retained only as a regression check.

**Controlled diagnostic.** The primary subset contains 192 sentences with two occurrences in different roles, grouped into 96 order-reversal pairs. Exact accuracy requires the entire predicted set to equal the reference set. The test uses eight familiar mountain names and 16 invented spellings checked against local fine-tuning data. None of the 24 strings occurs in the new substitution list. A further 48 person-only repetitions, 48 mountain-only repetitions and 96 single mentions test shortcuts. A separate diagnostic exchanges role nouns while retaining name positions across 96 more pairs. Templates and names repeat across cases.

**Decision rule.** We knew the endpoint results before this sweep. Before running the three intermediate conditions, we recorded a local rule to maximize mixed-role accuracy among models no more than 1.00 percentage point below the baseline on mean natural F1. Ties favor fewer replacements. This is an exploratory engineering tolerance. The 198 sentences had already informed earlier modeling decisions.

**Uncertainty.** We report sample SD across seeds. For paired differences we use 10,000 percentile bootstrap replicates with random seed 41651. Natural sentences are resampled within genre. For the mixed diagnostic we resample whole names within the familiar and invented groups, retaining every associated sentence. The same resample is used for both models and all seeds. We recompute the metric within each seed and average before differencing. The intervals condition on these three fits and the template inventory. They do not adjust for selection or multiple comparisons.

## 4. Results

### 4.1 Natural text and repeated spellings

| Dose | F1 ± SD | Δ F1 | 95% interval | Mixed ± SD | Δ mixed | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 87.16 ± 2.11 | +0.00 | ref. | 52.78 ± 4.37 | +0.00 | ref. |
| 64 | 85.80 ± 2.25 | -1.36 | [-4.13, +1.29] | 65.45 ± 6.92 | +12.67 | [+9.72, +15.63] |
| 128 | 83.95 ± 1.35 | -3.21 | [-6.14, -0.63] | 68.06 ± 4.70 | +15.28 | [+12.15, +18.58] |
| 256 | 84.05 ± 2.04 | -3.11 | [-6.24, -0.24] | 71.01 ± 8.98 | +18.23 | [+15.28, +21.35] |
| 448 | 84.47 ± 1.32 | -2.69 | [-5.62, +0.26] | 71.70 ± 3.18 | +18.92 | [+15.97, +22.05] |

Values are percentages. SD is in percentage points. Brackets give descriptive 95% intervals for paired differences from baseline in percentage points. The sampled unit is a sentence for natural F1 and a name for mixed-role accuracy.

The rule retained the **baseline**. The eligibility floor was 86.16% natural F1. The highest mean mixed-role accuracy was 71.70%. The following seed-level results show how sensitive that comparison was to initialization and batch order.

| Dose | F1 at 42 | F1 at 17 | F1 at 73 | Mixed at 42 | Mixed at 17 | Mixed at 73 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 85.94 | 89.60 | 85.94 | 50.52 | 57.81 | 50.00 |
| 64 | 88.19 | 83.72 | 85.48 | 61.46 | 73.44 | 61.46 |
| 128 | 85.04 | 82.44 | 84.38 | 63.54 | 72.92 | 67.71 |
| 256 | 82.93 | 82.81 | 86.40 | 63.02 | 80.73 | 69.27 |
| 448 | 85.71 | 84.62 | 83.08 | 72.40 | 74.48 | 68.23 |

### 4.2 Which errors changed?

| Dose | Both orders | Invented names | Person hit ↓ | Peak miss ↓ | Person twice | Mountain twice | Cue pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 40.97 | 43.49 | 8.68 | 37.85 | 90.97 | 99.31 | 63.19 |
| 64 | 48.61 | 60.16 | 8.51 | 25.35 | 93.06 | 100.00 | 65.97 |
| 128 | 56.25 | 60.94 | 5.56 | 25.52 | 91.67 | 100.00 | 69.10 |
| 256 | 57.29 | 66.67 | 9.72 | 20.49 | 96.53 | 100.00 | 74.31 |
| 448 | 58.33 | 67.45 | 8.33 | 18.75 | 96.53 | 100.00 | 65.62 |

A **person hit** is any predicted span overlapping the human occurrence. A **peak miss** is the absence of the exact mountain span. A sentence may contribute to both. The control columns require the correct full set of spans. The cue test counts a pair only when both swapped sentences are exact.

At 256 replacements, mixed-role accuracy reached 71.01%. The person hit rate was 9.72%, compared with 8.68% at baseline. The peak miss rate fell from 37.85% to 20.49%. Scoring the two error types together would conceal that difference. At 448 replacements the gain on cue pairs was 2.43 points, much smaller than the improvement on the order-reversal pairs.

Across the three seeds and 198 natural sentences, the 64-replacement model corrected 6 previously incorrect sentence predictions and broke 8 previously exact ones. These are repeated measurements of the same sentences. The table shows the first two changes in each direction in stored order. Offsets are character intervals and ∅ means no span.

| Seed | Source and row | Reference | Baseline | Dose 64 |
| --- | ---: | ---: | ---: | ---: |
| 42 | [articles 25](https://en.wikipedia.org/wiki/Mount_Kosciuszko) | Mount Townsend [12,26) | Mount [12,17) | Mount Townsend [12,26) |
| 42 | [articles 121](https://doi.org/10.1038/s41598-020-73410-8) | ∅ | Perito Moreno [60,73) | ∅ |
| 42 | [articles 33](https://en.wikivoyage.org/wiki/Appalachian_Trail) | ∅ | ∅ | Daleville [16,25) |
| 17 | [travel 5](https://en.wikivoyage.org/wiki/Arches_National_Park) | ∅ | ∅ | Delicate Arch [75,88) |

### 4.3 Additional papers assessed after selection

We added this check after viewing the first intermediate run. We used seven Europe PMC queries and removed previously retained DOI and PMCID identifiers, including those in the cached earlier retrievals. Candidates were ordered by a deterministic hash within three lexical strata. We took 60 excerpts per stratum and at most one per paper. The resulting 180 papers belong to the same broad scientific domain as much of the training set. Their text was excluded from model fitting and from the decision rule.

The assistant read each excerpt and assigned 92 spans across 88 positive sentences. Before computing predictions we froze the text, spans and 37 flags covering ambiguous references, uncertain boundaries and extraction artifacts. We kept every sentence in the primary analysis. These labels have no independent human adjudication.

| Sample | N | Mentions | Baseline F1 | Dose 64 F1 | Δ F1 | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All papers | 180 | 92 | 79.23 | 78.77 | -0.46 | [-1.87, +0.88] |
| Unflagged | 143 | 62 | 80.78 | 81.61 | +0.84 | [-0.66, +2.38] |
| Feature cues | 60 | 38 | 75.11 | 73.64 | -1.47 | — |
| Named features | 60 | 53 | 83.20 | 83.59 | +0.39 | — |
| Terrain vocabulary | 60 | 1 | 0.00 | 0.00 | +0.00 | — |

| Dose | Precision | Recall | F1 at 42 | F1 at 17 | F1 at 73 | Mean F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 72.27 | 87.68 | 80.60 | 78.82 | 78.26 | 79.23 |
| 64 | 72.29 | 86.59 | 80.20 | 77.88 | 78.22 | 78.77 |

Since zero won the development comparison, the closest nonzero arm by mean natural F1 was evaluated as a secondary check only. The paired change was -0.46 points on all papers and +0.84 after omitting flagged cases. Intervals use 10,000 resamples of papers within strata. Only 1 reference mention occurs in the terrain stratum, so its F1 is particularly unstable.

## 5. Limitations and next experiment

The clearest change is a lower rate of missed peaks in constructed sentences. A repeated spelling alone is not a sufficient reason to label a mountain, and success on these templates cannot establish that a model has acquired general semantic role knowledge. The natural data contain few target mentions, evaluation has been repeated, and earlier models helped select some of the training labels. The supplemental check samples cue-rich scientific sentences and includes difficult geographical modifiers. Its distribution differs from a random stream of text.

A follow-up should independently randomize which names enter each dose and which older examples they displace. Keeping the number of distinct names constant while varying repetition frequency would separate two mechanisms that vary together here. Before the next model comparison, two annotators should independently mark a fresh set of complete documents, resolve disagreements about geographic modifiers and institutional names, and freeze an evaluation split by document. Report span agreement before adjudication.

## Reproducibility

The [training script](train.py) reproduces the selected zero-dose run from the [frozen corpus](data/mountain-ner.jsonl). It checks all four ordered input hashes before optimization. See the [dataset card](https://huggingface.co/datasets/LatkoNazar/mountain-name-recognition) for attribution and annotation limits. The [original study at its pinned commit](https://github.com/LatkoNazar/mountain-name-recognition/tree/dc1bdf577212e118db0372ec029ceffe136b0ee9/research/dose_v1) preserves the other dose conditions, protocol, replacement manifests and run logs. The two endpoints reuse earlier runs. Nine intermediate runs were newly trained. No checkpoint was selected on the supplemental set.

| Dose | Seed | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 42 | 0.174160 | 0.004954 | 0.000571 | 0.000139 | 100.5 |
| 0 | 17 | 0.164861 | 0.005677 | 0.001027 | 0.000191 | 111.3 |
| 0 | 73 | 0.142570 | 0.004653 | 0.001153 | 0.000163 | 103.9 |
| 64 | 42 | 0.173876 | 0.004503 | 0.000721 | 0.000151 | 99.5 |
| 64 | 17 | 0.165864 | 0.005098 | 0.000683 | 0.000139 | 105.6 |
| 64 | 73 | 0.144744 | 0.004825 | 0.001097 | 0.000145 | 109.3 |
| 128 | 42 | 0.173056 | 0.004233 | 0.000786 | 0.000126 | 99.1 |
| 128 | 17 | 0.167095 | 0.005585 | 0.000862 | 0.000139 | 99.2 |
| 128 | 73 | 0.144467 | 0.003292 | 0.000768 | 0.000144 | 103.6 |
| 256 | 42 | 0.172306 | 0.004329 | 0.000645 | 0.000193 | 106.4 |
| 256 | 17 | 0.166200 | 0.005597 | 0.000832 | 0.000161 | 101.7 |
| 256 | 73 | 0.146470 | 0.004227 | 0.000695 | 0.000115 | 98.8 |
| 448 | 42 | 0.173514 | 0.005464 | 0.000832 | 0.000138 | 99.0 |
| 448 | 17 | 0.173119 | 0.007228 | 0.000953 | 0.000138 | 107.1 |
| 448 | 73 | 0.148318 | 0.004939 | 0.000887 | 0.000127 | 107.7 |

Loss is the arithmetic mean of batch cross-entropies in each epoch. Timing covers the training loop. No validation loss curve was recorded. Losses across different mixtures are not directly comparable measures of generalization.

## Appendix A. Selecting one checkpoint for local inference

After the three-seed study we compared 21 deployment candidates on the same 198 development sentences. We included the scientific corpus without voice augmentation (R), the voice baseline (V) and voice with 64 replacements (H). For each family we scored seeds 42, 17 and 73 individually. For each group below we also averaged corresponding weights or averaged raw token logits before decoding. All members had equal weight. The checkpoint choice maximized exact micro F1, with fewer forward passes and then higher recall as tie breakers. We used no S1 score in this calculation. S1 results were already known.

| Group | 42 F1 | 17 F1 | 73 F1 | Mean logits F1 | Mean weights F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V | 85.94 | 89.60 | 85.94 | 85.94 | 75.41 |
| R | 87.02 | 83.08 | 85.50 | 86.15 | 80.31 |
| H | 88.19 | 83.72 | 85.48 | 88.00 | 80.99 |
| R + V | — | — | — | 87.50 | 76.19 |
| V + H | — | — | — | 88.71 | 75.41 |
| R + V + H | — | — | — | 88.19 | 78.40 |

V at seed 17 won with 56 correct predictions, 3 extras and 10 misses (94.92% precision, 84.85% recall). The six-model V + H ensemble found one fewer mention with the same number of extras. Averaging parameters underperformed averaging logits in every group. Selecting the best seed makes 89.60% an optimistic development score. The three-seed estimate for V remains 87.16%.

On S1 the selected checkpoint returned 80 correct spans, 31 extras and 12 misses (72.07% precision, 86.96% recall, 78.82% F1). It produced false alarms in 23 of 92 sentences without a labeled mountain. The main difference between the two samples was precision. Label uncertainty and the different sampling schemes prevent attributing this gap to a single cause.

The exported weights match the original checkpoint byte for byte. CPU inference reproduced all 378 saved lists of offsets. In a separate smoke test the checkpoint marked “Nazar” in “Nazar arrived in Paris.” as a mountain. This example illustrates a remaining failure mode and is excluded from both scores.

## Appendix B. Linear-chain CRF comparison

In the dose study, “baseline” means zero homonym replacements in Ettin. This appendix adds a separate [CRF reference](experiments/crf.py) after model selection. We fit one conditional random field using the concatenation of the four ordered training passes (40,000 sequences including repeats). Repeated examples receive repeated weight. The CRF uses lowercased word identities, capitalization, character types, a two-token window on each side, three-character prefixes and suffixes, and sentence boundaries. We used CRFsuite with L1 coefficient 0.05, L2 coefficient 0.08, all possible transitions and a maximum of 120 iterations.

Scoring requires identical start and end offsets. Both systems use the same Unicode tokenization and evaluation sentences. We count multiple occurrences independently. The table compares one selected Ettin model with one CRF fit. It does not estimate variability over training seeds.

| Split | Model | Correct | Extra | Missed | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Development (198) | CRF | 53 | 4 | 13 | 92.98% | 80.30% | 86.18% |
| Development (198) | Ettin 68M | 56 | 3 | 10 | 94.92% | 84.85% | 89.60% |
| Scientific excerpts (180) | CRF | 80 | 34 | 12 | 70.18% | 86.96% | 77.67% |
| Scientific excerpts (180) | Ettin 68M | 80 | 31 | 12 | 72.07% | 86.96% | 78.82% |

On the scientific excerpts the two systems found the same number of correct mentions. Ettin produced three fewer extra predictions. The small difference and prior inspection of both samples limit conclusions about generalization. The development result favors Ettin in part because we used that set to select the checkpoint.

Run `python -m experiments.evaluate --crf --verify` to refit the CRF and compare its outputs with [saved spans](experiments/crf.json). After training Ettin, `python -m experiments.evaluate` scores the current checkpoint. Add `--verify` to require exact agreement with the [selected checkpoint](experiments/ettin.json). Each file follows the original row order within the validation and supplementary splits.
