# Mountain NER experiment archive

Start with [the paper](paper.md), [the dated event log](events.jsonl) and [the research notebook](observations.md). All scripts run from the repository root. This is a local exploratory record. No model was deployed or pushed.

The GitHub snapshot omits local console logs, completion flags and model binaries. The event ledger and epoch tables retain the recorded measurements. The separate archive contains the log files and checksums.

## What is frozen

- [D1 protocol](protocol.md) records the decision rule fixed before measuring the intermediate configurations. The 0 and 448 endpoints were known. The sweep consists of 15 fits with nine new runs. The event log covers new runs only.
- [S1 protocol](secondary.md) records the supplementary study added after seeing 64/42. The [lock](secondary_lock.json) includes timestamps and file digests for the annotations prior to inference. The [evaluation](secondary_evaluation.json) identifies the D1 results used to choose the comparison. These are local records, not a public preregistration.
- [Environment](environment.json) stores the observed library versions, GPU, pretrained files and hashes of training data and code. Git HEAD alone cannot reconstruct the work because local changes were uncommitted. The bundled code is the snapshot. [Weights](weights.csv) records file digests. Model weights and the original raw search caches are omitted.
- [Exposures](epoch_inputs.csv) describes the actual sequence of rows before length sorting for every epoch. Hash input is one JSON serialization of the word and tag lists per line with UTF-8 and a trailing LF. [Replacement map](replacement_map.csv) gives zero-based original training slots and source rows. The same mapping is reused across doses.

## Reading the tables

| File | Unit |
|---|---|
| [runs.csv](runs.csv) | One dose and seed. F1, precision, recall and accuracy are fractions. Counts are absolute. |
| [epochs.csv](epochs.csv) | One epoch. Missing endpoint times were not logged by the historical trainer. |
| [averages.csv](averages.csv) | Mean and sample SD over seeds. Columns ending in pp are percentage points. |
| [paired.csv](paired.csv) | Within-seed differences and paired percentile intervals vs zero. |
| [natural_predictions.csv](natural_predictions.csv) | One natural sentence per fit, with source and span-level errors. |
| [controlled_predictions.csv](controlled_predictions.csv) | All 384 primary probe and 192 cue-test inputs per fit. Gold and prediction contain zero-based half-open character offsets. |
| [coverage.csv](coverage.csv) | Matched recall across three fixed vocabulary strata. |
| [coverage_mentions.csv](coverage_mentions.csv) | Individual labeled mentions and exact hits for four historical arms. |
| [history_runs.csv](history_runs.csv) | 26 historical fits. Six reused endpoint fits appear here and in runs.csv. Do not count them twice. |
| [history.csv](history.csv) | Earlier stages. Isolated legacy scores use different denominators. |
| [secondary.jsonl](secondary.jsonl) | S1 annotations, flags, authors, license, DOI and PMCID. |
| [secondary_predictions.csv](secondary_predictions.csv) | One S1 sentence per condition and seed. |
| [secondary_summary.json](secondary_summary.json) | All S1 scores, sensitivity and per-seed counts. |

In the natural and supplemental tables, exact means every predicted span matches the reference set. The original results files use token offsets for the article and travel folds. Precision and recall in this report count mentions. In repeated-name cases P is a person, M is a mountain. Mixed is the exact sentence rate on PM and MP. Both orders requires the entire reversal pair to pass. Novel means absence of the spelling from local fine-tuning text, not necessarily from pretraining. Diagnostic annotations describe fictional scenarios only.

## Rebuild the analysis without models

Use Python 3.12 and NumPy. Retain an untouched copy of the archive. Check the supplied digests before regenerating files.

```sh
if [ -f SHA256SUMS ]; then sha256sum -c SHA256SUMS; fi
python study_history.py
OPENBLAS_NUM_THREADS=1 python dose_report.py
OPENBLAS_NUM_THREADS=1 python secondary_eval.py --summarize
python study_markdown.py
```

The report scripts use the archived results, including the file of previously seen labels. The tests and training additionally need the packages in requirements-encoder.txt and pytest. The setup used NumPy 2.5.5. Analyze all seeds with the same software. Floating point reductions can differ across platforms.

## Refit in a separate working copy

The local runner resumes by skipping existing fits and completed evaluations. For a fresh sweep, use a separate directory with the source, data, baseline reports and protocol. Keep new outputs apart from existing results. The standalone commands below demonstrate a single fit. Replace 64 and 42 with the required dose and seed. Reuse the held-out data only for a reproducibility check.

```sh
python train_encoder.py --dose 64 --seed 42
python dose_eval.py dose64 42
python -m pytest -q tests/test_dose.py tests/test_homonym.py tests/test_voice.py
```

The old endpoints use --voice and --homonym, respectively. Model report paths use the unnumbered suffix for seed 42. The multi-fit command is `python run_doses.py` with an optional local path to the pinned pretrained model. The training runner writes local state. GPU determinism is not guaranteed. Future studies should get a new ID, protocol, data snapshot and output directory.

## Provenance and redistribution

The archive includes cleaned and labeled excerpts and synthetic transformations. Original authors, revision IDs, source URLs and license fields are kept with the relevant data. See docs/articles.md, docs/natural.md, docs/mining.md, docs/round_two.md and docs/real5000.md. Refer to each underlying CC BY paper and retain credit. Wikimedia excerpts are subject to the source terms including CC BY-SA. Check legacy data provenance and redistribution terms before releasing a public bundle. Earlier query dumps are not required to reproduce scoring. API results are mutable. The fixed secondary sample, prior identifier exclusions and query scripts document sampling. Re-fetching later may return different material.
