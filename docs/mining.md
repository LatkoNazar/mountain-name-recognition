# Mining English mountain mentions

The frozen ettin-articles checkpoint screened 4,188 English sentences from CC BY abstracts indexed by Europe PMC and 2,601 from English Wikivoyage. Scientific queries covered mountains, peaks, volcanoes, glaciers, climbing and national parks. A separate selection of Wikivoyage destinations was reserved for evaluation before mining. The reference model had already used the previous article training split. Neither previous test fold nor the travel test was used for training. Names can recur across folds.

The training extension contains one sentence per source. The field mined_predictions records the old model output. Only entities supplies the target, with exclusive end offsets in Unicode code points. Inputs consist of the sentence text alone. We selected 105 negatives where a nonempty prediction was judged spurious in context. Of 180 positives, 61 received explicit name annotations and 119 were screened using predicted names and rules, so some are weak labels. This includes 20 complete misses and 14 further sentences with a changed span set. The two groups contain 136 unique surface names in 193 annotated mentions across the positives. No independent human adjudication.

Examples exclude names embedded only in parks, businesses, stations and transport services. Volcanoes, peaks and mountain ranges count. Annotations by an AI assistant are subject to boundary and category errors. Source and authors fields credit each original article. CC BY scientific excerpts link to the article via DOI. For Wikivoyage excerpts, the source links to contributor history and revision gives the version path. Cleaned and annotated collections shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), preserving upstream attribution. See articles.md and natural.md for earlier folds.

Run from the repository root after installing requirements-encoder.txt. The four checkpoints use identical pretrained weights, seed 42, batch size 32, four epochs and a linear learning rate schedule. The number of optimizer updates differs with corpus size. Each training command overwrites only its own checkpoint.

```bash
python train_encoder.py --articles
python train_encoder.py --mining pos
python train_encoder.py --mining neg
python train_encoder.py --mining both
python evaluate_mining.py
python encoder_demo.py --mining both "We climbed Mont Blanc."
```

The comparison needs all four checkpoints. Results record exact mention scoring and false alarms per negative sentence. Error indices refer to the order inside the test fold, with exclusive token offsets. These are exploratory estimates on selected texts using a single seed.

The travel test contains 62 examples (29 mentions, 37 negative sentences) selected for mountain-related vocabulary from additional travel articles. Only one example per article was retained and redirects were checked. It measures a selected slice of travel writing. The original, pilot and article folds remain unchanged. Use the raw counts when pooling folds. For a standalone checkpoint archive run encoder_demo.py with the matching --mining variant.
