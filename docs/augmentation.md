# Extra training data for mountain NER

Run from the repository root with Python and python-crfsuite installed.

```bash
python augment.py
python train.py --augmented
python -m pytest -q
```

The baseline command and default inference model are unchanged. To try the second model, call
`recognize(text, MODEL.with_name("augmented_mountain.crfsuite"))` after importing both names from inference.

The name list comes from [Natural Earth 1:10m elevation points](https://github.com/nvkelso/natural-earth-vector/blob/master/geojson/ne_10m_geography_regions_elevation_points.geojson).
The snapshot keeps distinct nonempty English names classified as mountain, excluding slash-separated labels and trailing apostrophes. The generator adds a short Carpathian list. Only the names are geographic data. All sentences are fictional English templates. Each entity has zero-based Unicode character offsets with an exclusive end.

The generator skips normalized names present in test annotations, including common Mount prefix variants. The trainer rejects token duplicates against the full baseline corpus. Different aliases can still refer to the same peak. The 396 original test sequences remain fixed. Test labels were used for exclusion, so the comparison is exploratory.

| Training set | Sentences | Precision | Recall | F1 | Unseen mentions found |
|---|---:|---:|---:|---:|---:|
| Original | 1634 | 96.64% | 91.27% | 93.88% | 26/34 |
| With extra data | 3426 | 96.00% | 95.24% | 95.62% | 29/34 |

The extension contains 1242 single-name sentences, 310 two-name sentences and 240 negatives. It covers 621 distinct token-normalized names, 596 new to the corpus. Templates repeat and the negative examples cover a limited set of institutions and addresses. Evaluate independently on natural text before drawing conclusions about real-world performance.
