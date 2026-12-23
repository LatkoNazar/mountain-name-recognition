# Second mining round

Train pairs share seeds 42, 17 and 73, the pinned Ettin pretrained checkpoint, batch size 32 and four epochs. Each model is independently fine-tuned. The original seed 42 run was reused. Differences in data volume change the number of optimizer steps. Results measure the joint intervention and do not isolate each component. For training use the project root and requirements-encoder.txt.

```bash
for seed in 42 17 73; do
  python train_encoder.py --mining both --seed "$seed"
  python train_encoder.py --round2 --seed "$seed"
  python evaluate_round2.py --version mined-both --seed "$seed"
  python evaluate_round2.py --version round2 --seed "$seed"
done
python evaluate_round2.py
python contrast_probe.py
python encoder_demo.py --round2 "We climbed Mont Blanc."
```

The second extension includes 240 synthetic English sentences based on mountain and peak records from [GeoNames](https://www.geonames.org/), CC BY 4.0. The selected names did not appear as labeled spans in the previous training split. Rarity in the wider world or pretraining corpus is unknown. The first-round seed 42 model screened 4,288 English sentences from CC BY abstracts indexed by Europe PMC and 1,155 synthetic contexts with GeoNames populated places. Selected 25 negative and 22 positive scientific sentences plus 124 negative settlement contexts. Place descriptions are fictional. Scientific author lists and DOI links in hard2.jsonl credit the individual sources. Sentence formatting was cleaned and character offsets added. Assistant labels have no independent human review. See mining.md, natural.md and articles.md for upstream data and licensing details.

Primary metric is micro exact-span F1 on the same 136 article and 62 travel examples pooled within seed. Then compute the mean and sample SD across seeds. The old pilot is excluded due to a redirect shared with training. Unseen means no case-folded, token-normalized exact labeled span in either training fold. Aliases, partial matches and pretraining exposure remain possible. Gold mentions are counted once per seed. Each split has a small number of entities.

Name probe uses 40 names per length per group across two shared contexts. Novel real names and generated syllables were checked against both supervised vocabularies. Names in the familiar group occur in both. Results use exact mention recall. The additional contrast probe uses the same 120 generated names with five short templates. A correct answer must match the entire list of character spans. A village or school is a negative. Capitalization, context and spelling are cues. These are deliberately simple diagnostics, not independent natural text or proof of semantic understanding.

Run python people_probe.py to reproduce the substitution test on 12 names across four sentence frames. The climbing-object and summit frames treat a name as a hypothetical peak. Subject and meeting frames use the same strings as people. Results store character offsets, not a geography lookup. In the standard seed 42 checkpoint even the subject in “Nazar Latko climbed Mont Blanc.” received the mountain label.
