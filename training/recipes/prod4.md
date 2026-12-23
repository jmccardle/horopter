# prod4: the next trunk data (built, not trained)

`prod4` is the [beta-3](beta3.md) data with label fixes from a pipeline review in December 2026. No released model was trained on it. The beta-2 and beta-3 builders still reproduce the data those releases were trained on.

## What changes against prod3

| fix | beta-3 | prod4 |
|---|---|---|
| Mismatch topics | Questions that fit every state of their kind (all generated-policy questions, the ShARC 4-way question) were also asked of another state of that kind and trained as "unrelated". About 8% of all mismatch labels in the run were wrong. | Such questions carry a topic, and the trainer never asks them of a donor with the same topic. Donors of other topics stay. |
| ShARC "irrelevant" rows | 1,256 rows (listed twice) trained the 4-way question as *related* to a rule that does not address it. | No relevance label on those questions. They are not labelled "unrelated" either: `abstain.p` includes p(unrelated), so a correct "irrelevant" answer would then come with a high abstention. |
| ShARC rules that share a question | A user question could be called unrelated to a second rule that does address it. | Those rules are one document group. |
| Counterfactual pairs | 196 pairs. In 52 the edited text lost or gained a field label (such as the whole `Question:` line). 164 original sides were already in the production selection with softer targets. | 174 rows. The broken pairs and the repeated originals are out. Generic questions keep their flag. |
| check2 dev split | 30 held-out policies from 3 of 30 domains. | One policy in ten of every domain. The bench overlap check also covers case texts and fields. |

The new check2 dev policies were in the beta-3 training data, so use `check_dev_v3s.jsonl` only for models trained on `prod4`.

## Build (CPU, about a minute)

```bash
python training/data/check_v2_data.py assemble --split stratified --tag v3s --bench bench.jsonl
python training/data/build_prod4.py --bench bench.jsonl --sharc sharc_train.json
python training/check_prod4.py --prod $HOROPTER_DATA/data/v3/prod4                      # must report 0 wrong labels
python training/check_prod4.py --prod $HOROPTER_DATA/data/v3/prod4 --ignore_topics 1    # what beta-3's trainer would draw
```

## Training

The beta-2 and beta-3 command with `--prod .../prod4` and a step count that covers the data:

```bash
--mix 87473:1722:4926:6149 --total_steps 100270 --split_oom 1
```

- Beta-3 kept beta-1's 86,900 steps, so its typed stream covered 86% of an epoch. These counts give typed one epoch, roles two, conflict one and evidence one. That is 15% more steps, so a comparison with beta-3 also needs a control for steps.
- `--split_oom 1` redoes a roles, conflict or evidence batch that does not fit in GPU memory one pack at a time. The beta-3 1B run dropped two such batches.

## Adapters and abstention head

These can be tried on the released trunks first.

- `train_adapter.py` now holds out whole groups for its dev split. The old split took the last rows, and for the `check` data every dev row shared its policy with training rows. `--dev_split tail` restores it.
- `--stance_undet free` (`train_adapter.py`, `train_evidence.py`) supervises support against the rest, and leaves the split between refute and undetermined to the trunk. The beta adapters were trained towards undetermined = 0.
- `--max_state 2048` trains a family adapter at the window it is served with (the default is 512).
- `fit_abstain_head.py fit --objective served` fits the served form, max(head, p_unrelated). On the beta-3 features it changes little: AURC on a25_test is equal at both sizes, and recall of mismatched questions at 5% false abstention rises from 60.8 to 62.5% (0.4B) and from 65.9 to 67.2% (1B).

## Gate

Compare with `eval/e37_score.py --compare new,old` and `eval/e40_score.py --compare new,old`, which give paired 95% intervals. JevBench (72 and 111 items), JF100 (100) and ConditionalQA (95) only resolve differences of about 6 to 10 points.
