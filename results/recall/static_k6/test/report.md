# Delayed key-value recall, trained with six slots only: test set

3 of 3 planned runs are scored, on 12,000 documents. Built by `python -m recall.analyze --study static_k6 --split test` from saved predictions. Intervals are 95% bootstrap intervals over documents within each load. They do not include the spread between seeds, which is listed separately.

![figure](figure.png)

## Recall by arm

Percent of questions answered with the right token, no cue. Mean over the loads 2, 4, 8, 16, up to four questions per document, every document counted once. K is the number of slots before the question. One model per arm and seed serves all budgets.

| access | arm | seeds | K=6 | K=12, not trained | 95% CI at K=6 | per seed at K=6 | answer NLL | answer is a value of the document |
|---|---|---|---|---|---|---|---|---|
| state | C | 1 | 60.61 | 38.07 | [60.2, 61.0] | 60.6 | 1.57 | 88.97 |
| state | R | 1 | 76.30 | 53.23 | [75.9, 76.7] | 76.3 | 0.81 | 97.34 |
| state | StepDecay | 1 | 68.77 | 21.04 | [68.4, 69.2] | 68.8 | 1.17 | 93.09 |

## Paired differences

| access | difference | K | seeds | recall, points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents | answer NLL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | 6 | 1 | 15.69 | [15.2, 16.2] | +15.7 | – | 3839 | 605 | 8000 | -0.76 [-0.78, -0.75] |
| state | StepDecay − C | 6 | 1 | 8.16 | [7.7, 8.7] | +8.2 | – | 2844 | 1038 | 8000 | -0.40 [-0.42, -0.39] |
| state | StepDecay − R | 6 | 1 | -7.53 | [-8.0, -7.0] | -7.5 | – | 1035 | 2709 | 8000 | +0.36 [0.35, 0.38] |

## Cues, K=6

The target question alone. A cue names a key before the records and never its value. A wrong cue names another key.

| access | arm | seeds | no cue | cue | wrong cue | cue − no cue | no cue, filled to 32 records | cue, filled to 32 records |
|---|---|---|---|---|---|---|---|---|
| state | C | 1 | 60.71 | 99.96 | 1.46 | +39.2 [38.4, 40.1] | 60.49 | 99.98 |
| state | R | 1 | 76.02 | 99.91 | 48.31 | +23.9 [23.1, 24.7] | 75.59 | 99.85 |
| state | StepDecay | 1 | 68.91 | 100.00 | 6.78 | +31.1 [30.3, 31.9] | 68.85 | 99.98 |

## Does the answer follow the memory? K=6

The edited world is the same document with one value replaced. The last two columns compare the memory of another document of the same load with the intact one.

| access | arm | seeds | edited fact right in both worlds | answers the old value in the edited world | other fact right in both worlds | memory of another document | intact memory |
|---|---|---|---|---|---|---|---|
| state | C | 1 | 49.91 | 0.09 | 55.53 | 0.39 | 60.71 |
| state | R | 1 | 69.40 | 0.01 | 73.14 | 0.41 | 76.02 |
| state | StepDecay | 1 | 59.43 | 0.06 | 64.79 | 0.35 | 68.91 |

## Weights of one rule run with another

The trained weights stay, only the carry changes at test time.

| access | arm | run with the rule of | seeds | K=6 |
|---|---|---|---|---|
| state | C | R | 1 | 65.75 |
| state | C | StepDecay | 1 | 62.84 |
| state | C | First | 1 | 61.18 |
| state | R | C | 1 | 0.03 |
| state | R | StepDecay | 1 | 5.12 |
| state | R | First | 1 | 0.03 |
| state | StepDecay | C | 1 | 0.51 |
| state | StepDecay | R | 1 | 66.18 |
| state | StepDecay | First | 1 | 1.94 |

## Which updates know about the document?

A test-time intervention. The update is what a transition adds to the part of the state that its rule carries over. Here it is replaced by its mean over the documents of the batch, which says nothing about a single one. Target question alone in delayed recall.

| access | arm | seeds | as trained, K=6 | mean updates, K=6 | mean updates − as trained, K=6 |
|---|---|---|---|---|---|
| state | C | 1 | 60.71 | 0.54 | -60.2 [-61.0, -59.3] |
| state | R | 1 | 76.02 | 68.69 | -7.3 [-8.1, -6.6] |
| state | StepDecay | 1 | 68.91 | 0.49 | -68.4 [-69.3, -67.6] |

## What do the transitions do to the part of the state that is special to the document?

That part is the difference from the mean over the batch. The cosine compares it with the one in slot 1. The size of the update is relative to the part that is already in the state: near 0 it leaves the memory alone. For C the update is the whole next state. Medians over documents, K=6.

| access | arm | seeds | cosine with slot 1, at slots 2 to 6 | size of the update, after slots 1 to 5 |
|---|---|---|---|---|
| state | C | 1 | 0.69 / 0.67 / 0.63 / 0.60 / 0.56 | 3.40 / 0.94 / 1.03 / 1.01 / 1.01 |
| state | R | 1 | 0.85 / 0.85 / 0.85 / 0.84 / 0.82 | 1.53 / 0.02 / 0.02 / 0.03 / 0.11 |
| state | StepDecay | 1 | 0.80 / 0.80 / 0.76 / 0.67 / 0.62 | 2.71 / 0.02 / 0.08 / 4.31 / 0.37 |

## Runs

| access | arm | seed | status | precision | device | commit | validation score by epoch | chosen epoch | updates | hours | peak memory, GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | fe28894 | 50.7 / 55.9 / 59.4 | 3 | 4689 | 0.86 | 9.50 |
| state | R | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | fe28894 | 74.8 / 76.4 / 76.0 | 2 | 4689 | 0.98 | 9.50 |
| state | StepDecay | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 92df34b | 59.4 / 66.7 / 69.1 | 3 | 4689 | 0.79 | 9.50 |

Further files: [by_load.csv](by_load.csv), [positions.csv](positions.csv), [motion.csv](motion.csv), [predictions.csv.gz](predictions.csv.gz). Every table above is also a CSV file.
