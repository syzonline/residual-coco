# Delayed key-value recall, trained with six slots only: validation set

3 of 3 planned runs are scored, on 3,000 documents. Built by `python -m recall.analyze --study static_k6 --split val` from saved predictions. Intervals are 95% bootstrap intervals over documents within each load. They do not include the spread between seeds, which is listed separately.

![figure](figure.png)

## Recall by arm

Percent of questions answered with the right token, no cue. Mean over the loads 2, 4, 8, 16, up to four questions per document, every document counted once. K is the number of slots before the question. One model per arm and seed serves all budgets.

| access | arm | seeds | K=6 | K=12, not trained | 95% CI at K=6 | per seed at K=6 | answer NLL | answer is a value of the document |
|---|---|---|---|---|---|---|---|---|
| state | C | 1 | 60.39 | 38.21 | [59.5, 61.2] | 60.4 | 1.57 | 88.56 |
| state | R | 1 | 77.14 | 53.64 | [76.4, 77.9] | 77.1 | 0.78 | 96.93 |
| state | StepDecay | 1 | 68.10 | 21.10 | [67.3, 68.9] | 68.1 | 1.18 | 93.05 |

## Paired differences

| access | difference | K | seeds | recall, points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents | answer NLL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | 6 | 1 | 16.75 | [15.7, 17.8] | +16.8 | – | 959 | 114 | 2000 | -0.79 [-0.82, -0.75] |
| state | StepDecay − C | 6 | 1 | 7.71 | [6.7, 8.7] | +7.7 | – | 687 | 262 | 2000 | -0.39 [-0.42, -0.36] |
| state | StepDecay − R | 6 | 1 | -9.04 | [-10.0, -8.0] | -9.0 | – | 245 | 729 | 2000 | +0.39 [0.36, 0.42] |

## Cues, K=6

The target question alone. A cue names a key before the records and never its value. A wrong cue names another key.

| access | arm | seeds | no cue | cue | wrong cue | cue − no cue | no cue, filled to 32 records | cue, filled to 32 records |
|---|---|---|---|---|---|---|---|---|
| state | C | 1 | 59.50 | 99.95 | 1.35 | +40.4 [38.7, 42.1] | 58.90 | 100.00 |
| state | R | 1 | 76.55 | 99.95 | 48.70 | +23.4 [21.9, 25.0] | 74.95 | 99.85 |
| state | StepDecay | 1 | 68.95 | 100.00 | 5.95 | +31.1 [29.3, 32.8] | 67.70 | 100.00 |

## Does the answer follow the memory? K=6

The edited world is the same document with one value replaced. The last two columns compare the memory of another document of the same load with the intact one.

| access | arm | seeds | edited fact right in both worlds | answers the old value in the edited world | other fact right in both worlds | memory of another document | intact memory |
|---|---|---|---|---|---|---|---|
| state | C | 1 | 48.80 | 0.00 | 55.10 | 0.25 | 59.50 |
| state | R | 1 | 69.25 | 0.00 | 72.70 | 0.35 | 76.55 |
| state | StepDecay | 1 | 59.25 | 0.00 | 63.90 | 0.65 | 68.95 |

## Weights of one rule run with another

The trained weights stay, only the carry changes at test time.

| access | arm | run with the rule of | seeds | K=6 |
|---|---|---|---|---|
| state | C | R | 1 | 64.80 |
| state | C | StepDecay | 1 | 61.60 |
| state | C | First | 1 | 59.75 |
| state | R | C | 1 | 0.10 |
| state | R | StepDecay | 1 | 4.75 |
| state | R | First | 1 | 0.10 |
| state | StepDecay | C | 1 | 0.70 |
| state | StepDecay | R | 1 | 65.10 |
| state | StepDecay | First | 1 | 1.85 |

## Which updates know about the document?

A test-time intervention. The update is what a transition adds to the part of the state that its rule carries over. Here it is replaced by its mean over the documents of the batch, which says nothing about a single one. Target question alone in delayed recall.

| access | arm | seeds | as trained, K=6 | mean updates, K=6 | mean updates − as trained, K=6 |
|---|---|---|---|---|---|
| state | C | 1 | 59.50 | 0.30 | -59.2 [-60.9, -57.4] |
| state | R | 1 | 76.55 | 68.40 | -8.1 [-9.7, -6.6] |
| state | StepDecay | 1 | 68.95 | 0.35 | -68.6 [-70.3, -66.8] |

## What do the transitions do to the part of the state that is special to the document?

That part is the difference from the mean over the batch. The cosine compares it with the one in slot 1. The size of the update is relative to the part that is already in the state: near 0 it leaves the memory alone. For C the update is the whole next state. Medians over documents, K=6.

| access | arm | seeds | cosine with slot 1, at slots 2 to 6 | size of the update, after slots 1 to 5 |
|---|---|---|---|---|
| state | C | 1 | 0.70 / 0.67 / 0.63 / 0.60 / 0.56 | 3.40 / 0.94 / 1.03 / 1.01 / 1.01 |
| state | R | 1 | 0.85 / 0.85 / 0.85 / 0.84 / 0.82 | 1.53 / 0.02 / 0.02 / 0.03 / 0.11 |
| state | StepDecay | 1 | 0.80 / 0.80 / 0.76 / 0.67 / 0.63 | 2.71 / 0.02 / 0.08 / 4.31 / 0.38 |

## The shared start, before any transition is trained

All arms begin with these weights. The target question alone, mean over the loads 2, 4, 8, 16.

| rule | seed | K=1 | K=2 | K=4 | K=6 |
|---|---|---|---|---|---|
| C | 17 | 81.40 | 45.25 | 11.40 | 1.80 |
| R | 17 | 81.40 | 58.90 | 41.70 | 33.80 |
| StepDecay | 17 | 81.40 | 58.90 | 26.95 | 6.65 |
| First | 17 | 81.40 | 58.90 | 14.75 | 2.35 |
| C | 29 | 82.65 | 51.25 | 11.60 | 2.20 |
| R | 29 | 82.65 | 61.25 | 44.90 | 36.95 |
| StepDecay | 29 | 82.65 | 61.25 | 27.80 | 7.45 |
| First | 29 | 82.65 | 61.25 | 13.90 | 2.55 |
| C | 43 | 79.40 | 50.15 | 11.65 | 2.25 |
| R | 43 | 79.40 | 61.40 | 46.65 | 40.60 |
| StepDecay | 43 | 79.40 | 61.40 | 30.80 | 7.80 |
| First | 43 | 79.40 | 61.40 | 15.90 | 2.65 |

## Runs

| access | arm | seed | status | precision | device | commit | validation score by epoch | chosen epoch | updates | hours | peak memory, GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | fe28894 | 50.7 / 55.9 / 59.4 | 3 | 4689 | 0.86 | 9.50 |
| state | R | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | fe28894 | 74.8 / 76.4 / 76.0 | 2 | 4689 | 0.98 | 9.50 |
| state | StepDecay | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 92df34b | 59.4 / 66.7 / 69.1 | 3 | 4689 | 0.79 | 9.50 |

Further files: [by_load.csv](by_load.csv), [positions.csv](positions.csv), [motion.csv](motion.csv), [predictions.csv.gz](predictions.csv.gz). Every table above is also a CSV file.
