# Delayed key-value recall, nine epochs: test set

2 of 2 planned runs are scored, on 12,000 documents. Built by `python -m recall.analyze --study static_long --split test` from saved predictions. Intervals are 95% bootstrap intervals over documents within each load. They do not include the spread between seeds, which is listed separately.

![figure](figure.png)

## Recall by arm

Percent of questions answered with the right token, no cue. Mean over the loads 2, 4, 8, 16, up to four questions per document, every document counted once. K is the number of slots before the question. One model per arm and seed serves all budgets.

| access | arm | seeds | K=1 | K=2 | K=4 | K=6 | K=12, not trained | 95% CI at K=6 | per seed at K=6 | answer NLL | answer is a value of the document |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 1 | 76.80 | 74.37 | 69.16 | 61.59 | 28.77 | [61.2, 62.0] | 61.6 | 1.67 | 83.30 |
| state | R | 1 | 78.13 | 77.02 | 74.92 | 73.17 | 68.27 | [72.8, 73.6] | 73.2 | 1.09 | 94.42 |

## Paired differences

| access | difference | K | seeds | recall, points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents | answer NLL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | 1 | 1 | 1.33 | [0.9, 1.8] | +1.3 | – | 1779 | 1473 | 8000 | -0.02 [-0.04, -0.00] |
| state | R − C | 2 | 1 | 2.65 | [2.2, 3.1] | +2.7 | – | 2006 | 1386 | 8000 | -0.08 [-0.09, -0.06] |
| state | R − C | 4 | 1 | 5.77 | [5.3, 6.3] | +5.8 | – | 2422 | 1140 | 8000 | -0.26 [-0.28, -0.24] |
| state | R − C | 6 | 1 | 11.58 | [11.1, 12.1] | +11.6 | – | 3233 | 815 | 8000 | -0.58 [-0.60, -0.56] |
| state | R − C | change from 1 to 6 | 1 | 10.25 | [9.7, 10.8] | +10.2 | – | 3003 | 918 | 8000 | – |

## Cues, K=6

The target question alone. A cue names a key before the records and never its value. A wrong cue names another key.

| access | arm | seeds | no cue | cue | wrong cue | cue − no cue | no cue, filled to 32 records | cue, filled to 32 records |
|---|---|---|---|---|---|---|---|---|
| state | C | 1 | 61.41 | 99.99 | 4.72 | +38.6 [37.7, 39.4] | 61.89 | 99.98 |
| state | R | 1 | 73.00 | 99.96 | 43.12 | +27.0 [26.2, 27.8] | 72.78 | 99.99 |

## Does the answer follow the memory? K=6

The edited world is the same document with one value replaced. The last two columns compare the memory of another document of the same load with the intact one.

| access | arm | seeds | edited fact right in both worlds | answers the old value in the edited world | other fact right in both worlds | memory of another document | intact memory |
|---|---|---|---|---|---|---|---|
| state | C | 1 | 50.51 | 0.05 | 56.45 | 0.45 | 61.41 |
| state | R | 1 | 64.70 | 0.05 | 69.42 | 0.43 | 73.00 |

## Weights of one rule run with another

The trained weights stay, only the carry changes at test time.

| access | arm | run with the rule of | seeds | K=1 | K=2 | K=4 | K=6 |
|---|---|---|---|---|---|---|---|
| state | C | R | 1 | 76.65 | 75.11 | 72.97 | 71.83 |
| state | C | StepDecay | 1 | 76.65 | 75.11 | 71.33 | 65.86 |
| state | C | First | 1 | 76.65 | 75.11 | 69.56 | 62.46 |
| state | R | C | 1 | 77.84 | 73.80 | 54.23 | 23.59 |
| state | R | StepDecay | 1 | 77.84 | 76.60 | 70.83 | 49.56 |
| state | R | First | 1 | 77.84 | 76.60 | 60.99 | 31.29 |

## Which updates know about the document?

A test-time intervention. The update is what a transition adds to the part of the state that its rule carries over. Here it is replaced by its mean over the documents of the batch, which says nothing about a single one. Target question alone in delayed recall.

| access | arm | seeds | as trained, K=6 | mean updates, K=2 | mean updates, K=4 | mean updates, K=6 | mean updates − as trained, K=6 |
|---|---|---|---|---|---|---|---|
| state | C | 1 | 61.41 | 0.56 | 0.54 | 0.43 | -61.0 [-61.9, -60.1] |
| state | R | 1 | 73.00 | 67.91 | 30.50 | 8.84 | -64.2 [-65.2, -63.2] |

## What do the transitions do to the part of the state that is special to the document?

That part is the difference from the mean over the batch. The cosine compares it with the one in slot 1. The size of the update is relative to the part that is already in the state: near 0 it leaves the memory alone. For C the update is the whole next state. Medians over documents, K=6.

| access | arm | seeds | cosine with slot 1, at slots 2 to 6 | size of the update, after slots 1 to 5 |
|---|---|---|---|---|
| state | C | 1 | 0.72 / 0.68 / 0.64 / 0.59 / 0.55 | 3.09 / 0.99 / 1.00 / 1.00 / 1.00 |
| state | R | 1 | 0.87 / 0.80 / 0.76 / 0.73 / 0.71 | 1.58 / 0.57 / 0.37 / 0.28 / 0.22 |

## Runs

| access | arm | seed | status | precision | device | commit | validation score by epoch | chosen epoch | updates | hours | peak memory, GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 66e7c24 | 50.8 / 53.9 / 54.6 / 60.2 / 59.1 / 63.1 / 62.5 / 61.0 / 60.0 | 6 | 14067 | 1.70 | 9.50 |
| state | R | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 66e7c24 | 67.7 / 68.7 / 71.9 / 72.6 / 72.8 / 73.5 / 73.4 / 73.2 / 72.8 | 6 | 14067 | 1.61 | 9.50 |

Further files: [by_load.csv](by_load.csv), [positions.csv](positions.csv), [motion.csv](motion.csv), [predictions.csv.gz](predictions.csv.gz). Every table above is also a CSV file.
