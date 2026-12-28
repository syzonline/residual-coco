# Delayed key-value recall, every arm with its own warm-up: test set

2 of 2 planned runs are scored, on 12,000 documents. Built by `python -m recall.analyze --study static_own --split test` from saved predictions. Intervals are 95% bootstrap intervals over documents within each load. They do not include the spread between seeds, which is listed separately.

![figure](figure.png)

## Recall by arm

Percent of questions answered with the right token, no cue. Mean over the loads 2, 4, 8, 16, up to four questions per document, every document counted once. K is the number of slots before the question. One model per arm and seed serves all budgets.

| access | arm | seeds | K=1 | K=2 | K=4 | K=6 | K=12, not trained | 95% CI at K=6 | per seed at K=6 | answer NLL | answer is a value of the document |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 1 | 23.10 | 23.17 | 23.07 | 22.86 | 22.04 | [22.7, 23.1] | 22.9 | 2.46 | 94.47 |
| state | R | 1 | 75.44 | 74.79 | 73.51 | 72.27 | 67.84 | [71.9, 72.6] | 72.3 | 0.98 | 95.30 |

## Paired differences

| access | difference | K | seeds | recall, points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents | answer NLL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | 1 | 1 | 52.34 | [51.9, 52.8] | +52.3 | – | 7380 | 67 | 8000 | -1.40 [-1.41, -1.38] |
| state | R − C | 2 | 1 | 51.62 | [51.2, 52.0] | +51.6 | – | 7365 | 76 | 8000 | -1.42 [-1.43, -1.41] |
| state | R − C | 4 | 1 | 50.44 | [50.0, 50.9] | +50.4 | – | 7305 | 79 | 8000 | -1.43 [-1.45, -1.42] |
| state | R − C | 6 | 1 | 49.41 | [49.0, 49.8] | +49.4 | – | 7266 | 83 | 8000 | -1.48 [-1.49, -1.46] |
| state | R − C | change from 1 to 6 | 1 | -2.93 | [-3.3, -2.5] | -2.9 | – | 921 | 1661 | 8000 | – |

## Cues, K=6

The target question alone. A cue names a key before the records and never its value. A wrong cue names another key.

| access | arm | seeds | no cue | cue | wrong cue | cue − no cue | no cue, filled to 32 records | cue, filled to 32 records |
|---|---|---|---|---|---|---|---|---|
| state | C | 1 | 22.73 | 99.54 | 0.06 | +76.8 [76.0, 77.7] | 22.94 | 96.43 |
| state | R | 1 | 72.00 | 99.95 | 48.29 | +27.9 [27.2, 28.8] | 70.80 | 99.99 |

## Does the answer follow the memory? K=6

The edited world is the same document with one value replaced. The last two columns compare the memory of another document of the same load with the intact one.

| access | arm | seeds | edited fact right in both worlds | answers the old value in the edited world | other fact right in both worlds | memory of another document | intact memory |
|---|---|---|---|---|---|---|---|
| state | C | 1 | 10.11 | 0.01 | 12.54 | 0.39 | 22.73 |
| state | R | 1 | 63.44 | 0.01 | 68.80 | 0.43 | 72.00 |

## Weights of one rule run with another

The trained weights stay, only the carry changes at test time.

| access | arm | run with the rule of | seeds | K=1 | K=2 | K=4 | K=6 |
|---|---|---|---|---|---|---|---|
| state | C | R | 1 | 23.36 | 23.65 | 23.42 | 23.36 |
| state | C | StepDecay | 1 | 23.36 | 23.65 | 23.30 | 22.96 |
| state | C | First | 1 | 23.36 | 23.65 | 22.90 | 22.64 |
| state | R | C | 1 | 75.06 | 69.40 | 52.65 | 32.10 |
| state | R | StepDecay | 1 | 75.06 | 74.20 | 69.59 | 50.84 |
| state | R | First | 1 | 75.06 | 74.20 | 59.81 | 38.74 |

## Which updates know about the document?

A test-time intervention. The update is what a transition adds to the part of the state that its rule carries over. Here it is replaced by its mean over the documents of the batch, which says nothing about a single one. Target question alone in delayed recall.

| access | arm | seeds | as trained, K=6 | mean updates, K=2 | mean updates, K=4 | mean updates, K=6 | mean updates − as trained, K=6 |
|---|---|---|---|---|---|---|---|
| state | C | 1 | 22.73 | 0.50 | 0.59 | 0.70 | -22.0 [-22.9, -21.2] |
| state | R | 1 | 72.00 | 68.73 | 51.09 | 31.44 | -40.6 [-41.6, -39.5] |

## What do the transitions do to the part of the state that is special to the document?

That part is the difference from the mean over the batch. The cosine compares it with the one in slot 1. The size of the update is relative to the part that is already in the state: near 0 it leaves the memory alone. For C the update is the whole next state. Medians over documents, K=6.

| access | arm | seeds | cosine with slot 1, at slots 2 to 6 | size of the update, after slots 1 to 5 |
|---|---|---|---|---|
| state | C | 1 | 0.71 / 0.70 / 0.69 / 0.68 / 0.66 | 4.30 / 0.93 / 1.01 / 1.00 / 1.00 |
| state | R | 1 | 0.94 / 0.88 / 0.83 / 0.80 / 0.77 | 0.77 / 0.48 / 0.34 / 0.27 / 0.22 |

## Runs

| access | arm | seed | status | precision | device | commit | validation score by epoch | chosen epoch | updates | hours | peak memory, GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 424c3c7 | 21.1 / 22.2 / 24.3 | 3 | 4689 | 0.64 | 9.40 |
| state | R | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 424c3c7 | 69.7 / 71.8 / 72.5 | 3 | 4689 | 0.61 | 9.40 |

Further files: [by_load.csv](by_load.csv), [positions.csv](positions.csv), [motion.csv](motion.csv), [predictions.csv.gz](predictions.csv.gz). Every table above is also a CSV file.
