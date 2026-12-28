# Delayed key-value recall, every arm with its own warm-up: validation set

2 of 2 planned runs are scored, on 3,000 documents. Built by `python -m recall.analyze --study static_own --split val` from saved predictions. Intervals are 95% bootstrap intervals over documents within each load. They do not include the spread between seeds, which is listed separately.

![figure](figure.png)

## Recall by arm

Percent of questions answered with the right token, no cue. Mean over the loads 2, 4, 8, 16, up to four questions per document, every document counted once. K is the number of slots before the question. One model per arm and seed serves all budgets.

| access | arm | seeds | K=1 | K=2 | K=4 | K=6 | K=12, not trained | 95% CI at K=6 | per seed at K=6 | answer NLL | answer is a value of the document |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 1 | 23.24 | 23.49 | 23.57 | 23.42 | 22.06 | [23.0, 23.9] | 23.4 | 2.47 | 94.34 |
| state | R | 1 | 75.66 | 75.55 | 74.05 | 72.85 | 68.05 | [72.1, 73.6] | 72.8 | 0.96 | 95.30 |

## Paired differences

| access | difference | K | seeds | recall, points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents | answer NLL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | 1 | 1 | 52.42 | [51.6, 53.2] | +52.4 | – | 1873 | 13 | 2000 | -1.41 [-1.44, -1.39] |
| state | R − C | 2 | 1 | 52.06 | [51.2, 52.9] | +52.1 | – | 1849 | 18 | 2000 | -1.44 [-1.46, -1.41] |
| state | R − C | 4 | 1 | 50.48 | [49.6, 51.3] | +50.5 | – | 1830 | 19 | 2000 | -1.46 [-1.48, -1.43] |
| state | R − C | 6 | 1 | 49.43 | [48.6, 50.3] | +49.4 | – | 1819 | 18 | 2000 | -1.51 [-1.54, -1.48] |
| state | R − C | change from 1 to 6 | 1 | -3.00 | [-3.8, -2.2] | -3.0 | – | 237 | 420 | 2000 | – |

## Cues, K=6

The target question alone. A cue names a key before the records and never its value. A wrong cue names another key.

| access | arm | seeds | no cue | cue | wrong cue | cue − no cue | no cue, filled to 32 records | cue, filled to 32 records |
|---|---|---|---|---|---|---|---|---|
| state | C | 1 | 24.05 | 99.30 | 0.05 | +75.2 [73.5, 77.0] | 23.00 | 96.35 |
| state | R | 1 | 72.55 | 99.95 | 49.50 | +27.4 [25.8, 28.9] | 71.60 | 100.00 |

## Does the answer follow the memory? K=6

The edited world is the same document with one value replaced. The last two columns compare the memory of another document of the same load with the intact one.

| access | arm | seeds | edited fact right in both worlds | answers the old value in the edited world | other fact right in both worlds | memory of another document | intact memory |
|---|---|---|---|---|---|---|---|
| state | C | 1 | 10.75 | 0.05 | 13.20 | 0.45 | 24.05 |
| state | R | 1 | 63.35 | 0.05 | 68.85 | 0.40 | 72.55 |

## Weights of one rule run with another

The trained weights stay, only the carry changes at test time.

| access | arm | run with the rule of | seeds | K=1 | K=2 | K=4 | K=6 |
|---|---|---|---|---|---|---|---|
| state | C | R | 1 | 21.80 | 22.75 | 23.50 | 23.45 |
| state | C | StepDecay | 1 | 21.80 | 22.75 | 23.10 | 23.80 |
| state | C | First | 1 | 21.80 | 22.75 | 23.00 | 24.20 |
| state | R | C | 1 | 75.40 | 69.15 | 53.35 | 32.75 |
| state | R | StepDecay | 1 | 75.40 | 75.30 | 69.85 | 51.95 |
| state | R | First | 1 | 75.40 | 75.30 | 59.80 | 38.60 |

## Which updates know about the document?

A test-time intervention. The update is what a transition adds to the part of the state that its rule carries over. Here it is replaced by its mean over the documents of the batch, which says nothing about a single one. Target question alone in delayed recall.

| access | arm | seeds | as trained, K=6 | mean updates, K=2 | mean updates, K=4 | mean updates, K=6 | mean updates − as trained, K=6 |
|---|---|---|---|---|---|---|---|
| state | C | 1 | 24.05 | 0.35 | 0.50 | 0.45 | -23.6 [-25.4, -21.9] |
| state | R | 1 | 72.55 | 68.45 | 51.90 | 31.45 | -41.1 [-43.3, -38.9] |

## What do the transitions do to the part of the state that is special to the document?

That part is the difference from the mean over the batch. The cosine compares it with the one in slot 1. The size of the update is relative to the part that is already in the state: near 0 it leaves the memory alone. For C the update is the whole next state. Medians over documents, K=6.

| access | arm | seeds | cosine with slot 1, at slots 2 to 6 | size of the update, after slots 1 to 5 |
|---|---|---|---|---|
| state | C | 1 | 0.71 / 0.71 / 0.69 / 0.68 / 0.67 | 4.32 / 0.93 / 1.01 / 1.00 / 1.00 |
| state | R | 1 | 0.94 / 0.88 / 0.83 / 0.80 / 0.77 | 0.76 / 0.48 / 0.34 / 0.27 / 0.22 |

## The own start of each arm

After a warm-up with its own rule and all slot budgets, before the main training. The target question alone, mean over the loads 2, 4, 8, 16.

| rule | seed | K=1 | K=2 | K=4 | K=6 |
|---|---|---|---|---|---|
| C | 17 | 23.05 | 22.90 | 22.95 | 22.50 |
| R | 17 | 74.60 | 74.10 | 73.90 | 72.40 |

## Runs

| access | arm | seed | status | precision | device | commit | validation score by epoch | chosen epoch | updates | hours | peak memory, GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 424c3c7 | 21.1 / 22.2 / 24.3 | 3 | 4689 | 0.64 | 9.40 |
| state | R | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 424c3c7 | 69.7 / 71.8 / 72.5 | 3 | 4689 | 0.61 | 9.40 |

Further files: [by_load.csv](by_load.csv), [positions.csv](positions.csv), [motion.csv](motion.csv), [predictions.csv.gz](predictions.csv.gz). Every table above is also a CSV file.
