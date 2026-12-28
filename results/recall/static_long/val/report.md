# Delayed key-value recall, nine epochs: validation set

2 of 2 planned runs are scored, on 3,000 documents. Built by `python -m recall.analyze --study static_long --split val` from saved predictions. Intervals are 95% bootstrap intervals over documents within each load. They do not include the spread between seeds, which is listed separately.

![figure](figure.png)

## Recall by arm

Percent of questions answered with the right token, no cue. Mean over the loads 2, 4, 8, 16, up to four questions per document, every document counted once. K is the number of slots before the question. One model per arm and seed serves all budgets.

| access | arm | seeds | K=1 | K=2 | K=4 | K=6 | K=12, not trained | 95% CI at K=6 | per seed at K=6 | answer NLL | answer is a value of the document |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 1 | 77.39 | 75.21 | 69.01 | 61.78 | 29.34 | [60.9, 62.6] | 61.8 | 1.65 | 83.79 |
| state | R | 1 | 78.74 | 77.64 | 75.42 | 73.71 | 68.29 | [73.0, 74.4] | 73.7 | 1.06 | 94.39 |

## Paired differences

| access | difference | K | seeds | recall, points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents | answer NLL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | 1 | 1 | 1.35 | [0.4, 2.3] | +1.4 | – | 454 | 368 | 2000 | -0.01 [-0.04, 0.02] |
| state | R − C | 2 | 1 | 2.43 | [1.5, 3.3] | +2.4 | – | 498 | 355 | 2000 | -0.06 [-0.10, -0.03] |
| state | R − C | 4 | 1 | 6.41 | [5.4, 7.3] | +6.4 | – | 637 | 267 | 2000 | -0.27 [-0.30, -0.23] |
| state | R − C | 6 | 1 | 11.94 | [10.9, 12.9] | +11.9 | – | 799 | 190 | 2000 | -0.59 [-0.64, -0.55] |
| state | R − C | change from 1 to 6 | 1 | 10.59 | [9.5, 11.7] | +10.6 | – | 735 | 229 | 2000 | – |

## Cues, K=6

The target question alone. A cue names a key before the records and never its value. A wrong cue names another key.

| access | arm | seeds | no cue | cue | wrong cue | cue − no cue | no cue, filled to 32 records | cue, filled to 32 records |
|---|---|---|---|---|---|---|---|---|
| state | C | 1 | 63.05 | 100.00 | 4.45 | +37.0 [35.2, 38.7] | 62.70 | 100.00 |
| state | R | 1 | 73.60 | 100.00 | 43.90 | +26.4 [24.8, 28.0] | 73.80 | 100.00 |

## Does the answer follow the memory? K=6

The edited world is the same document with one value replaced. The last two columns compare the memory of another document of the same load with the intact one.

| access | arm | seeds | edited fact right in both worlds | answers the old value in the edited world | other fact right in both worlds | memory of another document | intact memory |
|---|---|---|---|---|---|---|---|
| state | C | 1 | 51.00 | 0.15 | 55.40 | 0.50 | 63.05 |
| state | R | 1 | 64.65 | 0.00 | 68.45 | 0.50 | 73.60 |

## Weights of one rule run with another

The trained weights stay, only the carry changes at test time.

| access | arm | run with the rule of | seeds | K=1 | K=2 | K=4 | K=6 |
|---|---|---|---|---|---|---|---|
| state | C | R | 1 | 77.00 | 76.10 | 74.85 | 72.95 |
| state | C | StepDecay | 1 | 77.00 | 76.10 | 72.25 | 66.75 |
| state | C | First | 1 | 77.00 | 76.10 | 70.05 | 63.40 |
| state | R | C | 1 | 78.25 | 74.20 | 56.20 | 24.65 |
| state | R | StepDecay | 1 | 78.25 | 77.60 | 71.75 | 51.95 |
| state | R | First | 1 | 78.25 | 77.60 | 62.25 | 33.45 |

## Which updates know about the document?

A test-time intervention. The update is what a transition adds to the part of the state that its rule carries over. Here it is replaced by its mean over the documents of the batch, which says nothing about a single one. Target question alone in delayed recall.

| access | arm | seeds | as trained, K=6 | mean updates, K=2 | mean updates, K=4 | mean updates, K=6 | mean updates − as trained, K=6 |
|---|---|---|---|---|---|---|---|
| state | C | 1 | 63.05 | 0.50 | 0.55 | 0.55 | -62.5 [-64.2, -60.7] |
| state | R | 1 | 73.60 | 67.45 | 31.75 | 9.55 | -64.0 [-66.0, -62.1] |

## What do the transitions do to the part of the state that is special to the document?

That part is the difference from the mean over the batch. The cosine compares it with the one in slot 1. The size of the update is relative to the part that is already in the state: near 0 it leaves the memory alone. For C the update is the whole next state. Medians over documents, K=6.

| access | arm | seeds | cosine with slot 1, at slots 2 to 6 | size of the update, after slots 1 to 5 |
|---|---|---|---|---|
| state | C | 1 | 0.72 / 0.68 / 0.64 / 0.59 / 0.55 | 3.09 / 0.99 / 1.00 / 1.00 / 1.00 |
| state | R | 1 | 0.87 / 0.80 / 0.76 / 0.73 / 0.71 | 1.58 / 0.57 / 0.37 / 0.28 / 0.22 |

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
| state | C | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 66e7c24 | 50.8 / 53.9 / 54.6 / 60.2 / 59.1 / 63.1 / 62.5 / 61.0 / 60.0 | 6 | 14067 | 1.70 | 9.50 |
| state | R | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 66e7c24 | 67.7 / 68.7 / 71.9 / 72.6 / 72.8 / 73.5 / 73.4 / 73.2 / 72.8 | 6 | 14067 | 1.61 | 9.50 |

Further files: [by_load.csv](by_load.csv), [positions.csv](positions.csv), [motion.csv](motion.csv), [predictions.csv.gz](predictions.csv.gz). Every table above is also a CSV file.
