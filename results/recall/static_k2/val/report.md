# Delayed key-value recall, trained with two slots only: validation set

2 of 2 planned runs are scored, on 3,000 documents. Built by `python -m recall.analyze --study static_k2 --split val` from saved predictions. Intervals are 95% bootstrap intervals over documents within each load. They do not include the spread between seeds, which is listed separately.

![figure](figure.png)

## Recall by arm

Percent of questions answered with the right token, no cue. Mean over the loads 2, 4, 8, 16, up to four questions per document, every document counted once. K is the number of slots before the question. One model per arm and seed serves all budgets.

| access | arm | seeds | K=2 | 95% CI at K=2 | per seed at K=2 | answer NLL | answer is a value of the document |
|---|---|---|---|---|---|---|---|
| state | C | 1 | 76.04 | [75.3, 76.8] | 76.0 | 0.81 | 97.16 |
| state | R | 1 | 79.62 | [78.9, 80.4] | 79.6 | 0.66 | 98.24 |

## Paired differences

| access | difference | K | seeds | recall, points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents | answer NLL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | 2 | 1 | 3.59 | [2.7, 4.5] | +3.6 | – | 517 | 308 | 2000 | -0.16 [-0.18, -0.13] |

## Cues, K=2

The target question alone. A cue names a key before the records and never its value. A wrong cue names another key.

| access | arm | seeds | no cue | cue | wrong cue | cue − no cue | no cue, filled to 32 records | cue, filled to 32 records |
|---|---|---|---|---|---|---|---|---|
| state | C | 1 | 75.80 | 100.00 | 43.70 | +24.2 [22.7, 25.8] | 75.90 | 100.00 |
| state | R | 1 | 79.55 | 100.00 | 54.50 | +20.4 [19.0, 21.9] | 78.90 | 100.00 |

## Does the answer follow the memory? K=2

The edited world is the same document with one value replaced. The last two columns compare the memory of another document of the same load with the intact one.

| access | arm | seeds | edited fact right in both worlds | answers the old value in the edited world | other fact right in both worlds | memory of another document | intact memory |
|---|---|---|---|---|---|---|---|
| state | C | 1 | 68.20 | 0.00 | 72.85 | 0.50 | 75.80 |
| state | R | 1 | 73.85 | 0.00 | 75.90 | 0.55 | 79.55 |

## Weights of one rule run with another

The trained weights stay, only the carry changes at test time.

| access | arm | run with the rule of | seeds | K=2 |
|---|---|---|---|---|
| state | C | R | 1 | 77.35 |
| state | C | StepDecay | 1 | 77.35 |
| state | C | First | 1 | 77.35 |
| state | R | C | 1 | 10.60 |
| state | R | StepDecay | 1 | 79.60 |
| state | R | First | 1 | 79.60 |

## Which updates know about the document?

A test-time intervention. The update is what a transition adds to the part of the state that its rule carries over. Here it is replaced by its mean over the documents of the batch, which says nothing about a single one. Target question alone in delayed recall.

| access | arm | seeds | as trained, K=2 | mean updates, K=2 | mean updates − as trained, K=2 |
|---|---|---|---|---|---|
| state | C | 1 | 75.80 | 0.80 | -75.0 [-76.5, -73.4] |
| state | R | 1 | 79.55 | 79.25 | -0.3 [-0.8, 0.2] |

## What do the transitions do to the part of the state that is special to the document?

That part is the difference from the mean over the batch. The cosine compares it with the one in slot 1. The size of the update is relative to the part that is already in the state: near 0 it leaves the memory alone. For C the update is the whole next state. Medians over documents, K=2.

| access | arm | seeds | cosine with slot 1, at slots 2 to 2 | size of the update, after slots 1 to 1 |
|---|---|---|---|---|
| state | C | 1 | 0.70 | 2.56 |
| state | R | 1 | 0.99 | 0.13 |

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
| state | C | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 3bcad8b | 74.5 / 75.5 / 75.8 | 3 | 4689 | 0.42 | 9.30 |
| state | R | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 424c3c7 | 78.2 / 78.8 / 79.6 | 3 | 4689 | 0.52 | 9.30 |

Further files: [by_load.csv](by_load.csv), [positions.csv](positions.csv), [motion.csv](motion.csv), [predictions.csv.gz](predictions.csv.gz). Every table above is also a CSV file.
