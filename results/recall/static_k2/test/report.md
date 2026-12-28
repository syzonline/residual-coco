# Delayed key-value recall, trained with two slots only: test set

2 of 2 planned runs are scored, on 12,000 documents. Built by `python -m recall.analyze --study static_k2 --split test` from saved predictions. Intervals are 95% bootstrap intervals over documents within each load. They do not include the spread between seeds, which is listed separately.

![figure](figure.png)

## Recall by arm

Percent of questions answered with the right token, no cue. Mean over the loads 2, 4, 8, 16, up to four questions per document, every document counted once. K is the number of slots before the question. One model per arm and seed serves all budgets.

| access | arm | seeds | K=2 | 95% CI at K=2 | per seed at K=2 | answer NLL | answer is a value of the document |
|---|---|---|---|---|---|---|---|
| state | C | 1 | 75.87 | [75.5, 76.3] | 75.9 | 0.82 | 97.22 |
| state | R | 1 | 79.54 | [79.2, 79.9] | 79.5 | 0.67 | 98.32 |

## Paired differences

| access | difference | K | seeds | recall, points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents | answer NLL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | 2 | 1 | 3.67 | [3.2, 4.1] | +3.7 | – | 2053 | 1223 | 8000 | -0.16 [-0.17, -0.14] |

## Cues, K=2

The target question alone. A cue names a key before the records and never its value. A wrong cue names another key.

| access | arm | seeds | no cue | cue | wrong cue | cue − no cue | no cue, filled to 32 records | cue, filled to 32 records |
|---|---|---|---|---|---|---|---|---|
| state | C | 1 | 75.60 | 100.00 | 42.94 | +24.4 [23.6, 25.2] | 75.53 | 99.99 |
| state | R | 1 | 79.04 | 99.98 | 54.04 | +20.9 [20.2, 21.7] | 78.95 | 99.96 |

## Does the answer follow the memory? K=2

The edited world is the same document with one value replaced. The last two columns compare the memory of another document of the same load with the intact one.

| access | arm | seeds | edited fact right in both worlds | answers the old value in the edited world | other fact right in both worlds | memory of another document | intact memory |
|---|---|---|---|---|---|---|---|
| state | C | 1 | 68.10 | 0.05 | 72.88 | 0.34 | 75.60 |
| state | R | 1 | 72.19 | 0.00 | 76.23 | 0.43 | 79.04 |

## Weights of one rule run with another

The trained weights stay, only the carry changes at test time.

| access | arm | run with the rule of | seeds | K=2 |
|---|---|---|---|---|
| state | C | R | 1 | 76.97 |
| state | C | StepDecay | 1 | 76.97 |
| state | C | First | 1 | 76.97 |
| state | R | C | 1 | 10.34 |
| state | R | StepDecay | 1 | 79.00 |
| state | R | First | 1 | 79.00 |

## Which updates know about the document?

A test-time intervention. The update is what a transition adds to the part of the state that its rule carries over. Here it is replaced by its mean over the documents of the batch, which says nothing about a single one. Target question alone in delayed recall.

| access | arm | seeds | as trained, K=2 | mean updates, K=2 | mean updates − as trained, K=2 |
|---|---|---|---|---|---|
| state | C | 1 | 75.60 | 0.50 | -75.1 [-75.9, -74.3] |
| state | R | 1 | 79.04 | 79.04 | +0.0 [-0.3, 0.3] |

## What do the transitions do to the part of the state that is special to the document?

That part is the difference from the mean over the batch. The cosine compares it with the one in slot 1. The size of the update is relative to the part that is already in the state: near 0 it leaves the memory alone. For C the update is the whole next state. Medians over documents, K=2.

| access | arm | seeds | cosine with slot 1, at slots 2 to 2 | size of the update, after slots 1 to 1 |
|---|---|---|---|---|
| state | C | 1 | 0.69 | 2.56 |
| state | R | 1 | 0.99 | 0.14 |

## Runs

| access | arm | seed | status | precision | device | commit | validation score by epoch | chosen epoch | updates | hours | peak memory, GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 3bcad8b | 74.5 / 75.5 / 75.8 | 3 | 4689 | 0.42 | 9.30 |
| state | R | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 424c3c7 | 78.2 / 78.8 / 79.6 | 3 | 4689 | 0.52 | 9.30 |

Further files: [by_load.csv](by_load.csv), [positions.csv](positions.csv), [motion.csv](motion.csv), [predictions.csv.gz](predictions.csv.gz). Every table above is also a CSV file.
