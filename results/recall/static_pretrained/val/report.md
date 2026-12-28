# Delayed key-value recall without the shared start (pilot): validation set

4 of 4 planned runs are scored, on 3,000 documents. Built by `python -m recall.analyze --study static_pretrained --split val` from saved predictions. Intervals are 95% bootstrap intervals over documents within each load. They do not include the spread between seeds, which is listed separately.

![figure](figure.png)

## Recall by arm

Percent of questions answered with the right token, no cue. Mean over the loads 2, 4, 8, 16, up to four questions per document, every document counted once. K is the number of slots before the question. One model per arm and seed serves all budgets.

| access | arm | seeds | K=1 | K=2 | K=4 | K=6 | K=12, not trained | 95% CI at K=6 | per seed at K=6 | answer NLL | answer is a value of the document |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 1 | 23.59 | 23.40 | 23.12 | 22.70 | 11.50 | [22.3, 23.1] | 22.7 | 2.98 | 91.21 |
| state | R | 1 | 23.58 | 23.81 | 23.51 | 23.54 | 23.59 | [23.1, 24.0] | 23.5 | 2.63 | 98.85 |
| state | StepDecay | 1 | 23.58 | 23.81 | 23.05 | 23.24 | 7.26 | [22.8, 23.7] | 23.2 | 2.91 | 94.03 |
| full | Direct | 1 | – | – | – | 100.00 | – | [100.0, 100.0] | 100.0 | 0.00 | 100.00 |

## Paired differences

| access | difference | K | seeds | recall, points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents | answer NLL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | 1 | 1 | -0.01 | [-0.6, 0.6] | -0.0 | – | 248 | 248 | 2000 | +0.14 [0.12, 0.16] |
| state | R − C | 2 | 1 | 0.41 | [-0.2, 1.0] | +0.4 | – | 257 | 233 | 2000 | +0.12 [0.10, 0.14] |
| state | R − C | 4 | 1 | 0.39 | [-0.3, 1.0] | +0.4 | – | 269 | 235 | 2000 | -0.05 [-0.07, -0.03] |
| state | R − C | 6 | 1 | 0.84 | [0.2, 1.4] | +0.8 | – | 280 | 212 | 2000 | -0.35 [-0.38, -0.33] |
| state | R − C | change from 1 to 6 | 1 | 0.85 | [0.1, 1.6] | +0.9 | – | 335 | 277 | 2000 | – |
| state | StepDecay − C | 1 | 1 | -0.01 | [-0.6, 0.6] | -0.0 | – | 195 | 195 | 2000 | +0.00 [-0.01, 0.01] |
| state | StepDecay − C | 2 | 1 | 0.41 | [-0.1, 1.0] | +0.4 | – | 202 | 179 | 2000 | -0.02 [-0.03, -0.01] |
| state | StepDecay − C | 4 | 1 | -0.07 | [-0.7, 0.5] | -0.1 | – | 207 | 205 | 2000 | -0.10 [-0.12, -0.08] |
| state | StepDecay − C | 6 | 1 | 0.54 | [-0.0, 1.1] | +0.5 | – | 203 | 167 | 2000 | -0.07 [-0.09, -0.05] |
| state | StepDecay − C | change from 1 to 6 | 1 | 0.55 | [-0.2, 1.3] | +0.5 | – | 300 | 261 | 2000 | – |
| state | StepDecay − R | 1 | 1 | 0.00 | [-0.7, 0.6] | +0.0 | – | 249 | 253 | 2000 | -0.14 [-0.16, -0.12] |
| state | StepDecay − R | 2 | 1 | 0.00 | [-0.6, 0.6] | +0.0 | – | 252 | 255 | 2000 | -0.14 [-0.16, -0.12] |
| state | StepDecay − R | 4 | 1 | -0.46 | [-1.1, 0.2] | -0.5 | – | 247 | 275 | 2000 | -0.05 [-0.07, -0.02] |
| state | StepDecay − R | 6 | 1 | -0.30 | [-0.9, 0.3] | -0.3 | – | 227 | 263 | 2000 | +0.29 [0.26, 0.31] |
| state | StepDecay − R | change from 1 to 6 | 1 | -0.30 | [-1.1, 0.5] | -0.3 | – | 298 | 322 | 2000 | – |

## Cues, K=6

The target question alone. A cue names a key before the records and never its value. A wrong cue names another key.

| access | arm | seeds | no cue | cue | wrong cue | cue − no cue | no cue, filled to 32 records | cue, filled to 32 records |
|---|---|---|---|---|---|---|---|---|
| state | C | 1 | 22.50 | 100.00 | 0.00 | +77.5 [75.8, 79.2] | 22.80 | 99.95 |
| state | R | 1 | 24.35 | 99.95 | 0.00 | +75.6 [73.9, 77.3] | 24.05 | 99.80 |
| state | StepDecay | 1 | 24.25 | 100.00 | 0.00 | +75.8 [74.0, 77.4] | 23.55 | 99.90 |
| full | Direct | 1 | 100.00 | 100.00 | 100.00 | +0.0 [0.0, 0.0] | 100.00 | 100.00 |

## Does the answer follow the memory? K=6

The edited world is the same document with one value replaced. The last two columns compare the memory of another document of the same load with the intact one.

| access | arm | seeds | edited fact right in both worlds | answers the old value in the edited world | other fact right in both worlds | memory of another document | intact memory |
|---|---|---|---|---|---|---|---|
| state | C | 1 | 10.00 | 0.00 | 13.70 | 0.40 | 22.50 |
| state | R | 1 | 10.70 | 0.00 | 14.00 | 0.40 | 24.35 |
| state | StepDecay | 1 | 11.40 | 0.00 | 14.60 | 0.55 | 24.25 |
| full | Direct | 1 | 100.00 | 0.00 | 100.00 | – | 100.00 |

## Weights of one rule run with another

The trained weights stay, only the carry changes at test time.

| access | arm | run with the rule of | seeds | K=1 | K=2 | K=4 | K=6 |
|---|---|---|---|---|---|---|---|
| state | C | R | 1 | 23.60 | 22.75 | 23.55 | 23.50 |
| state | C | StepDecay | 1 | 23.60 | 22.75 | 23.65 | 23.45 |
| state | C | First | 1 | 23.60 | 22.75 | 23.70 | 22.70 |
| state | R | C | 1 | 24.30 | 24.80 | 23.60 | 18.55 |
| state | R | StepDecay | 1 | 24.30 | 25.30 | 23.95 | 22.70 |
| state | R | First | 1 | 24.30 | 25.30 | 23.85 | 20.10 |
| state | StepDecay | C | 1 | 23.60 | 23.80 | 23.75 | 22.75 |
| state | StepDecay | R | 1 | 23.60 | 25.00 | 23.65 | 23.55 |
| state | StepDecay | First | 1 | 23.60 | 25.00 | 23.80 | 23.15 |

## Which updates know about the document?

A test-time intervention. The update is what a transition adds to the part of the state that its rule carries over. Here it is replaced by its mean over the documents of the batch, which says nothing about a single one. Target question alone in delayed recall.

| access | arm | seeds | as trained, K=6 | mean updates, K=2 | mean updates, K=4 | mean updates, K=6 | mean updates − as trained, K=6 |
|---|---|---|---|---|---|---|---|
| state | C | 1 | 22.50 | 0.40 | 0.15 | 0.15 | -22.4 [-24.1, -20.7] |
| state | R | 1 | 24.35 | 23.55 | 18.95 | 9.15 | -15.2 [-17.0, -13.4] |
| state | StepDecay | 1 | 24.25 | 24.00 | 2.30 | 0.40 | -23.8 [-25.6, -22.2] |

## What do the transitions do to the part of the state that is special to the document?

That part is the difference from the mean over the batch. The cosine compares it with the one in slot 1. The size of the update is relative to the part that is already in the state: near 0 it leaves the memory alone. For C the update is the whole next state. Medians over documents, K=6.

| access | arm | seeds | cosine with slot 1, at slots 2 to 6 | size of the update, after slots 1 to 5 |
|---|---|---|---|---|
| state | C | 1 | 0.76 / 0.74 / 0.69 / 0.64 / 0.60 | 3.34 / 0.96 / 1.02 / 0.99 / 0.99 |
| state | R | 1 | 0.87 / 0.81 / 0.77 / 0.75 / 0.73 | 1.91 / 0.67 / 0.40 / 0.29 / 0.23 |
| state | StepDecay | 1 | 0.87 / 0.78 / 0.72 / 0.66 / 0.60 | 1.90 / 0.66 / 0.58 / 0.69 / 0.84 |

## Runs

| access | arm | seed | status | precision | device | commit | validation score by epoch | chosen epoch | updates | hours | peak memory, GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 1375888 | 22.2 / 21.5 / 22.7 | 3 | 4689 | 0.75 | 9.40 |
| state | R | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 1375888 | 23.8 / 22.4 / 22.6 | 1 | 4689 | 0.77 | 9.40 |
| state | StepDecay | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 1375888 | 22.5 / 22.6 / 24.0 | 3 | 4689 | 0.78 | 9.40 |
| full | Direct | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 1375888 | 100.0 / 100.0 / 100.0 | 1 | 4689 | 0.51 | 10.20 |

Further files: [by_load.csv](by_load.csv), [positions.csv](positions.csv), [motion.csv](motion.csv), [predictions.csv.gz](predictions.csv.gz). Every table above is also a CSV file.
