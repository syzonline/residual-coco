# One fact edited, another one kept: test set

21 of 25 planned runs are scored, on 6,000 documents. Built by `python -m recall.analyze --study edits --split test` from saved predictions. Intervals are 95% bootstrap intervals over documents within each load. They do not include the spread between seeds, which is listed separately.

![figure](figure.png)

## Rates after the edit

Event before slot 3, K=6, mean over the loads 4, 8, 16. Keep: the untouched fact is right. Update: the edited fact has its new value. Stale: it still has the old one. Joint: both facts are right.

| access | arm | seeds | keep | update | stale | joint | joint per seed |
|---|---|---|---|---|---|---|---|
| state | C | 3 | 44.0 [43.4, 44.7] | 95.2 [94.9, 95.5] | 2.4 [2.2, 2.7] | 41.3 [40.6, 42.0] | 42.2 / 41.6 / 40.1 |
| state | R | 3 | 62.9 [62.3, 63.6] | 96.3 [96.1, 96.6] | 2.4 [2.2, 2.6] | 60.5 [59.8, 61.1] | 60.0 / 61.5 / 59.9 |
| state | StepDecay | 3 | 51.4 [50.8, 52.1] | 96.2 [95.9, 96.4] | 2.0 [1.8, 2.2] | 49.2 [48.5, 49.8] | 49.9 / 49.0 / 48.6 |
| state | First | 1 | 47.2 [46.1, 48.3] | 94.3 [93.7, 94.9] | 2.8 [2.4, 3.2] | 43.9 [42.8, 45.0] | 43.9 |
| state | Identity | 3 | 73.7 [73.2, 74.3] | 0.0 [0.0, 0.0] | 73.7 [73.1, 74.2] | 0.0 [0.0, 0.0] | 0.1 / 0.0 / 0.0 |
| full | Direct | 3 | 95.7 [95.4, 96.0] | 99.7 [99.6, 99.8] | 0.2 [0.1, 0.2] | 95.4 [95.1, 95.7] | 95.3 / 91.8 / 99.1 |
| full | Question only | 3 | 0.4 [0.3, 0.5] | 0.4 [0.3, 0.5] | 0.4 [0.3, 0.5] | 0.0 [0.0, 0.0] | 0.0 / 0.0 / 0.0 |
| full | C | 1 | 93.2 [92.6, 93.8] | 99.8 [99.7, 99.9] | 0.1 [0.1, 0.2] | 93.0 [92.4, 93.6] | 93.0 |
| full | R | 1 | 92.8 [92.1, 93.4] | 99.5 [99.4, 99.7] | 0.3 [0.2, 0.4] | 92.4 [91.7, 93.1] | 92.4 |

## Paired differences

| access | difference | rate | seeds | points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents |
|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | keep | 3 | 18.92 | [18.1, 19.7] | +17.2 / +20.0 / +19.6 | 1.53 | 3088 | 674 | 6000 |
| state | R − C | update | 3 | 1.11 | [0.7, 1.5] | +1.6 / +0.4 / +1.4 | 0.67 | 711 | 541 | 6000 |
| state | R − C | stale | 3 | -0.06 | [-0.4, 0.3] | -0.3 / +0.4 / -0.3 | 0.43 | 372 | 359 | 6000 |
| state | R − C | joint | 3 | 19.15 | [18.3, 20.0] | +17.8 / +19.9 / +19.8 | 1.20 | 3131 | 723 | 6000 |
| state | StepDecay − C | keep | 3 | 7.39 | [6.6, 8.1] | +6.5 / +7.5 / +8.2 | 0.86 | 2086 | 1087 | 6000 |
| state | StepDecay − C | update | 3 | 0.93 | [0.5, 1.3] | +2.5 / -0.1 / +0.5 | 1.37 | 652 | 501 | 6000 |
| state | StepDecay − C | stale | 3 | -0.46 | [-0.7, -0.2] | -1.3 / +0.2 / -0.2 | 0.77 | 263 | 330 | 6000 |
| state | StepDecay − C | joint | 3 | 7.87 | [7.1, 8.6] | +7.7 / +7.4 / +8.5 | 0.55 | 2177 | 1122 | 6000 |
| state | StepDecay − R | keep | 3 | -11.53 | [-12.3, -10.7] | -10.7 / -12.5 / -11.4 | 0.92 | 950 | 2463 | 6000 |
| state | StepDecay − R | update | 3 | -0.18 | [-0.6, 0.2] | +0.9 / -0.5 / -0.9 | 0.91 | 542 | 565 | 6000 |
| state | StepDecay − R | stale | 3 | -0.39 | [-0.7, -0.1] | -1.0 / -0.3 / +0.1 | 0.56 | 302 | 378 | 6000 |
| state | StepDecay − R | joint | 3 | -11.28 | [-12.1, -10.5] | -10.1 / -12.4 / -11.3 | 1.19 | 1044 | 2500 | 6000 |
| state | First − C | keep | 1 | 1.93 | [0.8, 3.1] | +1.9 | – | 695 | 579 | 6000 |
| state | First − C | update | 1 | -0.20 | [-0.9, 0.5] | -0.2 | – | 228 | 240 | 6000 |
| state | First − C | stale | 1 | 0.00 | [-0.5, 0.5] | +0.0 | – | 116 | 116 | 6000 |
| state | First − C | joint | 1 | 1.70 | [0.5, 2.9] | +1.7 | – | 749 | 647 | 6000 |
| state | Identity − C | keep | 3 | 29.73 | [28.9, 30.5] | +27.7 / +30.3 / +31.1 | 1.78 | 3833 | 366 | 6000 |
| state | Identity − C | update | 3 | -95.21 | [-95.5, -94.9] | -94.5 / -95.8 / -95.4 | 0.67 | 0 | 5998 | 6000 |
| state | Identity − C | stale | 3 | 71.23 | [70.6, 71.8] | +70.6 / +72.5 / +70.6 | 1.08 | 5626 | 6 | 6000 |
| state | Identity − C | joint | 3 | -41.28 | [-41.9, -40.6] | -42.1 / -41.6 / -40.1 | 1.05 | 2 | 4292 | 6000 |
| state | Identity − R | keep | 3 | 10.81 | [10.0, 11.6] | +10.6 / +10.3 / +11.5 | 0.66 | 2342 | 907 | 6000 |
| state | Identity − R | update | 3 | -96.32 | [-96.6, -96.0] | -96.1 / -96.1 / -96.7 | 0.38 | 0 | 6000 | 6000 |
| state | Identity − R | stale | 3 | 71.29 | [70.7, 71.9] | +70.9 / +72.0 / +70.9 | 0.65 | 5613 | 8 | 6000 |
| state | Identity − R | joint | 3 | -60.43 | [-61.1, -59.8] | -59.9 / -61.5 / -59.9 | 0.90 | 3 | 5280 | 6000 |
| full | R − C | keep | 1 | -0.43 | [-1.3, 0.5] | -0.4 | – | 361 | 387 | 6000 |
| full | R − C | update | 1 | -0.23 | [-0.4, -0.0] | -0.2 | – | 13 | 27 | 6000 |
| full | R − C | stale | 1 | 0.15 | [-0.0, 0.3] | +0.2 | – | 17 | 8 | 6000 |
| full | R − C | joint | 1 | -0.60 | [-1.5, 0.3] | -0.6 | – | 370 | 406 | 6000 |

## What the wrong answers are

Percent of all answers.

| access | arm | kept fact: right | kept fact: new value of the event | kept fact: other value of the document | kept fact: anything else | edited fact: right | edited fact: old value | edited fact: value of another key | edited fact: anything else |
|---|---|---|---|---|---|---|---|---|---|
| state | C | 44.01 | 15.72 | 24.46 | 15.81 | 95.23 | 2.44 | 1.57 | 0.75 |
| state | R | 62.93 | 10.34 | 21.71 | 5.02 | 96.34 | 2.38 | 0.89 | 0.38 |
| state | StepDecay | 51.41 | 12.32 | 24.02 | 12.26 | 96.16 | 1.99 | 1.28 | 0.57 |
| state | First | 47.23 | 14.45 | 24.58 | 13.73 | 94.32 | 2.80 | 2.13 | 0.75 |
| state | Identity | 73.74 | 0.01 | 24.15 | 2.10 | 0.02 | 73.68 | 23.95 | 2.35 |
| full | Direct | 95.67 | 1.02 | 3.30 | 0.01 | 99.69 | 0.17 | 0.14 | 0.00 |
| full | Question only | 0.36 | 0.38 | 3.38 | 95.88 | 0.42 | 0.38 | 3.28 | 95.92 |
| full | C | 93.18 | 1.68 | 5.13 | 0.00 | 99.78 | 0.13 | 0.08 | 0.00 |
| full | R | 92.75 | 1.65 | 5.60 | 0.00 | 99.55 | 0.28 | 0.17 | 0.00 |

## Control worlds

Worlds of the same length. The question never says whether its key was edited.

| access | arm | seeds | other key edited: B still right | other key edited: B answered with the new value | value repeated: B right | A right in both worlds of the twin | without an event: A right | without an event: B right | answer to A changed by the edit of B | answer to B changed by the edit of another key | joint with the memory of another document |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 43.89 | 15.31 | 99.76 | 31.83 | 50.49 | 51.22 | 37.91 | 38.14 | 0.00 |
| state | R | 3 | 63.14 | 10.47 | 99.99 | 53.55 | 65.63 | 66.20 | 28.06 | 27.79 | 0.01 |
| state | StepDecay | 3 | 51.39 | 12.59 | 99.87 | 39.92 | 58.09 | 58.36 | 32.74 | 32.92 | 0.00 |
| state | First | 1 | 47.63 | 14.53 | 99.60 | 36.65 | 53.33 | 53.63 | 36.50 | 36.43 | 0.00 |
| state | Identity | 3 | 73.68 | 0.02 | 73.68 | 65.39 | 73.74 | 73.67 | 0.01 | 0.01 | 0.00 |
| full | Direct | 3 | 95.92 | 0.98 | 99.74 | 94.43 | 84.88 | 84.61 | 14.95 | 15.26 | – |
| full | Question only | 3 | 0.38 | 0.42 | 0.38 | 0.00 | 0.36 | 0.38 | 0.36 | 0.38 | – |
| full | C | 1 | 93.12 | 1.78 | 99.95 | 91.23 | 92.07 | 92.83 | 6.43 | 5.85 | 93.02 |
| full | R | 1 | 92.57 | 1.95 | 99.90 | 90.62 | 91.67 | 91.62 | 6.27 | 6.88 | 92.13 |

## The carry changed at test time

Same weights. The coefficient is forced to 0 (as C) or 1 (as R) at the event alone, where the state before it stays the same, or to 1 at all steps without an event. Everything after a changed transition is recomputed.

| access | arm | carry | seeds | keep | update | stale | joint |
|---|---|---|---|---|---|---|---|
| state | C | as trained | 3 | 44.01 | 95.23 | 2.44 | 41.30 |
| state | C | 0 at the event | 3 | 43.95 | 95.21 | 2.48 | 41.23 |
| state | C | 1 at the event | 3 | 53.08 | 4.61 | 48.98 | 1.64 |
| state | C | 1 at the four other steps | 3 | 48.76 | 96.84 | 1.93 | 46.68 |
| state | R | as trained | 3 | 62.93 | 96.34 | 2.38 | 60.45 |
| state | R | 0 at the event | 3 | 0.36 | 42.39 | 0.04 | 0.29 |
| state | R | 1 at the event | 3 | 62.89 | 96.32 | 2.40 | 60.39 |
| state | R | 1 at the four other steps | 3 | 62.89 | 96.32 | 2.40 | 60.39 |
| state | StepDecay | as trained | 3 | 51.41 | 96.16 | 1.99 | 49.17 |
| state | StepDecay | 0 at the event | 3 | 42.86 | 99.98 | 0.01 | 42.85 |
| state | StepDecay | 1 at the event | 3 | 59.06 | 16.88 | 47.70 | 7.90 |
| state | StepDecay | 1 at the four other steps | 3 | 57.26 | 65.14 | 20.37 | 34.51 |
| state | First | as trained | 1 | 47.23 | 94.32 | 2.80 | 43.88 |
| state | First | 0 at the event | 1 | 47.33 | 94.37 | 2.73 | 43.97 |
| state | First | 1 at the event | 1 | 55.40 | 5.65 | 50.33 | 1.83 |
| state | First | 1 at the four other steps | 1 | 51.45 | 95.78 | 2.45 | 48.62 |
| full | C | as trained | 1 | 93.18 | 99.78 | 0.13 | 92.98 |
| full | C | 0 at the event | 1 | 93.17 | 99.77 | 0.15 | 92.95 |
| full | C | 1 at the event | 1 | 93.20 | 99.77 | 0.15 | 92.98 |
| full | C | 1 at the four other steps | 1 | 93.27 | 99.75 | 0.17 | 93.03 |
| full | R | as trained | 1 | 92.75 | 99.55 | 0.28 | 92.38 |
| full | R | 0 at the event | 1 | 92.67 | 99.55 | 0.28 | 92.30 |
| full | R | 1 at the event | 1 | 92.75 | 99.55 | 0.28 | 92.38 |
| full | R | 1 at the four other steps | 1 | 92.75 | 99.55 | 0.28 | 92.38 |

## Which updates know about the document?

A test-time intervention. The update is what a transition adds to the part of the state that its rule carries over. Here it is replaced by its mean over the documents of the batch, which says nothing about a single one. Target question alone in delayed recall.

| access | arm | mean update used | seeds | keep | update | stale | joint |
|---|---|---|---|---|---|---|---|
| state | C | nowhere, as trained | 3 | 44.01 | 95.23 | 2.44 | 41.30 |
| state | C | at the four steps without an event | 3 | 0.55 | 0.44 | 0.41 | 0.00 |
| state | C | at the event only | 3 | 0.53 | 0.51 | 0.42 | 0.01 |
| state | R | nowhere, as trained | 3 | 62.93 | 96.34 | 2.38 | 60.45 |
| state | R | at the four steps without an event | 3 | 61.46 | 97.43 | 1.61 | 59.63 |
| state | R | at the event only | 3 | 69.34 | 0.03 | 69.57 | 0.02 |
| state | StepDecay | nowhere, as trained | 3 | 51.41 | 96.16 | 1.99 | 49.17 |
| state | StepDecay | at the four steps without an event | 3 | 0.44 | 0.64 | 0.54 | 0.01 |
| state | StepDecay | at the event only | 3 | 42.66 | 0.17 | 42.71 | 0.05 |
| state | First | nowhere, as trained | 1 | 47.23 | 94.32 | 2.80 | 43.88 |
| state | First | at the four steps without an event | 1 | 0.42 | 0.45 | 0.53 | 0.02 |
| state | First | at the event only | 1 | 0.42 | 0.60 | 0.53 | 0.03 |

## What do the transitions do to the part of the state that is special to the document?

That part is the difference from the mean over the batch. The cosine compares it with the one in slot 1. The size of the update is relative to the part that is already in the state: near 0 it leaves the memory alone. For C the update is the whole next state. Medians over documents, K=6.

| access | arm | seeds | cosine with slot 1, at slots 2 to 6 | size of the update, after slots 1 to 5 |
|---|---|---|---|---|
| state | C | 3 | 0.73 / 0.67 / 0.54 / 0.52 / 0.49 | 2.45 / 1.01 / 0.66 / 1.50 / 1.11 |
| state | R | 3 | 0.97 / 0.97 / 0.82 / 0.81 / 0.78 | 0.28 / 0.05 / 0.67 / 0.08 / 0.19 |
| state | StepDecay | 3 | 0.85 / 0.84 / 0.66 / 0.58 / 0.52 | 2.11 / 0.05 / 0.62 / 1.80 / 0.42 |
| state | First | 1 | 0.97 / 0.73 / 0.58 / 0.54 / 0.52 | 0.32 / 1.93 / 0.71 / 1.56 / 0.98 |
| full | C | 1 | 0.35 / 0.77 / 0.70 / 0.73 / 0.72 | 1.30 / 0.70 / 1.00 / 0.96 / 0.97 |
| full | R | 1 | 0.74 / 0.66 / 0.61 / 0.57 / 0.54 | 1.31 / 0.48 / 0.33 / 0.25 / 0.20 |

## Cost of one document, K=6

Median over single documents on an otherwise idle GPU. Memory is what the reader receives.

| access | arm | seed | document_tokens | query_tokens | memory_elements | memory_bytes | write_passes | read_passes | write_ms | read_ms | read_ms_per_query_of_four | dtype | documents | device | precision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 17 | 68.00 | 3.00 | 768.00 | 3072.00 | 6.00 | 1.00 | 30.66 | 5.84 | 1.49 | float32 | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| state | R | 17 | 68.00 | 3.00 | 768.00 | 3072.00 | 6.00 | 1.00 | 30.61 | 5.80 | 1.49 | float32 | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| state | StepDecay | 17 | 68.00 | 3.00 | 768.00 | 3072.00 | 6.00 | 1.00 | 33.34 | 6.28 | 1.60 | float32 | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| state | First | 17 | 68.00 | 3.00 | 768.00 | 3072.00 | 6.00 | 1.00 | 30.45 | 5.77 | 1.48 | float32 | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| state | Identity | 17 | 68.00 | 3.00 | 768.00 | 3072.00 | 1.00 | 1.00 | 5.72 | 5.94 | 1.51 | float32 | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| full | Direct | 17 | 68.00 | 3.00 | 1345536.00 | 2691072.00 | 2.00 | 1.00 | 12.03 | 6.61 | 1.72 | bfloat16 | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| full | Question only | 17 | 68.00 | 3.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.04 | 5.96 | 1.50 | – | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| full | C | 17 | 68.00 | 3.00 | 1456128.00 | 2912256.00 | 8.00 | 1.00 | 42.90 | 6.52 | 1.70 | bfloat16 | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| full | R | 17 | 68.00 | 3.00 | 1456128.00 | 2912256.00 | 8.00 | 1.00 | 43.02 | 6.45 | 1.70 | bfloat16 | 25 | NVIDIA GeForce RTX 4090 | bf16 |

## Runs

| access | arm | seed | status | precision | device | commit | validation score by epoch | chosen epoch | updates | hours | peak memory, GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | cd4bb89 | 35.3 / 38.8 / 42.2 | 3 | 4689 | 0.96 | 6.80 |
| state | C | 29 | done | bf16 | NVIDIA GeForce RTX 4090 | 698a91c | 33.9 / 39.0 / 41.6 | 3 | 4689 | 0.91 | 6.80 |
| state | C | 43 | done | fp32 | Tesla V100S-PCIE-32GB | 66e7c24 | 34.7 / 38.5 / 38.7 | 3 | 4689 | 1.11 | 8.20 |
| state | R | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | cd4bb89 | 58.3 / 58.9 / 60.5 | 3 | 4689 | 0.91 | 6.80 |
| state | R | 29 | done | bf16 | NVIDIA GeForce RTX 4090 | 05d9015 | 57.7 / 58.3 / 61.0 | 3 | 4689 | 0.94 | 6.80 |
| state | R | 43 | done | fp32 | Tesla V100S-PCIE-32GB | 66e7c24 | 53.3 / 59.6 / 58.9 | 2 | 4689 | 1.45 | 8.20 |
| state | StepDecay | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | cd4bb89 | 43.3 / 46.4 / 50.6 | 3 | 4689 | 0.94 | 6.80 |
| state | StepDecay | 29 | done | bf16 | NVIDIA GeForce RTX 4090 | 0514f7b | 43.0 / 46.4 / 49.1 | 3 | 4689 | 0.86 | 6.80 |
| state | StepDecay | 43 | done | fp32 | Tesla V100S-PCIE-32GB | 3bcad8b | 41.5 / 49.0 / 50.4 | 3 | 4689 | 1.49 | 8.20 |
| state | First | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | fe28894 | 38.5 / 40.9 / 42.1 | 3 | 4689 | 0.98 | 6.80 |
| state | Identity | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | cd4bb89 | 0.0 / 0.0 / 0.0 | 2 | 4689 | 0.33 | 5.80 |
| state | Identity | 29 | done | bf16 | NVIDIA GeForce RTX 4090 | 0514f7b | 0.0 / 0.0 / 0.0 | 1 | 4689 | 0.35 | 5.80 |
| state | Identity | 43 | done | fp32 | Tesla V100S-PCIE-32GB | 3bcad8b | 0.0 / 0.0 / 0.0 | 1 | 4689 | 0.73 | 6.90 |
| full | Direct | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 66e7c24 | 88.2 / 90.9 / 94.6 | 3 | 4689 | 0.68 | 7.30 |
| full | Direct | 29 | done | bf16 | NVIDIA GeForce RTX 4090 | 3bcad8b | 87.3 / 91.3 / 91.9 | 3 | 4689 | 0.59 | 7.30 |
| full | Direct | 43 | done | fp32 | Tesla V100S-PCIE-32GB | 3bcad8b | 88.9 / 89.9 / 99.3 | 3 | 4689 | 0.87 | 9.70 |
| full | Question only | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 66e7c24 | 0.0 / 0.0 / 0.0 | 3 | 4689 | 0.17 | 2.30 |
| full | Question only | 29 | done | bf16 | NVIDIA GeForce RTX 4090 | 3bcad8b | 0.0 / 0.0 / 0.0 | 3 | 4689 | 0.17 | 2.30 |
| full | Question only | 43 | done | fp32 | Tesla V100S-PCIE-32GB | 66e7c24 | 0.0 / 0.0 / 0.0 | 3 | 4689 | 0.20 | 2.30 |
| full | C | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 92df34b | 88.5 / 91.5 / 92.7 | 3 | 4689 | 0.89 | 9.10 |
| full | R | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 92df34b | 87.9 / 90.8 / 92.5 | 3 | 4689 | 0.89 | 9.10 |
| full | StepDecay | 17 | missing | – | – | – | – | – | – | – | – |
| slot_kv | C | 17 | missing | – | – | – | – | – | – | – | – |
| slot_kv | R | 17 | missing | – | – | – | – | – | – | – | – |
| slot_kv | StepDecay | 17 | missing | – | – | – | – | – | – | – | – |

Further files: [motion.csv](motion.csv), [by_step_and_load.csv](by_step_and_load.csv), [predictions.csv.gz](predictions.csv.gz). Every table above is also a CSV file.
