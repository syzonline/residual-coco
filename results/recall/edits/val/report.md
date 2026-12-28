# One fact edited, another one kept: validation set

21 of 25 planned runs are scored, on 1,500 documents. Built by `python -m recall.analyze --study edits --split val` from saved predictions. Intervals are 95% bootstrap intervals over documents within each load. They do not include the spread between seeds, which is listed separately.

![figure](figure.png)

## Rates after the edit

Event before slot 3, K=6, mean over the loads 4, 8, 16. Keep: the untouched fact is right. Update: the edited fact has its new value. Stale: it still has the old one. Joint: both facts are right.

| access | arm | seeds | keep | update | stale | joint | joint per seed |
|---|---|---|---|---|---|---|---|
| state | C | 3 | 43.4 [42.2, 44.7] | 95.0 [94.4, 95.6] | 2.7 [2.2, 3.2] | 40.8 [39.5, 42.0] | 42.2 / 41.5 / 38.7 |
| state | R | 3 | 63.0 [61.8, 64.3] | 96.1 [95.6, 96.7] | 2.3 [1.9, 2.7] | 60.4 [59.1, 61.7] | 60.6 / 60.9 / 59.6 |
| state | StepDecay | 3 | 52.0 [50.8, 53.3] | 96.4 [95.8, 96.9] | 2.0 [1.6, 2.5] | 50.0 [48.7, 51.3] | 50.5 / 49.1 / 50.4 |
| state | First | 1 | 45.9 [43.8, 48.1] | 93.8 [92.6, 95.0] | 3.2 [2.3, 4.1] | 42.2 [40.0, 44.5] | 42.2 |
| state | Identity | 3 | 73.9 [72.7, 75.0] | 0.0 [0.0, 0.0] | 72.9 [71.7, 74.0] | 0.0 [0.0, 0.0] | 0.0 / 0.0 / 0.0 |
| full | Direct | 3 | 95.7 [95.1, 96.3] | 99.6 [99.4, 99.7] | 0.2 [0.1, 0.4] | 95.3 [94.6, 95.8] | 94.6 / 91.9 / 99.3 |
| full | Question only | 3 | 0.5 [0.3, 0.7] | 0.4 [0.3, 0.6] | 0.5 [0.3, 0.7] | 0.0 [0.0, 0.0] | 0.0 / 0.0 / 0.0 |
| full | C | 1 | 92.7 [91.4, 94.0] | 99.9 [99.8, 100.0] | 0.1 [0.0, 0.2] | 92.7 [91.3, 93.9] | 92.7 |
| full | R | 1 | 92.9 [91.6, 94.2] | 99.5 [99.1, 99.8] | 0.3 [0.1, 0.7] | 92.4 [91.1, 93.7] | 92.4 |

## Paired differences

| access | difference | rate | seeds | points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents |
|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | keep | 3 | 19.62 | [18.0, 21.2] | +18.3 / +19.7 / +20.9 | 1.33 | 777 | 166 | 1500 |
| state | R − C | update | 3 | 1.11 | [0.3, 1.9] | +2.3 / +0.5 / +0.6 | 1.00 | 184 | 140 | 1500 |
| state | R − C | stale | 3 | -0.42 | [-1.1, 0.2] | -0.7 / -0.3 / -0.3 | 0.21 | 88 | 103 | 1500 |
| state | R − C | joint | 3 | 19.58 | [17.9, 21.3] | +18.4 / +19.5 / +20.9 | 1.24 | 785 | 193 | 1500 |
| state | StepDecay − C | keep | 3 | 8.60 | [7.1, 10.1] | +7.6 / +7.3 / +10.9 | 2.03 | 550 | 254 | 1500 |
| state | StepDecay − C | update | 3 | 1.36 | [0.6, 2.1] | +3.2 / +0.1 / +0.7 | 1.63 | 176 | 113 | 1500 |
| state | StepDecay − C | stale | 3 | -0.67 | [-1.3, -0.1] | -1.6 / -0.1 / -0.3 | 0.82 | 67 | 98 | 1500 |
| state | StepDecay − C | joint | 3 | 9.20 | [7.6, 10.7] | +8.3 / +7.6 / +11.7 | 2.17 | 576 | 263 | 1500 |
| state | StepDecay − R | keep | 3 | -11.02 | [-12.5, -9.5] | -10.7 / -12.4 / -10.0 | 1.24 | 232 | 602 | 1500 |
| state | StepDecay − R | update | 3 | 0.24 | [-0.5, 1.0] | +0.9 / -0.3 / +0.1 | 0.64 | 147 | 135 | 1500 |
| state | StepDecay − R | stale | 3 | -0.24 | [-0.8, 0.4] | -0.9 / +0.3 / -0.1 | 0.62 | 73 | 88 | 1500 |
| state | StepDecay − R | joint | 3 | -10.38 | [-12.0, -8.8] | -10.1 / -11.9 / -9.2 | 1.36 | 265 | 610 | 1500 |
| state | First − C | keep | 1 | 1.13 | [-1.1, 3.5] | +1.1 | – | 169 | 152 | 1500 |
| state | First − C | update | 1 | -0.27 | [-1.6, 1.1] | -0.3 | – | 52 | 56 | 1500 |
| state | First − C | stale | 1 | 0.13 | [-0.9, 1.2] | +0.1 | – | 34 | 32 | 1500 |
| state | First − C | joint | 1 | 0.00 | [-2.3, 2.4] | +0.0 | – | 166 | 166 | 1500 |
| state | Identity − C | keep | 3 | 30.47 | [28.9, 32.0] | +28.6 / +30.9 / +31.9 | 1.70 | 980 | 78 | 1500 |
| state | Identity − C | update | 3 | -95.02 | [-95.6, -94.4] | -94.1 / -95.4 / -95.6 | 0.83 | 0 | 1500 | 1500 |
| state | Identity − C | stale | 3 | 70.16 | [68.9, 71.4] | +68.7 / +73.2 / +68.6 | 2.64 | 1402 | 1 | 1500 |
| state | Identity − C | joint | 3 | -40.80 | [-42.0, -39.5] | -42.2 / -41.5 / -38.7 | 1.83 | 0 | 1095 | 1500 |
| state | Identity − R | keep | 3 | 10.84 | [9.3, 12.4] | +10.3 / +11.2 / +11.0 | 0.45 | 580 | 229 | 1500 |
| state | Identity − R | update | 3 | -96.13 | [-96.7, -95.6] | -96.3 / -95.9 / -96.2 | 0.24 | 0 | 1500 | 1500 |
| state | Identity − R | stale | 3 | 70.58 | [69.3, 71.8] | +69.3 / +73.5 / +68.9 | 2.57 | 1397 | 3 | 1500 |
| state | Identity − R | joint | 3 | -60.38 | [-61.7, -59.1] | -60.6 / -60.9 / -59.6 | 0.69 | 0 | 1303 | 1500 |
| full | R − C | keep | 1 | 0.20 | [-1.5, 2.0] | +0.2 | – | 92 | 89 | 1500 |
| full | R − C | update | 1 | -0.47 | [-0.9, -0.1] | -0.5 | – | 1 | 8 | 1500 |
| full | R − C | stale | 1 | 0.27 | [0.0, 0.6] | +0.3 | – | 5 | 1 | 1500 |
| full | R − C | joint | 1 | -0.27 | [-2.1, 1.5] | -0.3 | – | 93 | 97 | 1500 |

## What the wrong answers are

Percent of all answers.

| access | arm | kept fact: right | kept fact: new value of the event | kept fact: other value of the document | kept fact: anything else | edited fact: right | edited fact: old value | edited fact: value of another key | edited fact: anything else |
|---|---|---|---|---|---|---|---|---|---|
| state | C | 43.42 | 15.36 | 24.71 | 16.51 | 95.02 | 2.71 | 1.49 | 0.78 |
| state | R | 63.04 | 10.31 | 21.69 | 4.96 | 96.13 | 2.29 | 1.13 | 0.44 |
| state | StepDecay | 52.02 | 12.87 | 24.49 | 10.62 | 96.38 | 2.04 | 1.20 | 0.38 |
| state | First | 45.93 | 15.00 | 25.00 | 14.07 | 93.80 | 3.20 | 2.13 | 0.87 |
| state | Identity | 73.89 | 0.00 | 23.91 | 2.20 | 0.00 | 72.87 | 25.11 | 2.02 |
| full | Direct | 95.71 | 1.07 | 3.22 | 0.00 | 99.56 | 0.22 | 0.22 | 0.00 |
| full | Question only | 0.49 | 0.42 | 3.24 | 95.84 | 0.44 | 0.49 | 3.29 | 95.78 |
| full | C | 92.73 | 1.60 | 5.67 | 0.00 | 99.93 | 0.07 | 0.00 | 0.00 |
| full | R | 92.93 | 2.13 | 4.93 | 0.00 | 99.47 | 0.33 | 0.20 | 0.00 |

## Control worlds

Worlds of the same length. The question never says whether its key was edited.

| access | arm | seeds | other key edited: B still right | other key edited: B answered with the new value | value repeated: B right | A right in both worlds of the twin | without an event: A right | without an event: B right | answer to A changed by the edit of B | answer to B changed by the edit of another key | joint with the memory of another document |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 42.71 | 16.44 | 99.69 | 31.36 | 49.91 | 50.56 | 39.07 | 39.56 | 0.00 |
| state | R | 3 | 62.93 | 11.27 | 100.00 | 53.84 | 66.49 | 65.42 | 27.67 | 28.11 | 0.00 |
| state | StepDecay | 3 | 51.09 | 13.60 | 99.91 | 40.38 | 58.36 | 58.24 | 32.67 | 33.31 | 0.00 |
| state | First | 1 | 45.67 | 15.60 | 99.13 | 35.47 | 53.73 | 53.27 | 38.00 | 37.07 | 0.00 |
| state | Identity | 3 | 72.87 | 0.00 | 72.87 | 65.49 | 73.89 | 72.87 | 0.07 | 0.07 | 0.00 |
| full | Direct | 3 | 95.53 | 1.38 | 99.62 | 94.51 | 84.20 | 84.56 | 15.51 | 15.56 | – |
| full | Question only | 3 | 0.49 | 0.44 | 0.49 | 0.00 | 0.49 | 0.49 | 0.00 | 0.00 | – |
| full | C | 1 | 92.73 | 2.07 | 99.93 | 90.80 | 93.07 | 91.73 | 5.87 | 7.13 | 92.53 |
| full | R | 1 | 91.20 | 2.53 | 100.00 | 91.13 | 91.40 | 91.00 | 7.33 | 7.13 | 92.33 |

## The carry changed at test time

Same weights. The coefficient is forced to 0 (as C) or 1 (as R) at the event alone, where the state before it stays the same, or to 1 at all steps without an event. Everything after a changed transition is recomputed.

| access | arm | carry | seeds | keep | update | stale | joint |
|---|---|---|---|---|---|---|---|
| state | C | as trained | 3 | 43.42 | 95.02 | 2.71 | 40.80 |
| state | C | 0 at the event | 3 | 43.47 | 95.00 | 2.71 | 40.84 |
| state | C | 1 at the event | 3 | 52.22 | 4.71 | 48.38 | 1.49 |
| state | C | 1 at the four other steps | 3 | 48.98 | 96.29 | 2.40 | 46.71 |
| state | R | as trained | 3 | 63.04 | 96.13 | 2.29 | 60.38 |
| state | R | 0 at the event | 3 | 0.36 | 42.42 | 0.00 | 0.33 |
| state | R | 1 at the event | 3 | 63.07 | 96.09 | 2.31 | 60.36 |
| state | R | 1 at the four other steps | 3 | 63.07 | 96.09 | 2.31 | 60.36 |
| state | StepDecay | as trained | 3 | 52.02 | 96.38 | 2.04 | 50.00 |
| state | StepDecay | 0 at the event | 3 | 43.00 | 99.98 | 0.00 | 43.00 |
| state | StepDecay | 1 at the event | 3 | 59.87 | 17.36 | 46.53 | 8.49 |
| state | StepDecay | 1 at the four other steps | 3 | 57.18 | 65.40 | 19.91 | 34.64 |
| state | First | as trained | 1 | 45.93 | 93.80 | 3.20 | 42.20 |
| state | First | 0 at the event | 1 | 45.87 | 93.80 | 3.20 | 42.07 |
| state | First | 1 at the event | 1 | 56.27 | 7.53 | 50.00 | 2.87 |
| state | First | 1 at the four other steps | 1 | 50.87 | 95.80 | 2.40 | 47.87 |
| full | C | as trained | 1 | 92.73 | 99.93 | 0.07 | 92.67 |
| full | C | 0 at the event | 1 | 92.80 | 99.93 | 0.07 | 92.73 |
| full | C | 1 at the event | 1 | 92.87 | 99.93 | 0.07 | 92.80 |
| full | C | 1 at the four other steps | 1 | 92.93 | 99.80 | 0.20 | 92.73 |
| full | R | as trained | 1 | 92.93 | 99.47 | 0.33 | 92.40 |
| full | R | 0 at the event | 1 | 93.13 | 99.47 | 0.33 | 92.60 |
| full | R | 1 at the event | 1 | 93.00 | 99.53 | 0.33 | 92.53 |
| full | R | 1 at the four other steps | 1 | 93.00 | 99.53 | 0.33 | 92.53 |

## Which updates know about the document?

A test-time intervention. The update is what a transition adds to the part of the state that its rule carries over. Here it is replaced by its mean over the documents of the batch, which says nothing about a single one. Target question alone in delayed recall.

| access | arm | mean update used | seeds | keep | update | stale | joint |
|---|---|---|---|---|---|---|---|
| state | C | nowhere, as trained | 3 | 43.42 | 95.02 | 2.71 | 40.80 |
| state | C | at the four steps without an event | 3 | 0.42 | 0.38 | 0.31 | 0.00 |
| state | C | at the event only | 3 | 0.40 | 0.40 | 0.27 | 0.00 |
| state | R | nowhere, as trained | 3 | 63.04 | 96.13 | 2.29 | 60.38 |
| state | R | at the four steps without an event | 3 | 61.73 | 97.13 | 1.84 | 59.76 |
| state | R | at the event only | 3 | 69.07 | 0.00 | 68.71 | 0.00 |
| state | StepDecay | nowhere, as trained | 3 | 52.02 | 96.38 | 2.04 | 50.00 |
| state | StepDecay | at the four steps without an event | 3 | 0.56 | 0.53 | 0.42 | 0.00 |
| state | StepDecay | at the event only | 3 | 43.71 | 0.24 | 43.04 | 0.13 |
| state | First | nowhere, as trained | 1 | 45.93 | 93.80 | 3.20 | 42.20 |
| state | First | at the four steps without an event | 1 | 0.53 | 0.47 | 0.13 | 0.00 |
| state | First | at the event only | 1 | 0.67 | 0.67 | 0.40 | 0.00 |

## What do the transitions do to the part of the state that is special to the document?

That part is the difference from the mean over the batch. The cosine compares it with the one in slot 1. The size of the update is relative to the part that is already in the state: near 0 it leaves the memory alone. For C the update is the whole next state. Medians over documents, K=6.

| access | arm | seeds | cosine with slot 1, at slots 2 to 6 | size of the update, after slots 1 to 5 |
|---|---|---|---|---|
| state | C | 3 | 0.73 / 0.67 / 0.54 / 0.52 / 0.49 | 2.46 / 1.01 / 0.66 / 1.50 / 1.11 |
| state | R | 3 | 0.97 / 0.97 / 0.82 / 0.81 / 0.78 | 0.28 / 0.05 / 0.67 / 0.08 / 0.19 |
| state | StepDecay | 3 | 0.85 / 0.84 / 0.66 / 0.58 / 0.52 | 2.11 / 0.05 / 0.62 / 1.81 / 0.42 |
| state | First | 1 | 0.97 / 0.72 / 0.58 / 0.54 / 0.52 | 0.32 / 1.94 / 0.71 / 1.57 / 0.97 |
| full | C | 1 | 0.36 / 0.78 / 0.70 / 0.73 / 0.72 | 1.30 / 0.71 / 1.00 / 0.96 / 0.97 |
| full | R | 1 | 0.74 / 0.66 / 0.61 / 0.56 / 0.53 | 1.32 / 0.48 / 0.33 / 0.25 / 0.20 |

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
