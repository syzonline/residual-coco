# Delayed key-value recall: validation set

37 of 37 planned runs are scored, on 3,000 documents. Built by `python -m recall.analyze --study static --split val` from saved predictions. Intervals are 95% bootstrap intervals over documents within each load. They do not include the spread between seeds, which is listed separately.

![figure](figure.png)

## Recall by arm

Percent of questions answered with the right token, no cue. Mean over the loads 2, 4, 8, 16, up to four questions per document, every document counted once. K is the number of slots before the question. One model per arm and seed serves all budgets.

| access | arm | seeds | K=1 | K=2 | K=4 | K=6 | K=12, not trained | 95% CI at K=6 | per seed at K=6 | answer NLL | answer is a value of the document |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 76.90 | 73.72 | 67.00 | 58.01 | 22.61 | [57.5, 58.5] | 56.4 / 60.9 / 56.7 | 1.77 | 80.60 |
| state | R | 3 | 78.73 | 77.70 | 75.46 | 73.24 | 67.64 | [72.8, 73.7] | 71.9 / 75.4 / 72.4 | 0.98 | 94.68 |
| state | StepDecay | 3 | 78.20 | 76.39 | 71.26 | 62.20 | 16.86 | [61.7, 62.7] | 60.7 / 63.9 / 62.0 | 1.57 | 84.52 |
| state | Identity | 3 | – | – | – | 80.40 | – | [80.0, 80.8] | 80.1 / 81.6 / 79.5 | 0.61 | 98.72 |
| state | First | 1 | 77.15 | 75.50 | 66.42 | 56.73 | 18.70 | [55.9, 57.6] | 56.7 | 1.85 | 78.24 |
| full | Direct | 3 | – | – | – | 99.57 | – | [99.5, 99.7] | 99.6 / 99.1 / 100.0 | 0.02 | 100.00 |
| full | Question only | 3 | – | – | – | 0.36 | – | [0.3, 0.4] | 0.3 / 0.4 / 0.4 | 5.56 | 2.74 |
| full | C | 3 | 99.26 | 99.27 | 99.35 | 99.32 | 92.64 | [99.2, 99.4] | 99.2 / 98.8 / 100.0 | 0.02 | 100.00 |
| full | R | 3 | 99.52 | 99.38 | 99.50 | 99.48 | 97.26 | [99.4, 99.6] | 99.3 / 99.2 / 100.0 | 0.02 | 100.00 |
| full | StepDecay | 1 | 98.98 | 98.99 | 98.91 | 99.16 | 96.54 | [98.9, 99.4] | 99.2 | 0.02 | 100.00 |
| full | Pause | 1 | 99.41 | 99.36 | 99.39 | 99.36 | 97.90 | [99.2, 99.5] | 99.4 | 0.02 | 100.00 |
| slot_kv | C | 3 | 79.25 | 80.37 | 81.98 | 82.34 | 71.00 | [81.9, 82.8] | 81.0 / 83.9 / 82.1 | 0.50 | 99.38 |
| slot_kv | R | 3 | 79.85 | 81.63 | 81.70 | 81.77 | 72.13 | [81.3, 82.2] | 81.8 / 82.0 / 81.6 | 0.54 | 99.07 |
| slot_kv | StepDecay | 1 | 80.58 | 82.06 | 82.19 | 82.89 | 74.86 | [82.2, 83.6] | 82.9 | 0.51 | 99.34 |
| slot_kv | Pause | 1 | 74.74 | 75.50 | 74.92 | 75.17 | 70.60 | [74.4, 76.0] | 75.2 | 0.83 | 98.60 |
| slot_kv | Gist | 1 | 72.38 | 75.84 | 81.39 | 83.21 | – | [82.5, 83.9] | 83.2 | 0.44 | 99.95 |
| vectors | RMT | 1 | 79.75 | 83.10 | 84.99 | 84.49 | – | [83.8, 85.2] | 84.5 | 0.45 | 99.57 |

## Paired differences

| access | difference | K | seeds | recall, points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents | answer NLL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | 1 | 3 | 1.83 | [1.3, 2.4] | +1.2 / +2.7 / +1.7 | 0.79 | 692 | 481 | 2000 | -0.05 [-0.07, -0.04] |
| state | R − C | 2 | 3 | 3.98 | [3.4, 4.6] | +3.6 / +4.5 / +3.8 | 0.47 | 818 | 394 | 2000 | -0.14 [-0.16, -0.12] |
| state | R − C | 4 | 3 | 8.46 | [7.9, 9.0] | +8.5 / +8.3 / +8.6 | 0.17 | 1069 | 262 | 2000 | -0.40 [-0.42, -0.38] |
| state | R − C | 6 | 3 | 15.23 | [14.6, 15.9] | +15.5 / +14.5 / +15.7 | 0.68 | 1342 | 132 | 2000 | -0.79 [-0.81, -0.77] |
| state | R − C | change from 1 to 6 | 3 | 13.39 | [12.7, 14.0] | +14.3 / +11.8 / +14.1 | 1.43 | 1268 | 158 | 2000 | – |
| state | StepDecay − C | 1 | 3 | 1.31 | [0.8, 1.8] | +1.1 / +1.6 / +1.2 | 0.29 | 666 | 512 | 2000 | -0.03 [-0.04, -0.02] |
| state | StepDecay − C | 2 | 3 | 2.67 | [2.1, 3.2] | +2.3 / +2.9 / +2.8 | 0.36 | 723 | 450 | 2000 | -0.10 [-0.11, -0.08] |
| state | StepDecay − C | 4 | 3 | 4.26 | [3.7, 4.8] | +4.3 / +4.0 / +4.5 | 0.22 | 864 | 414 | 2000 | -0.22 [-0.24, -0.20] |
| state | StepDecay − C | 6 | 3 | 4.19 | [3.6, 4.8] | +4.3 / +3.0 / +5.3 | 1.14 | 876 | 445 | 2000 | -0.20 [-0.22, -0.17] |
| state | StepDecay − C | change from 1 to 6 | 3 | 2.88 | [2.2, 3.6] | +3.2 / +1.4 / +4.1 | 1.38 | 813 | 545 | 2000 | – |
| state | StepDecay − R | 1 | 3 | -0.53 | [-1.0, -0.0] | -0.1 / -1.1 / -0.4 | 0.50 | 541 | 610 | 2000 | +0.02 [0.01, 0.04] |
| state | StepDecay − R | 2 | 3 | -1.31 | [-1.9, -0.8] | -1.4 / -1.6 / -1.0 | 0.29 | 517 | 665 | 2000 | +0.04 [0.03, 0.06] |
| state | StepDecay − R | 4 | 3 | -4.20 | [-4.8, -3.6] | -4.2 / -4.2 / -4.2 | 0.05 | 402 | 842 | 2000 | +0.18 [0.16, 0.19] |
| state | StepDecay − R | 6 | 3 | -11.03 | [-11.6, -10.5] | -11.2 / -11.4 / -10.4 | 0.53 | 190 | 1205 | 2000 | +0.60 [0.58, 0.62] |
| state | StepDecay − R | change from 1 to 6 | 3 | -10.51 | [-11.1, -9.9] | -11.2 / -10.4 / -10.0 | 0.60 | 187 | 1148 | 2000 | – |
| state | First − C | 1 | 1 | 0.23 | [-0.7, 1.2] | +0.2 | – | 429 | 403 | 2000 | -0.01 [-0.03, 0.02] |
| state | First − C | 2 | 1 | 2.10 | [1.2, 3.1] | +2.1 | – | 498 | 373 | 2000 | -0.09 [-0.11, -0.06] |
| state | First − C | 4 | 1 | 0.44 | [-0.6, 1.5] | +0.4 | – | 482 | 450 | 2000 | -0.03 [-0.06, 0.00] |
| state | First − C | 6 | 1 | 0.30 | [-0.8, 1.4] | +0.3 | – | 486 | 475 | 2000 | +0.01 [-0.03, 0.05] |
| state | First − C | change from 1 to 6 | 1 | 0.07 | [-1.2, 1.3] | +0.1 | – | 545 | 533 | 2000 | – |
| state | Identity − C | 1 | 3 | 3.50 | [3.0, 4.1] | +3.2 / +3.8 / +3.5 | 0.29 | 802 | 405 | 2000 | -0.11 [-0.13, -0.10] |
| state | Identity − C | 2 | 3 | 6.68 | [6.1, 7.3] | +6.7 / +6.7 / +6.6 | 0.06 | 975 | 308 | 2000 | -0.26 [-0.28, -0.25] |
| state | Identity − C | 4 | 3 | 13.40 | [12.8, 14.0] | +14.1 / +12.7 / +13.4 | 0.75 | 1268 | 132 | 2000 | -0.65 [-0.67, -0.63] |
| state | Identity − C | 6 | 3 | 22.39 | [21.8, 23.0] | +23.7 / +20.7 / +22.8 | 1.54 | 1519 | 44 | 2000 | -1.16 [-1.18, -1.14] |
| state | Identity − R | 1 | 3 | 1.67 | [1.1, 2.2] | +2.1 / +1.1 / +1.9 | 0.51 | 694 | 467 | 2000 | -0.06 [-0.08, -0.05] |
| state | Identity − R | 2 | 3 | 2.70 | [2.1, 3.2] | +3.1 / +2.2 / +2.8 | 0.48 | 750 | 406 | 2000 | -0.12 [-0.14, -0.11] |
| state | Identity − R | 4 | 3 | 4.94 | [4.4, 5.5] | +5.6 / +4.4 / +4.8 | 0.64 | 864 | 325 | 2000 | -0.25 [-0.27, -0.23] |
| state | Identity − R | 6 | 3 | 7.16 | [6.6, 7.7] | +8.2 / +6.2 / +7.0 | 0.99 | 985 | 263 | 2000 | -0.37 [-0.39, -0.35] |
| full | R − C | 1 | 3 | 0.26 | [0.1, 0.4] | +0.2 / +0.6 / -0.0 | 0.34 | 149 | 93 | 2000 | -0.01 [-0.01, -0.00] |
| full | R − C | 2 | 3 | 0.11 | [-0.0, 0.3] | +0.0 / +0.3 / +0.0 | 0.16 | 138 | 114 | 2000 | -0.00 [-0.01, 0.00] |
| full | R − C | 4 | 3 | 0.15 | [0.0, 0.3] | +0.1 / +0.3 / +0.0 | 0.12 | 131 | 103 | 2000 | -0.01 [-0.01, -0.00] |
| full | R − C | 6 | 3 | 0.16 | [0.0, 0.3] | +0.0 / +0.4 / +0.0 | 0.23 | 136 | 105 | 2000 | -0.01 [-0.01, -0.00] |
| full | R − C | change from 1 to 6 | 3 | -0.10 | [-0.2, 0.0] | -0.1 / -0.2 / +0.1 | 0.14 | 58 | 81 | 2000 | – |
| full | StepDecay − C | 1 | 1 | -0.14 | [-0.4, 0.2] | -0.1 | – | 62 | 72 | 2000 | -0.00 [-0.01, 0.01] |
| full | StepDecay − C | 2 | 1 | -0.26 | [-0.6, 0.0] | -0.3 | – | 53 | 73 | 2000 | +0.00 [-0.01, 0.01] |
| full | StepDecay − C | 4 | 1 | -0.33 | [-0.6, -0.0] | -0.3 | – | 54 | 78 | 2000 | +0.00 [-0.01, 0.01] |
| full | StepDecay − C | 6 | 1 | -0.09 | [-0.4, 0.2] | -0.1 | – | 53 | 58 | 2000 | -0.00 [-0.01, 0.01] |
| full | StepDecay − C | change from 1 to 6 | 1 | 0.05 | [-0.2, 0.3] | +0.1 | – | 39 | 34 | 2000 | – |
| full | StepDecay − R | 1 | 1 | -0.33 | [-0.6, -0.0] | -0.3 | – | 51 | 77 | 2000 | +0.00 [-0.00, 0.01] |
| full | StepDecay − R | 2 | 1 | -0.29 | [-0.6, 0.0] | -0.3 | – | 51 | 76 | 2000 | +0.01 [-0.00, 0.02] |
| full | StepDecay − R | 4 | 1 | -0.45 | [-0.8, -0.2] | -0.5 | – | 48 | 81 | 2000 | +0.01 [0.00, 0.02] |
| full | StepDecay − R | 6 | 1 | -0.12 | [-0.4, 0.2] | -0.1 | – | 53 | 62 | 2000 | +0.00 [-0.01, 0.01] |
| full | StepDecay − R | change from 1 to 6 | 1 | 0.20 | [0.0, 0.4] | +0.2 | – | 38 | 21 | 2000 | – |
| slot_kv | R − C | 1 | 3 | 0.60 | [0.1, 1.1] | +1.5 / -0.0 / +0.4 | 0.77 | 609 | 533 | 2000 | -0.01 [-0.02, 0.01] |
| slot_kv | R − C | 2 | 3 | 1.26 | [0.7, 1.8] | +2.5 / +0.4 / +0.9 | 1.10 | 645 | 517 | 2000 | -0.06 [-0.07, -0.04] |
| slot_kv | R − C | 4 | 3 | -0.28 | [-0.8, 0.3] | +1.0 / -0.9 / -1.0 | 1.11 | 575 | 600 | 2000 | +0.03 [0.01, 0.04] |
| slot_kv | R − C | 6 | 3 | -0.57 | [-1.1, -0.0] | +0.8 / -1.9 / -0.5 | 1.35 | 544 | 610 | 2000 | +0.04 [0.03, 0.06] |
| slot_kv | R − C | change from 1 to 6 | 3 | -1.18 | [-1.6, -0.7] | -0.7 / -1.9 / -0.9 | 0.64 | 422 | 558 | 2000 | – |
| slot_kv | StepDecay − C | 1 | 1 | 2.16 | [1.2, 3.1] | +2.2 | – | 464 | 343 | 2000 | -0.07 [-0.10, -0.04] |
| slot_kv | StepDecay − C | 2 | 1 | 3.11 | [2.2, 4.0] | +3.1 | – | 499 | 305 | 2000 | -0.11 [-0.14, -0.09] |
| slot_kv | StepDecay − C | 4 | 1 | 1.75 | [0.8, 2.7] | +1.8 | – | 459 | 353 | 2000 | -0.04 [-0.06, -0.01] |
| slot_kv | StepDecay − C | 6 | 1 | 1.88 | [0.9, 2.8] | +1.9 | – | 474 | 354 | 2000 | -0.04 [-0.06, -0.01] |
| slot_kv | StepDecay − C | change from 1 to 6 | 1 | -0.29 | [-1.1, 0.5] | -0.3 | – | 308 | 325 | 2000 | – |
| slot_kv | StepDecay − R | 1 | 1 | 0.70 | [-0.2, 1.6] | +0.7 | – | 414 | 368 | 2000 | -0.03 [-0.05, 0.00] |
| slot_kv | StepDecay − R | 2 | 1 | 0.61 | [-0.3, 1.5] | +0.6 | – | 421 | 376 | 2000 | -0.02 [-0.04, 0.01] |
| slot_kv | StepDecay − R | 4 | 1 | 0.75 | [-0.2, 1.7] | +0.8 | – | 414 | 357 | 2000 | -0.02 [-0.05, 0.00] |
| slot_kv | StepDecay − R | 6 | 1 | 1.11 | [0.2, 2.0] | +1.1 | – | 425 | 351 | 2000 | -0.03 [-0.06, -0.01] |
| slot_kv | StepDecay − R | change from 1 to 6 | 1 | 0.41 | [-0.3, 1.1] | +0.4 | – | 284 | 251 | 2000 | – |

## Cues, K=6

The target question alone. A cue names a key before the records and never its value. A wrong cue names another key.

| access | arm | seeds | no cue | cue | wrong cue | cue − no cue | no cue, filled to 32 records | cue, filled to 32 records |
|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 58.45 | 99.95 | 2.13 | +41.5 [40.5, 42.5] | 58.37 | 99.98 |
| state | R | 3 | 73.08 | 99.95 | 36.28 | +26.9 [25.9, 27.8] | 73.07 | 99.97 |
| state | StepDecay | 3 | 62.02 | 99.93 | 9.87 | +37.9 [36.9, 38.9] | 61.35 | 99.95 |
| state | Identity | 3 | 79.95 | 95.72 | 60.25 | +15.8 [14.9, 16.6] | 79.30 | 94.70 |
| state | First | 1 | 57.50 | 99.95 | 5.35 | +42.4 [40.8, 44.1] | 57.65 | 100.00 |
| full | Direct | 3 | 99.55 | 99.65 | 99.20 | +0.1 [-0.1, 0.3] | 99.52 | 99.80 |
| full | Question only | 3 | 0.48 | 0.50 | 0.50 | +0.0 [-0.1, 0.1] | 0.50 | 0.50 |
| full | C | 3 | 99.27 | 99.53 | 98.93 | +0.3 [0.1, 0.5] | 99.43 | 99.72 |
| full | R | 3 | 99.50 | 99.65 | 99.20 | +0.1 [-0.0, 0.3] | 99.72 | 99.83 |
| full | StepDecay | 1 | 99.15 | 99.65 | 98.80 | +0.5 [0.1, 1.0] | 99.35 | 100.00 |
| full | Pause | 1 | 99.25 | 99.95 | 99.10 | +0.7 [0.4, 1.1] | 99.40 | 99.85 |
| slot_kv | C | 3 | 82.27 | 99.97 | 47.03 | +17.7 [16.8, 18.6] | 81.30 | 100.00 |
| slot_kv | R | 3 | 81.62 | 99.97 | 49.15 | +18.4 [17.5, 19.2] | 81.65 | 99.98 |
| slot_kv | StepDecay | 1 | 82.30 | 100.00 | 50.95 | +17.7 [16.2, 19.2] | 82.35 | 100.00 |
| slot_kv | Pause | 1 | 74.80 | 99.95 | 12.80 | +25.1 [23.5, 26.9] | 74.40 | 100.00 |
| slot_kv | Gist | 1 | 82.45 | 100.00 | 16.60 | +17.5 [16.0, 19.1] | 83.75 | 100.00 |
| vectors | RMT | 1 | 84.60 | 99.95 | 59.80 | +15.3 [13.9, 16.8] | 84.95 | 100.00 |

## Does the answer follow the memory? K=6

The edited world is the same document with one value replaced. The last two columns compare the memory of another document of the same load with the intact one.

| access | arm | seeds | edited fact right in both worlds | answers the old value in the edited world | other fact right in both worlds | memory of another document | intact memory |
|---|---|---|---|---|---|---|---|
| state | C | 3 | 46.85 | 0.07 | 52.57 | 0.30 | 58.45 |
| state | R | 3 | 64.58 | 0.03 | 69.33 | 0.38 | 73.08 |
| state | StepDecay | 3 | 51.55 | 0.02 | 57.17 | 0.33 | 62.02 |
| state | Identity | 3 | 73.47 | 0.00 | 77.38 | 0.42 | 79.95 |
| state | First | 1 | 46.40 | 0.00 | 50.70 | 0.40 | 57.50 |
| full | Direct | 3 | 99.33 | 0.00 | 99.63 | – | 99.55 |
| full | Question only | 3 | 0.00 | 0.47 | 0.25 | – | 0.48 |
| full | C | 3 | 99.05 | 0.00 | 99.27 | 99.23 | 99.27 |
| full | R | 3 | 99.33 | 0.00 | 99.50 | 99.47 | 99.50 |
| full | StepDecay | 1 | 98.40 | 0.00 | 99.00 | 99.25 | 99.15 |
| full | Pause | 1 | 99.10 | 0.00 | 99.60 | 99.20 | 99.25 |
| slot_kv | C | 3 | 75.78 | 0.00 | 79.65 | 0.48 | 82.27 |
| slot_kv | R | 3 | 75.23 | 0.00 | 79.12 | 0.38 | 81.62 |
| slot_kv | StepDecay | 1 | 75.40 | 0.00 | 79.20 | 0.20 | 82.30 |
| slot_kv | Pause | 1 | 66.65 | 0.00 | 70.90 | 0.35 | 74.80 |
| slot_kv | Gist | 1 | 77.05 | 0.00 | 79.95 | 0.50 | 82.45 |
| vectors | RMT | 1 | 79.35 | 0.00 | 83.20 | 0.50 | 84.60 |

## One writer, two readouts, K=6

A test-time intervention on the arms trained with full access: the reader keeps its positions and loses everything but the slots.

| access | arm | seeds | reader sees everything | same writer, reader sees the slots only |
|---|---|---|---|---|
| full | C | 3 | 99.27 | 9.4 [8.7, 10.1] |
| full | R | 3 | 99.50 | 5.8 [5.2, 6.4] |
| full | StepDecay | 1 | 99.15 | 3.4 [2.6, 4.2] |
| full | Pause | 1 | 99.25 | 0.8 [0.4, 1.2] |

## Weights of one rule run with another

The trained weights stay, only the carry changes at test time.

| access | arm | run with the rule of | seeds | K=1 | K=2 | K=4 | K=6 |
|---|---|---|---|---|---|---|---|
| state | C | R | 3 | 77.23 | 75.13 | 72.78 | 71.25 |
| state | C | StepDecay | 3 | 77.23 | 75.13 | 70.65 | 63.70 |
| state | C | First | 3 | 77.23 | 75.13 | 68.02 | 59.47 |
| state | R | C | 3 | 78.63 | 74.40 | 55.13 | 25.40 |
| state | R | StepDecay | 3 | 78.63 | 77.10 | 70.82 | 49.03 |
| state | R | First | 3 | 78.63 | 77.10 | 61.13 | 32.65 |
| state | StepDecay | C | 3 | 78.78 | 74.22 | 66.20 | 52.68 |
| state | StepDecay | R | 3 | 78.78 | 76.52 | 74.25 | 72.22 |
| state | StepDecay | First | 3 | 78.78 | 76.52 | 67.78 | 55.58 |
| state | First | C | 1 | 78.50 | 73.55 | 65.60 | 55.15 |
| state | First | R | 1 | 78.50 | 76.00 | 73.35 | 71.75 |
| state | First | StepDecay | 1 | 78.50 | 76.00 | 70.80 | 62.50 |

## Which updates know about the document?

A test-time intervention. The update is what a transition adds to the part of the state that its rule carries over. Here it is replaced by its mean over the documents of the batch, which says nothing about a single one. Target question alone in delayed recall.

| access | arm | seeds | as trained, K=6 | mean updates, K=2 | mean updates, K=4 | mean updates, K=6 | mean updates − as trained, K=6 |
|---|---|---|---|---|---|---|---|
| state | C | 3 | 58.45 | 0.62 | 0.55 | 0.53 | -57.9 [-58.9, -56.9] |
| state | R | 3 | 73.08 | 69.20 | 32.18 | 9.47 | -63.6 [-64.8, -62.5] |
| state | StepDecay | 3 | 62.02 | 70.33 | 1.45 | 0.33 | -61.7 [-62.7, -60.7] |
| state | First | 1 | 57.50 | 70.15 | 0.15 | 0.25 | -57.2 [-58.9, -55.6] |

## What do the transitions do to the part of the state that is special to the document?

That part is the difference from the mean over the batch. The cosine compares it with the one in slot 1. The size of the update is relative to the part that is already in the state: near 0 it leaves the memory alone. For C the update is the whole next state. Medians over documents, K=6.

| access | arm | seeds | cosine with slot 1, at slots 2 to 6 | size of the update, after slots 1 to 5 |
|---|---|---|---|---|
| state | C | 3 | 0.71 / 0.66 / 0.60 / 0.55 / 0.50 | 3.16 / 1.02 / 1.01 / 1.00 / 1.00 |
| state | R | 3 | 0.86 / 0.79 / 0.74 / 0.71 / 0.68 | 1.60 / 0.61 / 0.39 / 0.29 / 0.23 |
| state | StepDecay | 3 | 0.85 / 0.75 / 0.67 / 0.60 / 0.54 | 1.96 / 0.74 / 0.60 / 0.70 / 0.85 |
| state | First | 1 | 0.87 / 0.67 / 0.62 / 0.57 / 0.52 | 1.84 / 0.92 / 0.96 / 1.02 / 0.99 |
| full | C | 3 | 0.62 / 0.71 / 0.70 / 0.70 / 0.70 | 1.46 / 0.82 / 0.98 / 0.97 / 0.98 |
| full | R | 3 | 0.82 / 0.73 / 0.68 / 0.65 / 0.62 | 1.24 / 0.59 / 0.38 / 0.28 / 0.22 |
| full | StepDecay | 1 | 0.80 / 0.63 / 0.55 / 0.54 / 0.56 | 1.27 / 0.58 / 0.48 / 0.61 / 0.80 |
| slot_kv | C | 3 | 0.47 / 0.71 / 0.40 / 0.55 / 0.39 | 1.64 / 0.64 / 1.35 / 0.74 / 1.20 |
| slot_kv | R | 3 | 0.77 / 0.70 / 0.64 / 0.61 / 0.59 | 1.52 / 0.60 / 0.41 / 0.30 / 0.24 |
| slot_kv | StepDecay | 1 | 0.76 / 0.62 / 0.65 / 0.43 / 0.71 | 1.53 / 0.58 / 0.53 / 0.90 / 0.68 |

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

## Cost of one document, K=6

Median over single documents on an otherwise idle GPU. Memory is what the reader receives.

| access | arm | seed | document_tokens | query_tokens | memory_elements | memory_bytes | write_passes | read_passes | write_ms | read_ms | read_ms_per_query_of_four | dtype | documents | device | precision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 17 | 68.00 | 3.00 | 768.00 | 3072.00 | 6.00 | 1.00 | 30.15 | 5.92 | 1.49 | float32 | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| state | R | 17 | 68.00 | 3.00 | 768.00 | 3072.00 | 6.00 | 1.00 | 29.67 | 5.78 | 1.48 | float32 | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| state | StepDecay | 17 | 68.00 | 3.00 | 768.00 | 3072.00 | 6.00 | 1.00 | 30.68 | 5.98 | 1.52 | float32 | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| state | Identity | 17 | 68.00 | 3.00 | 768.00 | 3072.00 | 1.00 | 1.00 | 6.03 | 6.25 | 1.59 | float32 | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| state | First | 17 | 68.00 | 3.00 | 768.00 | 3072.00 | 6.00 | 1.00 | 30.01 | 5.85 | 1.49 | float32 | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| full | Direct | 17 | 68.00 | 3.00 | 1253376.00 | 2506752.00 | 1.00 | 1.00 | 5.74 | 6.73 | 1.73 | bfloat16 | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| full | Question only | 17 | 68.00 | 3.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.04 | 5.95 | 1.50 | – | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| full | C | 17 | 68.00 | 3.00 | 1363968.00 | 2727936.00 | 7.00 | 1.00 | 39.66 | 6.99 | 1.82 | bfloat16 | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| full | R | 17 | 68.00 | 3.00 | 1363968.00 | 2727936.00 | 7.00 | 1.00 | 36.74 | 6.50 | 1.69 | bfloat16 | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| full | StepDecay | 17 | 68.00 | 3.00 | 1363968.00 | 2727936.00 | 7.00 | 1.00 | 36.31 | 6.40 | 1.68 | bfloat16 | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| full | Pause | 17 | 68.00 | 3.00 | 1363968.00 | 2727936.00 | 7.00 | 1.00 | 36.55 | 6.53 | 1.69 | bfloat16 | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| slot_kv | C | 17 | 68.00 | 3.00 | 110592.00 | 221184.00 | 7.00 | 1.00 | 36.74 | 6.44 | 1.67 | bfloat16 | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| slot_kv | R | 17 | 68.00 | 3.00 | 110592.00 | 221184.00 | 7.00 | 1.00 | 37.60 | 6.52 | 1.70 | bfloat16 | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| slot_kv | StepDecay | 17 | 68.00 | 3.00 | 110592.00 | 221184.00 | 7.00 | 1.00 | 36.96 | 6.45 | 1.67 | bfloat16 | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| slot_kv | Pause | 17 | 68.00 | 3.00 | 110592.00 | 221184.00 | 7.00 | 1.00 | 37.61 | 6.61 | 1.73 | bfloat16 | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| slot_kv | Gist | 17 | 68.00 | 3.00 | 110592.00 | 221184.00 | 7.00 | 1.00 | 36.27 | 6.43 | 1.67 | bfloat16 | 25 | NVIDIA GeForce RTX 4090 | bf16 |
| vectors | RMT | 17 | 68.00 | 3.00 | 4608.00 | 18432.00 | 2.00 | 1.00 | 11.72 | 5.87 | 1.52 | float32 | 25 | NVIDIA GeForce RTX 4090 | bf16 |

## Runs

| access | arm | seed | status | precision | device | commit | validation score by epoch | chosen epoch | updates | hours | peak memory, GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 10a2f93 | 51.6 / 55.2 / 57.2 | 3 | 4689 | 0.75 | 9.40 |
| state | C | 29 | done | bf16 | NVIDIA GeForce RTX 4090 | 698a91c | 46.9 / 56.4 / 61.6 | 3 | 4689 | 0.59 | 9.50 |
| state | C | 43 | done | bf16 | NVIDIA GeForce RTX 4090 | 66e7c24 | 48.6 / 53.3 / 56.5 | 3 | 4689 | 0.65 | 9.50 |
| state | R | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 10a2f93 | 69.7 / 69.5 / 71.5 | 3 | 4689 | 0.74 | 9.40 |
| state | R | 29 | done | bf16 | NVIDIA GeForce RTX 4090 | 698a91c | 70.2 / 73.5 / 75.6 | 3 | 4689 | 0.63 | 9.50 |
| state | R | 43 | done | bf16 | NVIDIA GeForce RTX 4090 | 66e7c24 | 68.5 / 69.5 / 72.2 | 3 | 4689 | 0.67 | 9.50 |
| state | StepDecay | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 10a2f93 | 54.4 / 59.4 / 60.4 | 3 | 4689 | 0.75 | 9.40 |
| state | StepDecay | 29 | done | bf16 | NVIDIA GeForce RTX 4090 | 7650496 | 57.5 / 61.2 / 63.8 | 3 | 4689 | 0.61 | 9.50 |
| state | StepDecay | 43 | done | bf16 | NVIDIA GeForce RTX 4090 | 66e7c24 | 53.6 / 57.8 / 61.9 | 3 | 4689 | 0.71 | 9.50 |
| state | Identity | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 10a2f93 | 80.1 / 78.4 / 78.5 | 1 | 4689 | 0.48 | 9.20 |
| state | Identity | 29 | done | bf16 | NVIDIA GeForce RTX 4090 | 3b6a0d5 | 81.5 / 80.8 / 80.9 | 1 | 4689 | 0.38 | 9.30 |
| state | Identity | 43 | done | bf16 | NVIDIA GeForce RTX 4090 | 66e7c24 | 77.8 / 78.5 / 78.3 | 2 | 4689 | 0.46 | 9.20 |
| state | First | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 698a91c | 48.4 / 55.3 / 57.5 | 3 | 4689 | 0.65 | 9.40 |
| full | Direct | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 0514f7b | 93.3 / 97.6 / 99.6 | 3 | 4689 | 0.40 | 10.20 |
| full | Direct | 29 | done | bf16 | NVIDIA GeForce RTX 4090 | 3bcad8b | 92.3 / 95.7 / 99.0 | 3 | 4689 | 0.34 | 10.30 |
| full | Direct | 43 | done | bf16 | NVIDIA GeForce RTX 4090 | 3bcad8b | 99.8 / 100.0 / 100.0 | 3 | 4689 | 0.39 | 10.20 |
| full | Question only | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 0514f7b | 0.3 / 0.4 / 0.4 | 3 | 4689 | 0.16 | 2.50 |
| full | Question only | 29 | done | bf16 | NVIDIA GeForce RTX 4090 | 3bcad8b | 0.4 / 0.4 / 0.5 | 3 | 4689 | 0.16 | 2.50 |
| full | Question only | 43 | done | bf16 | NVIDIA GeForce RTX 4090 | 3bcad8b | 0.4 / 0.6 / 0.5 | 2 | 4689 | 0.16 | 2.50 |
| full | C | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 0514f7b | 91.4 / 97.6 / 99.2 | 3 | 4689 | 0.73 | 12.90 |
| full | C | 29 | done | bf16 | NVIDIA GeForce RTX 4090 | 424c3c7 | 92.3 / 97.3 / 98.5 | 3 | 4689 | 0.79 | 13.10 |
| full | C | 43 | done | bf16 | NVIDIA GeForce RTX 4090 | 424c3c7 | 94.2 / 100.0 / 100.0 | 2 | 4689 | 0.77 | 12.90 |
| full | R | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 0514f7b | 93.0 / 96.7 / 99.4 | 3 | 4689 | 0.74 | 12.90 |
| full | R | 29 | done | bf16 | NVIDIA GeForce RTX 4090 | 424c3c7 | 93.2 / 99.0 / 99.2 | 3 | 4689 | 0.77 | 13.10 |
| full | R | 43 | done | bf16 | NVIDIA GeForce RTX 4090 | 424c3c7 | 100.0 / 100.0 / 100.0 | 2 | 4689 | 0.73 | 12.90 |
| full | StepDecay | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 92df34b | 91.2 / 95.9 / 99.2 | 3 | 4689 | 0.61 | 12.90 |
| full | Pause | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 92df34b | 91.2 / 98.2 / 99.2 | 3 | 4689 | 0.62 | 12.20 |
| slot_kv | C | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 66e7c24 | 79.6 / 81.5 / 80.8 | 2 | 4689 | 0.84 | 11.30 |
| slot_kv | C | 29 | done | bf16 | NVIDIA GeForce RTX 4090 | 3bcad8b | 81.6 / 83.0 / 83.5 | 3 | 4689 | 0.70 | 11.30 |
| slot_kv | C | 43 | done | bf16 | NVIDIA GeForce RTX 4090 | 424c3c7 | 79.4 / 80.4 / 82.0 | 3 | 4689 | 0.72 | 11.30 |
| slot_kv | R | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 0514f7b | 78.0 / 79.7 / 82.1 | 3 | 4689 | 0.73 | 11.30 |
| slot_kv | R | 29 | done | bf16 | NVIDIA GeForce RTX 4090 | 424c3c7 | 79.9 / 80.9 / 81.9 | 3 | 4689 | 0.77 | 11.30 |
| slot_kv | R | 43 | done | bf16 | NVIDIA GeForce RTX 4090 | 92df34b | 78.6 / 79.7 / 80.9 | 3 | 4689 | 0.66 | 11.30 |
| slot_kv | StepDecay | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 92df34b | 79.6 / 81.4 / 82.3 | 3 | 4689 | 0.51 | 11.30 |
| slot_kv | Pause | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 92df34b | 66.0 / 71.6 / 74.9 | 3 | 4689 | 0.57 | 10.60 |
| slot_kv | Gist | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 66e7c24 | 75.2 / 78.5 / 82.6 | 3 | 4689 | 0.82 | 10.60 |
| vectors | RMT | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 66e7c24 | 82.5 / 83.0 / 84.6 | 3 | 4689 | 0.50 | 10.50 |

Further files: [by_load.csv](by_load.csv), [positions.csv](positions.csv), [motion.csv](motion.csv), [predictions.csv.gz](predictions.csv.gz). Every table above is also a CSV file.
