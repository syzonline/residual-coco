# Delayed key-value recall: test set

37 of 37 planned runs are scored, on 12,000 documents. Built by `python -m recall.analyze --study static --split test` from saved predictions. Intervals are 95% bootstrap intervals over documents within each load. They do not include the spread between seeds, which is listed separately.

![figure](figure.png)

## Recall by arm

Percent of questions answered with the right token, no cue. Mean over the loads 2, 4, 8, 16, up to four questions per document, every document counted once. K is the number of slots before the question. One model per arm and seed serves all budgets.

| access | arm | seeds | K=1 | K=2 | K=4 | K=6 | K=12, not trained | 95% CI at K=6 | per seed at K=6 | answer NLL | answer is a value of the document |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 76.76 | 73.90 | 66.82 | 58.12 | 22.61 | [57.9, 58.4] | 56.7 / 60.8 / 56.8 | 1.78 | 80.58 |
| state | R | 3 | 78.73 | 77.62 | 75.34 | 73.12 | 67.55 | [72.9, 73.4] | 72.3 / 75.2 / 71.9 | 0.99 | 94.60 |
| state | StepDecay | 3 | 77.74 | 76.21 | 71.22 | 62.13 | 16.90 | [61.9, 62.4] | 60.3 / 64.3 / 61.7 | 1.57 | 84.47 |
| state | Identity | 3 | – | – | – | 79.94 | – | [79.7, 80.2] | 79.4 / 80.9 / 79.6 | 0.63 | 98.68 |
| state | First | 1 | 76.94 | 75.33 | 66.46 | 56.95 | 19.22 | [56.5, 57.4] | 56.9 | 1.87 | 78.43 |
| full | Direct | 3 | – | – | – | 99.52 | – | [99.5, 99.6] | 99.5 / 99.1 / 100.0 | 0.02 | 100.00 |
| full | Question only | 3 | – | – | – | 0.39 | – | [0.4, 0.4] | 0.4 / 0.4 / 0.5 | 5.56 | 2.72 |
| full | C | 3 | 99.34 | 99.30 | 99.30 | 99.24 | 92.57 | [99.2, 99.3] | 99.1 / 98.7 / 99.9 | 0.03 | 100.00 |
| full | R | 3 | 99.46 | 99.34 | 99.45 | 99.38 | 97.20 | [99.3, 99.4] | 99.2 / 99.0 / 100.0 | 0.02 | 100.00 |
| full | StepDecay | 1 | 98.95 | 98.88 | 98.88 | 99.01 | 96.41 | [98.9, 99.1] | 99.0 | 0.03 | 100.00 |
| full | Pause | 1 | 99.41 | 99.41 | 99.35 | 99.39 | 97.97 | [99.3, 99.5] | 99.4 | 0.02 | 100.00 |
| slot_kv | C | 3 | 79.60 | 80.45 | 82.43 | 82.83 | 70.98 | [82.6, 83.0] | 81.5 / 83.9 / 83.0 | 0.49 | 99.39 |
| slot_kv | R | 3 | 79.78 | 81.40 | 81.55 | 81.54 | 71.94 | [81.3, 81.8] | 81.4 / 82.1 / 81.1 | 0.55 | 99.23 |
| slot_kv | StepDecay | 1 | 80.13 | 81.58 | 81.55 | 82.12 | 73.89 | [81.8, 82.5] | 82.1 | 0.52 | 99.33 |
| slot_kv | Pause | 1 | 74.79 | 75.26 | 75.03 | 75.03 | 70.56 | [74.6, 75.4] | 75.0 | 0.84 | 98.58 |
| slot_kv | Gist | 1 | 71.80 | 75.77 | 80.85 | 82.58 | – | [82.2, 83.0] | 82.6 | 0.45 | 99.95 |
| vectors | RMT | 1 | 79.44 | 82.94 | 84.57 | 84.45 | – | [84.1, 84.8] | 84.5 | 0.45 | 99.57 |

## Paired differences

| access | difference | K | seeds | recall, points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents | answer NLL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | 1 | 3 | 1.97 | [1.7, 2.2] | +1.6 / +2.9 / +1.4 | 0.82 | 2807 | 1907 | 8000 | -0.05 [-0.06, -0.04] |
| state | R − C | 2 | 3 | 3.72 | [3.4, 4.0] | +3.6 / +4.0 / +3.6 | 0.22 | 3199 | 1578 | 8000 | -0.14 [-0.15, -0.13] |
| state | R − C | 4 | 3 | 8.52 | [8.2, 8.8] | +8.7 / +8.4 / +8.4 | 0.18 | 4327 | 984 | 8000 | -0.40 [-0.41, -0.39] |
| state | R − C | 6 | 3 | 15.01 | [14.7, 15.3] | +15.5 / +14.3 / +15.2 | 0.61 | 5422 | 494 | 8000 | -0.79 [-0.80, -0.78] |
| state | R − C | change from 1 to 6 | 3 | 13.04 | [12.7, 13.4] | +14.0 / +11.4 / +13.7 | 1.40 | 5000 | 635 | 8000 | – |
| state | StepDecay − C | 1 | 3 | 0.98 | [0.7, 1.2] | +0.6 / +1.9 / +0.5 | 0.78 | 2523 | 2073 | 8000 | -0.03 [-0.04, -0.02] |
| state | StepDecay − C | 2 | 3 | 2.31 | [2.0, 2.6] | +1.9 / +2.6 / +2.4 | 0.35 | 2880 | 1864 | 8000 | -0.10 [-0.10, -0.09] |
| state | StepDecay − C | 4 | 3 | 4.39 | [4.1, 4.7] | +4.0 / +4.7 / +4.5 | 0.33 | 3437 | 1590 | 8000 | -0.22 [-0.23, -0.21] |
| state | StepDecay − C | 6 | 3 | 4.02 | [3.7, 4.3] | +3.6 / +3.5 / +5.0 | 0.82 | 3462 | 1803 | 8000 | -0.21 [-0.22, -0.20] |
| state | StepDecay − C | change from 1 to 6 | 3 | 3.04 | [2.7, 3.4] | +3.0 / +1.6 / +4.5 | 1.44 | 3225 | 2077 | 8000 | – |
| state | StepDecay − R | 1 | 3 | -0.99 | [-1.3, -0.7] | -1.0 / -1.0 / -0.9 | 0.05 | 2094 | 2512 | 8000 | +0.02 [0.02, 0.03] |
| state | StepDecay − R | 2 | 3 | -1.40 | [-1.7, -1.1] | -1.7 / -1.3 / -1.2 | 0.24 | 2020 | 2668 | 8000 | +0.04 [0.04, 0.05] |
| state | StepDecay − R | 4 | 3 | -4.13 | [-4.4, -3.8] | -4.7 / -3.7 / -4.0 | 0.51 | 1577 | 3365 | 8000 | +0.18 [0.17, 0.19] |
| state | StepDecay − R | 6 | 3 | -10.99 | [-11.3, -10.7] | -11.9 / -10.9 / -10.2 | 0.87 | 751 | 4793 | 8000 | +0.59 [0.58, 0.60] |
| state | StepDecay − R | change from 1 to 6 | 3 | -10.01 | [-10.3, -9.7] | -10.9 / -9.8 / -9.3 | 0.83 | 808 | 4480 | 8000 | – |
| state | First − C | 1 | 1 | 0.35 | [-0.1, 0.8] | +0.3 | – | 1665 | 1545 | 8000 | -0.01 [-0.02, 0.00] |
| state | First − C | 2 | 1 | 1.88 | [1.4, 2.3] | +1.9 | – | 1939 | 1457 | 8000 | -0.08 [-0.10, -0.07] |
| state | First − C | 4 | 1 | 0.55 | [0.1, 1.0] | +0.6 | – | 1900 | 1744 | 8000 | -0.01 [-0.02, 0.01] |
| state | First − C | 6 | 1 | 0.21 | [-0.3, 0.7] | +0.2 | – | 1933 | 1877 | 8000 | +0.03 [0.01, 0.05] |
| state | First − C | change from 1 to 6 | 1 | -0.14 | [-0.7, 0.5] | -0.1 | – | 2105 | 2103 | 8000 | – |
| state | Identity − C | 1 | 3 | 3.18 | [2.9, 3.5] | +2.8 / +3.4 / +3.4 | 0.36 | 3107 | 1687 | 8000 | -0.10 [-0.11, -0.10] |
| state | Identity − C | 2 | 3 | 6.04 | [5.8, 6.3] | +5.9 / +5.6 / +6.6 | 0.55 | 3731 | 1263 | 8000 | -0.25 [-0.26, -0.24] |
| state | Identity − C | 4 | 3 | 13.12 | [12.8, 13.4] | +13.4 / +12.1 / +13.8 | 0.93 | 5044 | 557 | 8000 | -0.64 [-0.65, -0.63] |
| state | Identity − C | 6 | 3 | 21.83 | [21.5, 22.1] | +22.6 / +20.0 / +22.8 | 1.55 | 6015 | 214 | 8000 | -1.15 [-1.16, -1.14] |
| state | Identity − R | 1 | 3 | 1.22 | [0.9, 1.5] | +1.2 / +0.5 / +2.0 | 0.75 | 2584 | 2002 | 8000 | -0.05 [-0.06, -0.04] |
| state | Identity − R | 2 | 3 | 2.33 | [2.1, 2.6] | +2.3 / +1.6 / +3.1 | 0.73 | 2824 | 1822 | 8000 | -0.11 [-0.12, -0.11] |
| state | Identity − R | 4 | 3 | 4.60 | [4.3, 4.9] | +4.7 / +3.7 / +5.4 | 0.89 | 3369 | 1487 | 8000 | -0.24 [-0.25, -0.23] |
| state | Identity − R | 6 | 3 | 6.82 | [6.5, 7.1] | +7.1 / +5.7 / +7.7 | 1.01 | 3816 | 1184 | 8000 | -0.36 [-0.37, -0.35] |
| full | R − C | 1 | 3 | 0.12 | [0.0, 0.2] | +0.0 / +0.3 / +0.0 | 0.18 | 526 | 429 | 8000 | -0.01 [-0.01, -0.00] |
| full | R − C | 2 | 3 | 0.04 | [-0.0, 0.1] | +0.1 / +0.0 / +0.0 | 0.02 | 540 | 511 | 8000 | -0.00 [-0.00, 0.00] |
| full | R − C | 4 | 3 | 0.15 | [0.1, 0.2] | +0.2 / +0.2 / +0.0 | 0.10 | 561 | 438 | 8000 | -0.01 [-0.01, -0.00] |
| full | R − C | 6 | 3 | 0.14 | [0.1, 0.2] | +0.1 / +0.3 / +0.0 | 0.13 | 613 | 489 | 8000 | -0.01 [-0.01, -0.00] |
| full | R − C | change from 1 to 6 | 3 | 0.02 | [-0.0, 0.1] | +0.1 / -0.0 / +0.0 | 0.06 | 342 | 331 | 8000 | – |
| full | StepDecay − C | 1 | 1 | -0.28 | [-0.4, -0.1] | -0.3 | – | 222 | 308 | 8000 | +0.01 [0.00, 0.01] |
| full | StepDecay − C | 2 | 1 | -0.33 | [-0.5, -0.2] | -0.3 | – | 230 | 329 | 8000 | +0.01 [0.00, 0.01] |
| full | StepDecay − C | 4 | 1 | -0.24 | [-0.4, -0.1] | -0.2 | – | 249 | 323 | 8000 | +0.01 [0.00, 0.01] |
| full | StepDecay − C | 6 | 1 | -0.09 | [-0.2, 0.1] | -0.1 | – | 265 | 293 | 8000 | -0.00 [-0.01, 0.00] |
| full | StepDecay − C | change from 1 to 6 | 1 | 0.19 | [0.1, 0.3] | +0.2 | – | 171 | 114 | 8000 | – |
| full | StepDecay − R | 1 | 1 | -0.29 | [-0.4, -0.1] | -0.3 | – | 217 | 313 | 8000 | +0.01 [0.00, 0.01] |
| full | StepDecay − R | 2 | 1 | -0.39 | [-0.5, -0.2] | -0.4 | – | 208 | 336 | 8000 | +0.01 [0.01, 0.02] |
| full | StepDecay − R | 4 | 1 | -0.43 | [-0.6, -0.3] | -0.4 | – | 195 | 331 | 8000 | +0.01 [0.01, 0.02] |
| full | StepDecay − R | 6 | 1 | -0.18 | [-0.3, -0.0] | -0.2 | – | 236 | 301 | 8000 | +0.00 [-0.00, 0.01] |
| full | StepDecay − R | change from 1 to 6 | 1 | 0.12 | [0.0, 0.2] | +0.1 | – | 166 | 132 | 8000 | – |
| slot_kv | R − C | 1 | 3 | 0.18 | [-0.1, 0.4] | +1.0 / -0.1 / -0.4 | 0.75 | 2296 | 2280 | 8000 | -0.00 [-0.01, 0.01] |
| slot_kv | R − C | 2 | 3 | 0.95 | [0.7, 1.2] | +1.9 / +0.5 / +0.4 | 0.87 | 2459 | 2158 | 8000 | -0.05 [-0.05, -0.04] |
| slot_kv | R − C | 4 | 3 | -0.88 | [-1.2, -0.6] | -0.2 / -0.5 / -1.9 | 0.92 | 2121 | 2517 | 8000 | +0.04 [0.03, 0.05] |
| slot_kv | R − C | 6 | 3 | -1.29 | [-1.6, -1.0] | -0.1 / -1.8 / -1.9 | 1.02 | 2029 | 2579 | 8000 | +0.06 [0.05, 0.06] |
| slot_kv | R − C | change from 1 to 6 | 3 | -1.47 | [-1.7, -1.2] | -1.1 / -1.7 / -1.5 | 0.30 | 1558 | 2228 | 8000 | – |
| slot_kv | StepDecay − C | 1 | 1 | 1.53 | [1.1, 2.0] | +1.5 | – | 1776 | 1426 | 8000 | -0.05 [-0.06, -0.04] |
| slot_kv | StepDecay − C | 2 | 1 | 2.23 | [1.8, 2.7] | +2.2 | – | 1886 | 1381 | 8000 | -0.09 [-0.10, -0.08] |
| slot_kv | StepDecay − C | 4 | 1 | 0.29 | [-0.2, 0.8] | +0.3 | – | 1682 | 1600 | 8000 | -0.01 [-0.02, 0.01] |
| slot_kv | StepDecay − C | 6 | 1 | 0.57 | [0.1, 1.0] | +0.6 | – | 1678 | 1514 | 8000 | -0.01 [-0.02, 0.00] |
| slot_kv | StepDecay − C | change from 1 to 6 | 1 | -0.96 | [-1.4, -0.5] | -1.0 | – | 1159 | 1369 | 8000 | – |
| slot_kv | StepDecay − R | 1 | 1 | 0.50 | [0.0, 1.0] | +0.5 | – | 1657 | 1514 | 8000 | -0.02 [-0.04, -0.01] |
| slot_kv | StepDecay − R | 2 | 1 | 0.29 | [-0.2, 0.8] | +0.3 | – | 1618 | 1504 | 8000 | -0.02 [-0.03, -0.00] |
| slot_kv | StepDecay − R | 4 | 1 | 0.52 | [0.1, 1.0] | +0.5 | – | 1699 | 1551 | 8000 | -0.02 [-0.04, -0.01] |
| slot_kv | StepDecay − R | 6 | 1 | 0.68 | [0.2, 1.2] | +0.7 | – | 1674 | 1495 | 8000 | -0.03 [-0.04, -0.02] |
| slot_kv | StepDecay − R | change from 1 to 6 | 1 | 0.18 | [-0.2, 0.6] | +0.2 | – | 1138 | 1097 | 8000 | – |

## Cues, K=6

The target question alone. A cue names a key before the records and never its value. A wrong cue names another key.

| access | arm | seeds | no cue | cue | wrong cue | cue − no cue | no cue, filled to 32 records | cue, filled to 32 records |
|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 58.17 | 99.97 | 2.14 | +41.8 [41.3, 42.3] | 57.97 | 99.95 |
| state | R | 3 | 72.69 | 99.95 | 35.45 | +27.3 [26.8, 27.7] | 72.60 | 99.95 |
| state | StepDecay | 3 | 62.30 | 99.95 | 9.76 | +37.7 [37.2, 38.1] | 62.04 | 99.94 |
| state | Identity | 3 | 79.96 | 95.11 | 59.41 | +15.2 [14.7, 15.6] | 78.96 | 94.47 |
| state | First | 1 | 56.79 | 99.90 | 5.70 | +43.1 [42.2, 44.0] | 56.77 | 99.86 |
| full | Direct | 3 | 99.55 | 99.73 | 99.19 | +0.2 [0.1, 0.3] | 99.60 | 99.79 |
| full | Question only | 3 | 0.42 | 0.36 | 0.36 | -0.1 [-0.1, -0.0] | 0.36 | 0.36 |
| full | C | 3 | 99.27 | 99.48 | 98.85 | +0.2 [0.1, 0.3] | 99.54 | 99.70 |
| full | R | 3 | 99.42 | 99.70 | 99.13 | +0.3 [0.2, 0.4] | 99.63 | 99.80 |
| full | StepDecay | 1 | 99.04 | 99.54 | 98.66 | +0.5 [0.3, 0.7] | 99.59 | 99.90 |
| full | Pause | 1 | 99.44 | 99.96 | 99.15 | +0.5 [0.4, 0.7] | 99.46 | 99.99 |
| slot_kv | C | 3 | 82.74 | 99.98 | 46.85 | +17.2 [16.8, 17.7] | 81.74 | 99.97 |
| slot_kv | R | 3 | 81.53 | 99.99 | 49.61 | +18.5 [18.0, 18.9] | 81.36 | 99.98 |
| slot_kv | StepDecay | 1 | 82.19 | 99.98 | 51.01 | +17.8 [17.0, 18.5] | 82.61 | 99.99 |
| slot_kv | Pause | 1 | 75.70 | 99.98 | 13.37 | +24.3 [23.4, 25.1] | 74.99 | 100.00 |
| slot_kv | Gist | 1 | 82.31 | 99.98 | 16.30 | +17.7 [16.9, 18.4] | 83.19 | 99.99 |
| vectors | RMT | 1 | 84.50 | 99.98 | 59.31 | +15.5 [14.7, 16.2] | 84.02 | 99.96 |

## Does the answer follow the memory? K=6

The edited world is the same document with one value replaced. The last two columns compare the memory of another document of the same load with the intact one.

| access | arm | seeds | edited fact right in both worlds | answers the old value in the edited world | other fact right in both worlds | memory of another document | intact memory |
|---|---|---|---|---|---|---|---|
| state | C | 3 | 46.50 | 0.04 | 52.30 | 0.41 | 58.17 |
| state | R | 3 | 64.18 | 0.00 | 69.71 | 0.39 | 72.69 |
| state | StepDecay | 3 | 51.42 | 0.05 | 57.05 | 0.42 | 62.30 |
| state | Identity | 3 | 73.53 | 0.01 | 77.42 | 0.47 | 79.96 |
| state | First | 1 | 45.65 | 0.04 | 51.51 | 0.38 | 56.79 |
| full | Direct | 3 | 99.25 | 0.00 | 99.48 | – | 99.55 |
| full | Question only | 3 | 0.00 | 0.40 | 0.39 | – | 0.42 |
| full | C | 3 | 99.02 | 0.00 | 99.22 | 99.24 | 99.27 |
| full | R | 3 | 99.17 | 0.00 | 99.29 | 99.40 | 99.42 |
| full | StepDecay | 1 | 98.68 | 0.00 | 99.03 | 99.04 | 99.04 |
| full | Pause | 1 | 99.20 | 0.00 | 99.30 | 99.43 | 99.44 |
| slot_kv | C | 3 | 76.51 | 0.00 | 80.38 | 0.43 | 82.74 |
| slot_kv | R | 3 | 75.27 | 0.00 | 78.92 | 0.42 | 81.53 |
| slot_kv | StepDecay | 1 | 75.73 | 0.00 | 79.36 | 0.44 | 82.19 |
| slot_kv | Pause | 1 | 67.68 | 0.00 | 71.40 | 0.36 | 75.70 |
| slot_kv | Gist | 1 | 76.39 | 0.00 | 81.17 | 0.34 | 82.31 |
| vectors | RMT | 1 | 78.86 | 0.00 | 82.66 | 0.36 | 84.50 |

## One writer, two readouts, K=6

A test-time intervention on the arms trained with full access: the reader keeps its positions and loses everything but the slots.

| access | arm | seeds | reader sees everything | same writer, reader sees the slots only |
|---|---|---|---|---|
| full | C | 3 | 99.27 | 9.3 [8.9, 9.6] |
| full | R | 3 | 99.42 | 6.3 [6.0, 6.5] |
| full | StepDecay | 1 | 99.04 | 4.1 [3.7, 4.6] |
| full | Pause | 1 | 99.44 | 0.4 [0.3, 0.6] |

## Weights of one rule run with another

The trained weights stay, only the carry changes at test time.

| access | arm | run with the rule of | seeds | K=1 | K=2 | K=4 | K=6 |
|---|---|---|---|---|---|---|---|
| state | C | R | 3 | 76.99 | 74.96 | 72.76 | 70.94 |
| state | C | StepDecay | 3 | 76.99 | 74.96 | 70.30 | 63.19 |
| state | C | First | 3 | 76.99 | 74.96 | 67.66 | 59.29 |
| state | R | C | 3 | 78.38 | 74.17 | 55.20 | 26.10 |
| state | R | StepDecay | 3 | 78.38 | 77.36 | 70.49 | 49.70 |
| state | R | First | 3 | 78.38 | 77.36 | 61.23 | 33.24 |
| state | StepDecay | C | 3 | 77.72 | 74.00 | 66.33 | 53.71 |
| state | StepDecay | R | 3 | 77.72 | 76.13 | 73.78 | 72.11 |
| state | StepDecay | First | 3 | 77.72 | 76.13 | 67.91 | 56.27 |
| state | First | C | 1 | 76.79 | 72.76 | 64.86 | 54.61 |
| state | First | R | 1 | 76.79 | 75.28 | 72.38 | 70.79 |
| state | First | StepDecay | 1 | 76.79 | 75.28 | 69.94 | 61.51 |

## Which updates know about the document?

A test-time intervention. The update is what a transition adds to the part of the state that its rule carries over. Here it is replaced by its mean over the documents of the batch, which says nothing about a single one. Target question alone in delayed recall.

| access | arm | seeds | as trained, K=6 | mean updates, K=2 | mean updates, K=4 | mean updates, K=6 | mean updates − as trained, K=6 |
|---|---|---|---|---|---|---|---|
| state | C | 3 | 58.17 | 0.46 | 0.54 | 0.58 | -57.6 [-58.1, -57.1] |
| state | R | 3 | 72.69 | 68.72 | 32.35 | 9.25 | -63.4 [-64.0, -62.9] |
| state | StepDecay | 3 | 62.30 | 69.48 | 1.41 | 0.43 | -61.9 [-62.4, -61.4] |
| state | First | 1 | 56.79 | 69.36 | 0.60 | 0.51 | -56.3 [-57.2, -55.4] |

## What do the transitions do to the part of the state that is special to the document?

That part is the difference from the mean over the batch. The cosine compares it with the one in slot 1. The size of the update is relative to the part that is already in the state: near 0 it leaves the memory alone. For C the update is the whole next state. Medians over documents, K=6.

| access | arm | seeds | cosine with slot 1, at slots 2 to 6 | size of the update, after slots 1 to 5 |
|---|---|---|---|---|
| state | C | 3 | 0.71 / 0.66 / 0.60 / 0.55 / 0.50 | 3.15 / 1.02 / 1.01 / 1.00 / 1.00 |
| state | R | 3 | 0.86 / 0.79 / 0.74 / 0.71 / 0.68 | 1.60 / 0.61 / 0.39 / 0.29 / 0.23 |
| state | StepDecay | 3 | 0.85 / 0.75 / 0.67 / 0.60 / 0.54 | 1.96 / 0.74 / 0.60 / 0.70 / 0.85 |
| state | First | 1 | 0.86 / 0.67 / 0.62 / 0.56 / 0.51 | 1.84 / 0.93 / 0.96 / 1.02 / 0.99 |
| full | C | 3 | 0.62 / 0.71 / 0.69 / 0.70 / 0.70 | 1.46 / 0.81 / 0.98 / 0.96 / 0.98 |
| full | R | 3 | 0.82 / 0.73 / 0.68 / 0.65 / 0.62 | 1.24 / 0.59 / 0.38 / 0.28 / 0.22 |
| full | StepDecay | 1 | 0.80 / 0.63 / 0.55 / 0.54 / 0.56 | 1.26 / 0.58 / 0.48 / 0.61 / 0.80 |
| slot_kv | C | 3 | 0.47 / 0.71 / 0.40 / 0.56 / 0.40 | 1.64 / 0.64 / 1.35 / 0.74 / 1.19 |
| slot_kv | R | 3 | 0.77 / 0.70 / 0.64 / 0.61 / 0.59 | 1.52 / 0.60 / 0.41 / 0.30 / 0.24 |
| slot_kv | StepDecay | 1 | 0.76 / 0.62 / 0.64 / 0.43 / 0.71 | 1.53 / 0.58 / 0.53 / 0.90 / 0.68 |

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
