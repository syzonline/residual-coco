# Short SQuAD: test set

20 of 20 planned runs are scored, on 10,561 questions. Built by `python -m recall.analyze --study short_squad --split test` from saved predictions. Intervals are 95% bootstrap intervals over articles. They do not include the spread between seeds, which is listed separately.

![figure](figure.png)

## Scores by arm

Exact match after SQuAD normalization, best over the references. K is the number of slots before the question. `Run with the rule of` keeps the trained weights and changes only the carry at test time.

| access | arm | seeds | EM at K=1 | EM at K=2 | EM at K=4 | EM at K=6 | 95% CI | per seed | F1 at K=6 | EM, answers of 1-3 tokens | EM, longer answers | EM, run with the rule of C | EM, run with the rule of R | EM with the memory of another document | EM, same writer, reader sees the slots only |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 20.90 | 19.62 | 16.33 | 12.87 | [11.2, 14.7] | 12.7 / 13.4 / 12.5 | 23.9 [22.3, 25.6] | 18.94 | 4.41 | – | 17.64 | 1.08 | – |
| state | R | 3 | 21.91 | 21.42 | 20.14 | 19.00 | [16.9, 21.4] | 19.0 / 19.4 / 18.5 | 32.9 [30.9, 34.9] | 27.22 | 7.52 | 4.45 | – | 0.79 | – |
| state | StepDecay | 3 | 20.85 | 20.29 | 18.19 | 14.41 | [12.6, 16.5] | 14.6 / 14.6 / 14.0 | 26.3 [24.5, 28.1] | 21.22 | 4.90 | 11.02 | 18.18 | 1.00 | – |
| state | Identity | 3 | – | – | – | 22.66 | [20.2, 25.5] | 22.1 / 23.3 / 22.6 | 38.6 [36.6, 40.6] | 31.94 | 9.72 | – | – | 0.74 | – |
| full | Direct | 3 | – | – | – | 71.94 | [70.1, 73.6] | 72.2 / 71.8 / 71.9 | 81.7 [80.6, 82.9] | 74.78 | 67.98 | – | – | – | – |
| full | Question only | 3 | – | – | – | 2.62 | [2.2, 3.0] | 2.7 / 2.4 / 2.8 | 9.1 [8.6, 9.8] | 3.87 | 0.88 | – | – | – | – |
| full | C | 1 | 71.37 | 71.50 | 71.39 | 71.30 | [69.3, 73.1] | 71.3 | 81.3 [80.0, 82.5] | 73.98 | 67.56 | – | – | 71.31 | 0.07 |
| full | R | 1 | 71.17 | 71.31 | 71.26 | 71.30 | [69.3, 73.1] | 71.3 | 81.4 [80.1, 82.7] | 73.82 | 67.79 | – | – | 71.44 | 0.03 |

## Paired differences

| access | difference | score | K | seeds | points | 95% CI | per seed | seed SD | questions where first is better | second is better | questions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | EM | 1 | 3 | 1.02 | [0.6, 1.5] | +1.5 / +0.7 / +0.8 | 0.45 | 1217 | 980 | 10561 |
| state | R − C | EM | 2 | 3 | 1.81 | [1.3, 2.3] | +2.0 / +1.6 / +1.9 | 0.22 | 1315 | 937 | 10561 |
| state | R − C | EM | 4 | 3 | 3.81 | [3.2, 4.5] | +4.1 / +3.6 / +3.7 | 0.27 | 1592 | 768 | 10561 |
| state | R − C | EM | 6 | 3 | 6.12 | [5.4, 6.9] | +6.4 / +6.0 / +6.0 | 0.20 | 1893 | 587 | 10561 |
| state | R − C | F1 | 1 | 3 | 1.36 | [0.9, 1.8] | +2.1 / +1.0 / +0.9 | 0.65 | 3393 | 2756 | 10561 |
| state | R − C | F1 | 2 | 3 | 2.57 | [2.2, 3.0] | +2.8 / +2.3 / +2.7 | 0.26 | 3629 | 2586 | 10561 |
| state | R − C | F1 | 4 | 3 | 5.54 | [5.1, 6.0] | +5.8 / +5.2 / +5.6 | 0.30 | 4221 | 2255 | 10561 |
| state | R − C | F1 | 6 | 3 | 8.96 | [8.3, 9.5] | +9.2 / +8.6 / +9.1 | 0.34 | 4832 | 1865 | 10561 |
| state | StepDecay − C | EM | 1 | 3 | -0.05 | [-0.3, 0.2] | +0.6 / -0.5 / -0.3 | 0.58 | 873 | 867 | 10561 |
| state | StepDecay − C | EM | 2 | 3 | 0.67 | [0.4, 1.0] | +1.0 / +0.1 / +0.9 | 0.51 | 942 | 781 | 10561 |
| state | StepDecay − C | EM | 4 | 3 | 1.86 | [1.5, 2.2] | +2.3 / +1.3 / +2.0 | 0.49 | 1162 | 721 | 10561 |
| state | StepDecay − C | EM | 6 | 3 | 1.53 | [1.2, 1.9] | +1.9 / +1.3 / +1.4 | 0.33 | 1080 | 707 | 10561 |
| state | StepDecay − C | F1 | 1 | 3 | 0.21 | [-0.1, 0.5] | +1.1 / -0.3 / -0.2 | 0.79 | 2874 | 2656 | 10561 |
| state | StepDecay − C | F1 | 2 | 3 | 1.29 | [1.0, 1.6] | +1.8 / +0.7 / +1.4 | 0.55 | 3075 | 2496 | 10561 |
| state | StepDecay − C | F1 | 4 | 3 | 3.00 | [2.7, 3.3] | +3.4 / +2.7 / +2.9 | 0.33 | 3501 | 2347 | 10561 |
| state | StepDecay − C | F1 | 6 | 3 | 2.33 | [1.9, 2.7] | +2.6 / +2.2 / +2.2 | 0.28 | 3420 | 2474 | 10561 |
| state | StepDecay − R | EM | 1 | 3 | -1.07 | [-1.4, -0.7] | -0.9 / -1.2 / -1.1 | 0.13 | 881 | 1131 | 10561 |
| state | StepDecay − R | EM | 2 | 3 | -1.13 | [-1.6, -0.7] | -0.9 / -1.5 / -1.0 | 0.28 | 911 | 1164 | 10561 |
| state | StepDecay − R | EM | 4 | 3 | -1.95 | [-2.5, -1.4] | -1.8 / -2.3 / -1.7 | 0.33 | 844 | 1284 | 10561 |
| state | StepDecay − R | EM | 6 | 3 | -4.59 | [-5.1, -4.1] | -4.5 / -4.8 / -4.6 | 0.15 | 644 | 1654 | 10561 |
| state | StepDecay − R | F1 | 1 | 3 | -1.14 | [-1.6, -0.7] | -1.0 / -1.4 / -1.1 | 0.19 | 2688 | 3169 | 10561 |
| state | StepDecay − R | F1 | 2 | 3 | -1.28 | [-1.6, -0.9] | -1.0 / -1.6 / -1.3 | 0.30 | 2685 | 3259 | 10561 |
| state | StepDecay − R | F1 | 4 | 3 | -2.54 | [-2.9, -2.2] | -2.5 / -2.5 / -2.6 | 0.07 | 2571 | 3567 | 10561 |
| state | StepDecay − R | F1 | 6 | 3 | -6.63 | [-7.1, -6.2] | -6.5 / -6.4 / -6.9 | 0.27 | 2065 | 4417 | 10561 |
| state | Identity − C | EM | 1 | 3 | 1.76 | [1.2, 2.3] | +1.7 / +1.8 / +1.8 | 0.09 | 1400 | 1012 | 10561 |
| state | Identity − C | EM | 2 | 3 | 3.05 | [2.4, 3.6] | +2.8 / +3.1 / +3.2 | 0.21 | 1526 | 899 | 10561 |
| state | Identity − C | EM | 4 | 3 | 6.33 | [5.4, 7.2] | +6.0 / +6.4 / +6.7 | 0.34 | 1982 | 731 | 10561 |
| state | Identity − C | EM | 6 | 3 | 9.79 | [8.7, 10.9] | +9.4 / +10.0 / +10.0 | 0.35 | 2403 | 548 | 10561 |
| state | Identity − C | F1 | 1 | 3 | 2.86 | [2.3, 3.4] | +3.0 / +2.7 / +3.0 | 0.18 | 3754 | 2661 | 10561 |
| state | Identity − C | F1 | 2 | 3 | 4.83 | [4.3, 5.3] | +4.7 / +4.6 / +5.2 | 0.32 | 4086 | 2419 | 10561 |
| state | Identity − C | F1 | 4 | 3 | 9.65 | [9.1, 10.2] | +9.3 / +9.4 / +10.2 | 0.51 | 4932 | 1965 | 10561 |
| state | Identity − C | F1 | 6 | 3 | 14.67 | [13.9, 15.3] | +14.3 / +14.5 / +15.3 | 0.54 | 5673 | 1567 | 10561 |
| state | Identity − R | EM | 1 | 3 | 0.75 | [0.4, 1.1] | +0.1 / +1.2 / +1.0 | 0.54 | 1165 | 1008 | 10561 |
| state | Identity − R | EM | 2 | 3 | 1.24 | [0.9, 1.6] | +0.8 / +1.5 / +1.3 | 0.36 | 1239 | 957 | 10561 |
| state | Identity − R | EM | 4 | 3 | 2.52 | [2.0, 3.0] | +1.8 / +2.7 / +3.0 | 0.60 | 1424 | 869 | 10561 |
| state | Identity − R | EM | 6 | 3 | 3.66 | [3.0, 4.3] | +3.0 / +3.9 / +4.0 | 0.55 | 1602 | 813 | 10561 |
| state | Identity − R | F1 | 1 | 3 | 1.50 | [1.1, 1.9] | +0.9 / +1.6 / +2.0 | 0.60 | 3310 | 2715 | 10561 |
| state | Identity − R | F1 | 2 | 3 | 2.25 | [1.8, 2.7] | +1.9 / +2.3 / +2.5 | 0.32 | 3454 | 2628 | 10561 |
| state | Identity − R | F1 | 4 | 3 | 4.11 | [3.7, 4.5] | +3.5 / +4.2 / +4.7 | 0.59 | 3868 | 2402 | 10561 |
| state | Identity − R | F1 | 6 | 3 | 5.71 | [5.2, 6.2] | +5.1 / +5.9 / +6.2 | 0.57 | 4157 | 2254 | 10561 |
| full | R − C | EM | 1 | 1 | -0.20 | [-0.9, 0.4] | -0.2 | – | 679 | 700 | 10561 |
| full | R − C | EM | 2 | 1 | -0.19 | [-0.8, 0.5] | -0.2 | – | 668 | 688 | 10561 |
| full | R − C | EM | 4 | 1 | -0.13 | [-0.8, 0.6] | -0.1 | – | 665 | 679 | 10561 |
| full | R − C | EM | 6 | 1 | 0.00 | [-0.7, 0.7] | +0.0 | – | 675 | 675 | 10561 |
| full | R − C | F1 | 1 | 1 | 0.01 | [-0.5, 0.5] | +0.0 | – | 942 | 946 | 10561 |
| full | R − C | F1 | 2 | 1 | 0.01 | [-0.5, 0.5] | +0.0 | – | 941 | 945 | 10561 |
| full | R − C | F1 | 4 | 1 | -0.01 | [-0.5, 0.5] | -0.0 | – | 956 | 928 | 10561 |
| full | R − C | F1 | 6 | 1 | 0.11 | [-0.4, 0.6] | +0.1 | – | 962 | 927 | 10561 |

## The same question under original and edited evidence, K=6

| access | arm | seeds | pairs | EM, original evidence | EM, edited evidence | both right | original answer under edited evidence |
|---|---|---|---|---|---|---|---|
| state | C | 3 | 3256 | 20.8 [18.6, 23.1] | 2.4 [2.0, 2.9] | 0.9 [0.6, 1.2] | 1.8 [1.4, 2.2] |
| state | R | 3 | 3256 | 29.6 [27.1, 32.6] | 5.8 [4.9, 6.6] | 3.0 [2.4, 3.5] | 1.6 [1.2, 2.1] |
| state | StepDecay | 3 | 3256 | 22.9 [20.9, 25.3] | 3.1 [2.6, 3.7] | 1.5 [1.1, 1.8] | 1.8 [1.4, 2.3] |
| state | Identity | 3 | 3256 | 35.3 [32.7, 38.3] | 8.7 [7.7, 9.7] | 5.1 [4.4, 5.7] | 1.5 [1.1, 1.9] |
| full | Direct | 3 | 3256 | 80.1 [78.7, 81.6] | 65.3 [63.1, 67.3] | 60.3 [57.9, 62.4] | 0.1 [0.0, 0.1] |
| full | Question only | 3 | 3256 | 4.0 [3.2, 4.8] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 4.0 [3.2, 4.8] |
| full | C | 1 | 3256 | 79.3 [77.4, 81.0] | 65.2 [63.0, 67.0] | 59.3 [56.8, 61.3] | 0.1 [0.0, 0.2] |
| full | R | 1 | 3256 | 79.6 [78.0, 81.2] | 64.4 [62.1, 66.3] | 59.2 [56.8, 61.3] | 0.1 [0.0, 0.3] |

## Differences on the pairs

| access | difference | rate | seeds | points | 95% CI | per seed | seed SD | pairs where first is better | second is better | pairs |
|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | EM, original evidence | 3 | 8.88 | [7.9, 10.1] | +9.2 / +9.6 / +7.9 | 0.85 | 837 | 254 | 3256 |
| state | R − C | EM, edited evidence | 3 | 3.34 | [2.7, 3.9] | +3.8 / +3.1 / +3.1 | 0.41 | 264 | 32 | 3256 |
| state | R − C | both right | 3 | 2.03 | [1.6, 2.4] | +2.1 / +2.2 / +1.8 | 0.24 | 157 | 15 | 3256 |
| state | R − C | original answer under edited evidence | 3 | -0.18 | [-0.4, 0.1] | -0.2 / +0.1 / -0.5 | 0.29 | 55 | 79 | 3256 |
| state | StepDecay − C | EM, original evidence | 3 | 2.18 | [1.5, 2.9] | +1.2 / +2.9 / +2.4 | 0.87 | 481 | 310 | 3256 |
| state | StepDecay − C | EM, edited evidence | 3 | 0.69 | [0.4, 1.0] | +1.0 / +0.7 / +0.4 | 0.31 | 101 | 52 | 3256 |
| state | StepDecay − C | both right | 3 | 0.52 | [0.3, 0.8] | +0.6 / +0.7 / +0.3 | 0.19 | 64 | 21 | 3256 |
| state | StepDecay − C | original answer under edited evidence | 3 | 0.00 | [-0.3, 0.3] | -0.1 / -0.1 / +0.1 | 0.11 | 56 | 64 | 3256 |
| state | StepDecay − R | EM, original evidence | 3 | -6.70 | [-7.6, -5.8] | -7.9 / -6.6 / -5.6 | 1.19 | 253 | 714 | 3256 |
| state | StepDecay − R | EM, edited evidence | 3 | -2.65 | [-3.1, -2.2] | -2.8 / -2.4 / -2.7 | 0.20 | 45 | 236 | 3256 |
| state | StepDecay − R | both right | 3 | -1.50 | [-1.9, -1.1] | -1.5 / -1.5 / -1.4 | 0.05 | 30 | 141 | 3256 |
| state | StepDecay − R | original answer under edited evidence | 3 | 0.18 | [-0.0, 0.4] | +0.2 / -0.2 / +0.6 | 0.38 | 58 | 43 | 3256 |
| state | Identity − C | EM, original evidence | 3 | 14.54 | [13.3, 16.1] | +13.8 / +15.5 / +14.4 | 0.87 | 1052 | 211 | 3256 |
| state | Identity − C | EM, edited evidence | 3 | 6.30 | [5.5, 7.1] | +5.8 / +7.3 / +5.8 | 0.88 | 397 | 35 | 3256 |
| state | Identity − C | both right | 3 | 4.14 | [3.6, 4.7] | +3.5 / +5.1 / +3.8 | 0.82 | 254 | 9 | 3256 |
| state | Identity − C | original answer under edited evidence | 3 | -0.33 | [-0.7, 0.0] | -0.7 / -0.0 / -0.3 | 0.33 | 52 | 83 | 3256 |
| state | Identity − R | EM, original evidence | 3 | 5.66 | [4.7, 6.6] | +4.6 / +5.9 / +6.4 | 0.95 | 666 | 295 | 3256 |
| state | Identity − R | EM, edited evidence | 3 | 2.96 | [2.5, 3.4] | +2.0 / +4.2 / +2.7 | 1.12 | 285 | 85 | 3256 |
| state | Identity − R | both right | 3 | 2.11 | [1.7, 2.6] | +1.4 / +2.9 / +2.1 | 0.72 | 182 | 40 | 3256 |
| state | Identity − R | original answer under edited evidence | 3 | -0.14 | [-0.4, 0.1] | -0.5 / -0.2 / +0.2 | 0.32 | 39 | 51 | 3256 |
| full | R − C | EM, original evidence | 1 | 0.37 | [-0.8, 1.5] | +0.4 | – | 168 | 156 | 3256 |
| full | R − C | EM, edited evidence | 1 | -0.77 | [-1.9, 0.4] | -0.8 | – | 190 | 215 | 3256 |
| full | R − C | both right | 1 | -0.06 | [-1.4, 1.3] | -0.1 | – | 215 | 217 | 3256 |
| full | R − C | original answer under edited evidence | 1 | 0.06 | [-0.1, 0.2] | +0.1 | – | 3 | 1 | 3256 |

## Documents with several questions, K=6

All questions are read from one memory, and their answers differ.

| access | arm | seeds | documents | questions | EM | all questions of a document right |
|---|---|---|---|---|---|---|
| state | C | 3 | 2010 | 4724 | 10.41 | 1.21 |
| state | R | 3 | 2010 | 4724 | 15.51 | 2.70 |
| state | StepDecay | 3 | 2010 | 4724 | 11.60 | 1.43 |
| state | Identity | 3 | 2010 | 4724 | 17.98 | 3.68 |
| full | Direct | 3 | 2010 | 4724 | 69.63 | 45.69 |
| full | Question only | 3 | 2010 | 4724 | 2.47 | 0.18 |
| full | C | 1 | 2010 | 4724 | 68.45 | 44.58 |
| full | R | 1 | 2010 | 4724 | 68.22 | 44.13 |

## Cost of one document, K=6

Median over single documents on an otherwise idle GPU. Memory is what the reader receives.

| access | arm | seed | document_tokens | query_tokens | memory_elements | memory_bytes | write_passes | read_passes | write_ms | read_ms | read_ms_per_query_of_four | dtype | documents | device | precision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 17 | 31.00 | 18.00 | 768.00 | 3072.00 | 6.00 | 1.00 | 40.92 | 7.30 | 1.84 | float32 | 25 | Tesla V100S-PCIE-32GB | fp32 |
| state | R | 17 | 31.00 | 18.00 | 768.00 | 3072.00 | 6.00 | 1.00 | 41.65 | 7.41 | 1.86 | float32 | 25 | Tesla V100S-PCIE-32GB | fp32 |
| state | StepDecay | 17 | 31.00 | 18.00 | 768.00 | 3072.00 | 6.00 | 1.00 | 40.08 | 7.07 | 1.80 | float32 | 25 | Tesla V100S-PCIE-32GB | fp32 |
| state | Identity | 17 | 31.00 | 18.00 | 768.00 | 3072.00 | 1.00 | 1.00 | 7.16 | 7.19 | 1.84 | float32 | 25 | Tesla V100S-PCIE-32GB | fp32 |
| full | Direct | 17 | 31.00 | 18.00 | 571392.00 | 2285568.00 | 1.00 | 1.00 | 6.89 | 7.96 | 2.09 | float32 | 25 | Tesla V100S-PCIE-32GB | fp32 |
| full | Question only | 17 | 31.00 | 18.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.04 | 6.90 | 1.73 | – | 25 | Tesla V100S-PCIE-32GB | fp32 |
| full | C | 17 | 31.00 | 18.00 | 681984.00 | 2727936.00 | 7.00 | 1.00 | 50.73 | 8.45 | 2.20 | float32 | 25 | Tesla V100S-PCIE-32GB | fp32 |
| full | R | 17 | 31.00 | 18.00 | 681984.00 | 2727936.00 | 7.00 | 1.00 | 48.74 | 8.02 | 2.09 | float32 | 25 | Tesla V100S-PCIE-32GB | fp32 |

## Runs

| access | arm | seed | status | precision | device | commit | validation score by epoch | chosen epoch | updates | hours | peak memory, GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 17 | done | fp32 | Tesla V100S-PCIE-32GB | 7066a77 | 9.2 / 11.5 / 12.4 | 3 | 3291 | 1.02 | 8.70 |
| state | C | 29 | done | fp32 | Tesla V100S-PCIE-32GB | fe28894 | 9.0 / 12.5 / 13.1 | 3 | 3291 | 0.90 | 8.80 |
| state | C | 43 | done | fp32 | Tesla V100S-PCIE-32GB | 0514f7b | 9.3 / 11.9 / 12.5 | 3 | 3291 | 0.78 | 8.80 |
| state | R | 17 | done | fp32 | Tesla V100S-PCIE-32GB | 7066a77 | 15.5 / 18.3 / 17.3 | 2 | 3291 | 1.19 | 8.70 |
| state | R | 29 | done | fp32 | Tesla V100S-PCIE-32GB | cd4bb89 | 16.9 / 17.9 / 17.8 | 2 | 3291 | 1.24 | 8.80 |
| state | R | 43 | done | fp32 | Tesla V100S-PCIE-32GB | 3b6a0d5 | 15.8 / 17.9 / 18.1 | 3 | 3291 | 0.83 | 8.80 |
| state | StepDecay | 17 | done | fp32 | Tesla V100S-PCIE-32GB | cd4bb89 | 11.6 / 13.1 / 13.4 | 3 | 3291 | 1.16 | 8.70 |
| state | StepDecay | 29 | done | fp32 | Tesla V100S-PCIE-32GB | 698a91c | 11.1 / 14.1 / 14.4 | 3 | 3291 | 0.79 | 8.80 |
| state | StepDecay | 43 | done | fp32 | Tesla V100S-PCIE-32GB | 66e7c24 | 10.7 / 14.1 / 14.2 | 3 | 3291 | 0.85 | 8.80 |
| state | Identity | 17 | done | fp32 | Tesla V100S-PCIE-32GB | cd4bb89 | 18.5 / 21.4 / 21.5 | 3 | 3291 | 0.74 | 8.60 |
| state | Identity | 29 | done | fp32 | Tesla V100S-PCIE-32GB | 05d9015 | 21.3 / 22.2 / 20.7 | 2 | 3291 | 0.72 | 8.70 |
| state | Identity | 43 | done | fp32 | Tesla V100S-PCIE-32GB | 66e7c24 | 20.3 / 21.6 / 20.9 | 2 | 3291 | 0.60 | 8.70 |
| full | Direct | 17 | done | fp32 | Tesla V100S-PCIE-32GB | 10a2f93 | 59.8 / 61.6 / 60.4 | 2 | 3291 | 0.83 | 13.30 |
| full | Direct | 29 | done | fp32 | Tesla V100S-PCIE-32GB | 9b36cfa | 59.3 / 61.2 / 61.0 | 2 | 3291 | 0.63 | 13.30 |
| full | Direct | 43 | done | fp32 | Tesla V100S-PCIE-32GB | 66e7c24 | 60.1 / 61.6 / 61.6 | 2 | 3291 | 0.60 | 13.30 |
| full | Question only | 17 | done | fp32 | Tesla V100S-PCIE-32GB | 1c4222a | 2.3 / 2.5 / 2.1 | 2 | 3291 | 0.31 | 5.00 |
| full | Question only | 29 | done | fp32 | Tesla V100S-PCIE-32GB | 05d9015 | 2.4 / 2.4 / 2.3 | 1 | 3291 | 0.36 | 5.00 |
| full | Question only | 43 | done | fp32 | Tesla V100S-PCIE-32GB | 66e7c24 | 2.3 / 2.7 / 2.1 | 2 | 3291 | 0.29 | 5.00 |
| full | C | 17 | done | fp32 | Tesla V100S-PCIE-32GB | 424c3c7 | 59.4 / 61.0 / 59.7 | 2 | 3291 | 0.99 | 13.10 |
| full | R | 17 | done | fp32 | Tesla V100S-PCIE-32GB | 424c3c7 | 59.1 / 61.2 / 60.4 | 2 | 3291 | 0.97 | 13.10 |

Further files: [predictions.csv.gz](predictions.csv.gz). Every table above is also a CSV file.
