# Short SQuAD: validation set

20 of 20 planned runs are scored, on 8,600 questions. Built by `python -m recall.analyze --study short_squad --split val` from saved predictions. Intervals are 95% bootstrap intervals over articles. They do not include the spread between seeds, which is listed separately.

![figure](figure.png)

## Scores by arm

Exact match after SQuAD normalization, best over the references. K is the number of slots before the question. `Run with the rule of` keeps the trained weights and changes only the carry at test time.

| access | arm | seeds | EM at K=1 | EM at K=2 | EM at K=4 | EM at K=6 | 95% CI | per seed | F1 at K=6 | EM, answers of 1-3 tokens | EM, longer answers | EM, run with the rule of C | EM, run with the rule of R | EM with the memory of another document | EM, same writer, reader sees the slots only |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 19.80 | 18.93 | 15.93 | 12.63 | [10.1, 15.1] | 12.4 / 13.1 / 12.5 | 23.9 [20.9, 26.6] | 20.37 | 2.68 | – | 16.99 | 0.92 | – |
| state | R | 3 | 20.65 | 20.27 | 19.17 | 18.12 | [14.8, 21.3] | 18.3 / 17.9 / 18.1 | 31.9 [28.3, 35.1] | 28.23 | 5.12 | 4.10 | – | 0.75 | – |
| state | StepDecay | 3 | 19.99 | 19.56 | 17.66 | 14.00 | [11.4, 16.5] | 13.4 / 14.4 / 14.2 | 26.1 [23.1, 28.8] | 22.45 | 3.14 | 10.79 | 17.83 | 0.91 | – |
| state | Identity | 3 | – | – | – | 21.75 | [18.2, 25.1] | 21.5 / 22.2 / 21.6 | 37.5 [33.8, 40.5] | 33.20 | 7.04 | – | – | 0.68 | – |
| full | Direct | 3 | – | – | – | 61.46 | [56.7, 65.1] | 61.6 / 61.2 / 61.6 | 76.4 [73.7, 78.4] | 69.36 | 51.29 | – | – | – | – |
| full | Question only | 3 | – | – | – | 2.52 | [1.9, 3.1] | 2.5 / 2.4 / 2.7 | 8.5 [7.5, 9.5] | 4.17 | 0.41 | – | – | – | – |
| full | C | 1 | 60.80 | 60.71 | 60.90 | 60.97 | [56.2, 64.6] | 61.0 | 76.2 [73.4, 78.3] | 68.33 | 51.49 | – | – | 60.95 | 0.05 |
| full | R | 1 | 61.03 | 61.14 | 61.21 | 61.22 | [56.8, 64.7] | 61.2 | 76.3 [73.8, 78.2] | 68.44 | 51.94 | – | – | 61.24 | 0.00 |

## Paired differences

| access | difference | score | K | seeds | points | 95% CI | per seed | seed SD | questions where first is better | second is better | questions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | EM | 1 | 3 | 0.84 | [0.4, 1.3] | +1.1 / +0.7 / +0.7 | 0.20 | 862 | 722 | 8600 |
| state | R − C | EM | 2 | 3 | 1.34 | [0.9, 1.8] | +1.8 / +1.2 / +1.1 | 0.41 | 934 | 692 | 8600 |
| state | R − C | EM | 4 | 3 | 3.24 | [2.7, 3.8] | +3.7 / +2.9 / +3.2 | 0.43 | 1138 | 572 | 8600 |
| state | R − C | EM | 6 | 3 | 5.49 | [4.5, 6.3] | +6.0 / +4.9 / +5.7 | 0.57 | 1380 | 423 | 8600 |
| state | R − C | F1 | 1 | 3 | 1.42 | [1.0, 1.8] | +2.0 / +0.9 / +1.4 | 0.59 | 2618 | 2103 | 8600 |
| state | R − C | F1 | 2 | 3 | 2.38 | [2.0, 2.9] | +3.0 / +1.8 / +2.4 | 0.60 | 2814 | 1979 | 8600 |
| state | R − C | F1 | 4 | 3 | 4.89 | [4.3, 5.5] | +5.6 / +3.8 / +5.3 | 1.00 | 3208 | 1738 | 8600 |
| state | R − C | F1 | 6 | 3 | 8.08 | [7.1, 8.9] | +8.5 / +6.9 / +8.9 | 1.05 | 3658 | 1456 | 8600 |
| state | StepDecay − C | EM | 1 | 3 | 0.19 | [-0.2, 0.5] | +0.7 / -0.3 / +0.2 | 0.51 | 677 | 627 | 8600 |
| state | StepDecay − C | EM | 2 | 3 | 0.64 | [0.3, 1.0] | +1.2 / +0.0 / +0.7 | 0.57 | 741 | 603 | 8600 |
| state | StepDecay − C | EM | 4 | 3 | 1.73 | [1.3, 2.2] | +1.8 / +1.6 / +1.8 | 0.11 | 847 | 517 | 8600 |
| state | StepDecay − C | EM | 6 | 3 | 1.37 | [1.0, 1.7] | +1.0 / +1.4 / +1.7 | 0.34 | 811 | 529 | 8600 |
| state | StepDecay − C | F1 | 1 | 3 | 0.58 | [0.2, 0.9] | +0.9 / +0.1 / +0.7 | 0.41 | 2256 | 1991 | 8600 |
| state | StepDecay − C | F1 | 2 | 3 | 1.35 | [1.0, 1.7] | +1.6 / +0.8 / +1.7 | 0.51 | 2445 | 1873 | 8600 |
| state | StepDecay − C | F1 | 4 | 3 | 2.77 | [2.4, 3.2] | +2.9 / +2.2 / +3.2 | 0.48 | 2687 | 1743 | 8600 |
| state | StepDecay − C | F1 | 6 | 3 | 2.29 | [1.9, 2.7] | +1.8 / +2.1 / +3.0 | 0.62 | 2658 | 1855 | 8600 |
| state | StepDecay − R | EM | 1 | 3 | -0.66 | [-1.1, -0.3] | -0.4 / -1.0 / -0.6 | 0.34 | 692 | 805 | 8600 |
| state | StepDecay − R | EM | 2 | 3 | -0.71 | [-1.1, -0.3] | -0.7 / -1.1 / -0.3 | 0.40 | 691 | 821 | 8600 |
| state | StepDecay − R | EM | 4 | 3 | -1.51 | [-1.9, -1.1] | -1.9 / -1.3 / -1.4 | 0.33 | 627 | 917 | 8600 |
| state | StepDecay − R | EM | 6 | 3 | -4.12 | [-4.9, -3.3] | -4.9 / -3.5 / -4.0 | 0.74 | 455 | 1224 | 8600 |
| state | StepDecay − R | F1 | 1 | 3 | -0.84 | [-1.3, -0.4] | -1.2 / -0.7 / -0.6 | 0.28 | 2132 | 2418 | 8600 |
| state | StepDecay − R | F1 | 2 | 3 | -1.03 | [-1.4, -0.7] | -1.4 / -1.0 / -0.7 | 0.35 | 2134 | 2466 | 8600 |
| state | StepDecay − R | F1 | 4 | 3 | -2.12 | [-2.6, -1.6] | -2.7 / -1.5 / -2.1 | 0.60 | 2022 | 2718 | 8600 |
| state | StepDecay − R | F1 | 6 | 3 | -5.79 | [-6.5, -5.0] | -6.7 / -4.7 / -5.9 | 1.00 | 1667 | 3328 | 8600 |
| state | Identity − C | EM | 1 | 3 | 1.95 | [1.4, 2.5] | +2.0 / +1.8 / +2.1 | 0.14 | 1075 | 740 | 8600 |
| state | Identity − C | EM | 2 | 3 | 2.83 | [2.2, 3.5] | +3.0 / +2.8 / +2.7 | 0.14 | 1166 | 671 | 8600 |
| state | Identity − C | EM | 4 | 3 | 5.83 | [4.9, 6.7] | +5.8 / +5.8 / +5.8 | 0.01 | 1495 | 521 | 8600 |
| state | Identity − C | EM | 6 | 3 | 9.12 | [7.8, 10.3] | +9.1 / +9.1 / +9.1 | 0.02 | 1804 | 377 | 8600 |
| state | Identity − C | F1 | 1 | 3 | 2.97 | [2.5, 3.5] | +3.0 / +2.6 / +3.2 | 0.29 | 3003 | 1997 | 8600 |
| state | Identity − C | F1 | 2 | 3 | 4.50 | [4.0, 5.1] | +4.8 / +4.2 / +4.5 | 0.26 | 3232 | 1810 | 8600 |
| state | Identity − C | F1 | 4 | 3 | 8.85 | [8.0, 9.7] | +9.1 / +8.4 / +9.0 | 0.35 | 3830 | 1445 | 8600 |
| state | Identity − C | F1 | 6 | 3 | 13.61 | [12.4, 14.8] | +13.6 / +13.3 / +13.9 | 0.34 | 4403 | 1147 | 8600 |
| state | Identity − R | EM | 1 | 3 | 1.10 | [0.6, 1.6] | +0.9 / +1.1 / +1.3 | 0.22 | 912 | 711 | 8600 |
| state | Identity − R | EM | 2 | 3 | 1.48 | [1.0, 2.0] | +1.2 / +1.6 / +1.7 | 0.27 | 977 | 695 | 8600 |
| state | Identity − R | EM | 4 | 3 | 2.58 | [2.1, 3.1] | +2.1 / +3.0 / +2.7 | 0.43 | 1107 | 625 | 8600 |
| state | Identity − R | EM | 6 | 3 | 3.63 | [3.1, 4.2] | +3.2 / +4.2 / +3.5 | 0.55 | 1252 | 585 | 8600 |
| state | Identity − R | F1 | 1 | 3 | 1.55 | [1.1, 2.0] | +1.0 / +1.8 / +1.8 | 0.47 | 2610 | 2090 | 8600 |
| state | Identity − R | F1 | 2 | 3 | 2.12 | [1.6, 2.6] | +1.8 / +2.5 / +2.1 | 0.34 | 2757 | 2007 | 8600 |
| state | Identity − R | F1 | 4 | 3 | 3.96 | [3.5, 4.5] | +3.4 / +4.7 / +3.8 | 0.65 | 3078 | 1779 | 8600 |
| state | Identity − R | F1 | 6 | 3 | 5.53 | [5.0, 6.2] | +5.1 / +6.4 / +5.1 | 0.74 | 3346 | 1657 | 8600 |
| full | R − C | EM | 1 | 1 | 0.23 | [-0.3, 0.9] | +0.2 | – | 479 | 459 | 8600 |
| full | R − C | EM | 2 | 1 | 0.43 | [-0.2, 1.2] | +0.4 | – | 498 | 461 | 8600 |
| full | R − C | EM | 4 | 1 | 0.31 | [-0.2, 1.0] | +0.3 | – | 496 | 469 | 8600 |
| full | R − C | EM | 6 | 1 | 0.26 | [-0.3, 0.9] | +0.3 | – | 489 | 467 | 8600 |
| full | R − C | F1 | 1 | 1 | 0.10 | [-0.3, 0.6] | +0.1 | – | 792 | 758 | 8600 |
| full | R − C | F1 | 2 | 1 | 0.32 | [-0.2, 0.9] | +0.3 | – | 805 | 750 | 8600 |
| full | R − C | F1 | 4 | 1 | 0.15 | [-0.3, 0.7] | +0.1 | – | 803 | 755 | 8600 |
| full | R − C | F1 | 6 | 1 | 0.16 | [-0.3, 0.7] | +0.2 | – | 798 | 750 | 8600 |

## Documents with several questions, K=6

All questions are read from one memory, and their answers differ.

| access | arm | seeds | documents | questions | EM | all questions of a document right |
|---|---|---|---|---|---|---|
| state | C | 3 | 1631 | 3852 | 10.66 | 1.31 |
| state | R | 3 | 1631 | 3852 | 15.99 | 2.70 |
| state | StepDecay | 3 | 1631 | 3852 | 12.19 | 1.74 |
| state | Identity | 3 | 1631 | 3852 | 19.13 | 3.74 |
| full | Direct | 3 | 1631 | 3852 | 60.12 | 34.64 |
| full | Question only | 3 | 1631 | 3852 | 2.54 | 0.12 |
| full | C | 1 | 1631 | 3852 | 59.94 | 33.97 |
| full | R | 1 | 1631 | 3852 | 59.72 | 34.21 |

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
