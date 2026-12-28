# Short SQuAD with two distractor sentences: validation set

3 of 6 planned runs are scored, on 8,531 questions. Built by `python -m recall.analyze --study short_squad_d2 --split val` from saved predictions. Intervals are 95% bootstrap intervals over articles. They do not include the spread between seeds, which is listed separately.

![figure](figure.png)

## Scores by arm

Exact match after SQuAD normalization, best over the references. K is the number of slots before the question. `Run with the rule of` keeps the trained weights and changes only the carry at test time.

| access | arm | seeds | EM at K=1 | EM at K=2 | EM at K=4 | EM at K=6 | 95% CI | per seed | F1 at K=6 | EM, answers of 1-3 tokens | EM, longer answers | EM, run with the rule of C | EM, run with the rule of R | EM with the memory of another document | EM, same writer, reader sees the slots only |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 1 | 9.05 | 8.32 | 6.63 | 5.42 | [4.3, 6.5] | 5.4 | 12.6 [11.1, 14.2] | 8.84 | 1.02 | – | 7.34 | 2.44 | – |
| state | R | 1 | 10.39 | 10.00 | 9.18 | 8.55 | [7.0, 10.0] | 8.5 | 17.6 [15.6, 19.4] | 14.13 | 1.37 | 3.16 | – | 3.07 | – |
| full | Direct | 1 | – | – | – | 58.80 | [54.0, 62.5] | 58.8 | 72.9 [69.7, 75.3] | 65.98 | 49.57 | – | – | – | – |

## Paired differences

| access | difference | score | K | seeds | points | 95% CI | per seed | seed SD | questions where first is better | second is better | questions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | EM | 1 | 1 | 1.34 | [0.9, 1.8] | +1.3 | – | 362 | 248 | 8531 |
| state | R − C | EM | 2 | 1 | 1.68 | [1.2, 2.2] | +1.7 | – | 370 | 227 | 8531 |
| state | R − C | EM | 4 | 1 | 2.54 | [2.0, 3.1] | +2.5 | – | 393 | 176 | 8531 |
| state | R − C | EM | 6 | 1 | 3.13 | [2.4, 3.8] | +3.1 | – | 423 | 156 | 8531 |
| state | R − C | F1 | 1 | 1 | 2.00 | [1.4, 2.7] | +2.0 | – | 1369 | 1030 | 8531 |
| state | R − C | F1 | 2 | 1 | 2.33 | [1.7, 3.1] | +2.3 | – | 1374 | 1048 | 8531 |
| state | R − C | F1 | 4 | 1 | 3.86 | [3.3, 4.5] | +3.9 | – | 1484 | 921 | 8531 |
| state | R − C | F1 | 6 | 1 | 5.01 | [4.3, 5.7] | +5.0 | – | 1571 | 861 | 8531 |

## Documents with several questions, K=6

All questions are read from one memory, and their answers differ.

| access | arm | seeds | documents | questions | EM | all questions of a document right |
|---|---|---|---|---|---|---|
| state | C | 1 | 402 | 866 | 3.01 | 0.00 |
| state | R | 1 | 402 | 866 | 5.89 | 0.00 |
| full | Direct | 1 | 402 | 866 | 52.98 | 27.61 |

## Runs

| access | arm | seed | status | precision | device | commit | validation score by epoch | chosen epoch | updates | hours | peak memory, GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 17 | done | fp32 | Tesla V100S-PCIE-32GB | 92df34b | 3.7 / 5.3 / 5.4 | 3 | 3270 | 1.45 | 8.50 |
| state | R | 17 | done | fp32 | Tesla V100S-PCIE-32GB | 424c3c7 | 7.3 / 8.5 / 7.7 | 2 | 3270 | 1.17 | 8.50 |
| state | StepDecay | 17 | missing | – | – | – | – | – | – | – | – |
| state | Identity | 17 | missing | – | – | – | – | – | – | – | – |
| full | Direct | 17 | done | fp32 | Tesla V100S-PCIE-32GB | 92df34b | 58.4 / 58.8 / 58.2 | 2 | 3270 | 1.08 | 16.90 |
| full | Question only | 17 | missing | – | – | – | – | – | – | – | – |

Further files: [predictions.csv.gz](predictions.csv.gz). Every table above is also a CSV file.
