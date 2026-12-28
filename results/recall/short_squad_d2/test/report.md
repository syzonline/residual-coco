# Short SQuAD with two distractor sentences: test set

3 of 6 planned runs are scored, on 10,492 questions. Built by `python -m recall.analyze --study short_squad_d2 --split test` from saved predictions. Intervals are 95% bootstrap intervals over articles. They do not include the spread between seeds, which is listed separately.

![figure](figure.png)

## Scores by arm

Exact match after SQuAD normalization, best over the references. K is the number of slots before the question. `Run with the rule of` keeps the trained weights and changes only the carry at test time.

| access | arm | seeds | EM at K=1 | EM at K=2 | EM at K=4 | EM at K=6 | 95% CI | per seed | F1 at K=6 | EM, answers of 1-3 tokens | EM, longer answers | EM, run with the rule of C | EM, run with the rule of R | EM with the memory of another document | EM, same writer, reader sees the slots only |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 1 | 9.75 | 8.99 | 7.59 | 5.91 | [5.0, 6.8] | 5.9 | 12.8 [11.7, 13.9] | 8.78 | 1.90 | – | 8.25 | 2.37 | – |
| state | R | 1 | 10.98 | 10.50 | 9.42 | 8.85 | [7.8, 10.0] | 8.9 | 17.7 [16.5, 19.0] | 13.10 | 2.92 | 3.53 | – | 3.03 | – |
| full | Direct | 1 | – | – | – | 67.91 | [65.8, 69.9] | 67.9 | 77.7 [76.2, 79.3] | 70.82 | 63.84 | – | – | – | – |

## Paired differences

| access | difference | score | K | seeds | points | 95% CI | per seed | seed SD | questions where first is better | second is better | questions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | EM | 1 | 1 | 1.23 | [0.7, 1.8] | +1.2 | – | 455 | 326 | 10492 |
| state | R − C | EM | 2 | 1 | 1.52 | [0.9, 2.1] | +1.5 | – | 460 | 301 | 10492 |
| state | R − C | EM | 4 | 1 | 1.83 | [1.3, 2.3] | +1.8 | – | 482 | 290 | 10492 |
| state | R − C | EM | 6 | 1 | 2.95 | [2.4, 3.4] | +2.9 | – | 546 | 237 | 10492 |
| state | R − C | F1 | 1 | 1 | 1.82 | [1.2, 2.4] | +1.8 | – | 1736 | 1376 | 10492 |
| state | R − C | F1 | 2 | 1 | 2.39 | [1.8, 3.0] | +2.4 | – | 1820 | 1291 | 10492 |
| state | R − C | F1 | 4 | 1 | 3.33 | [2.8, 3.8] | +3.3 | – | 1896 | 1226 | 10492 |
| state | R − C | F1 | 6 | 1 | 4.97 | [4.3, 5.6] | +5.0 | – | 2012 | 1120 | 10492 |

## The same question under original and edited evidence, K=6

| access | arm | seeds | pairs | EM, original evidence | EM, edited evidence | both right | original answer under edited evidence |
|---|---|---|---|---|---|---|---|
| state | C | 1 | 3240 | 10.7 [9.2, 12.4] | 0.6 [0.4, 0.9] | 0.2 [0.0, 0.3] | 2.7 [2.0, 3.4] |
| state | R | 1 | 3240 | 14.9 [13.2, 16.9] | 1.2 [0.8, 1.6] | 0.3 [0.1, 0.6] | 2.8 [2.3, 3.2] |
| full | Direct | 1 | 3240 | 77.2 [75.4, 79.0] | 63.0 [60.8, 64.9] | 57.1 [54.8, 59.2] | 0.0 [0.0, 0.1] |

## Differences on the pairs

| access | difference | rate | seeds | points | 95% CI | per seed | seed SD | pairs where first is better | second is better | pairs |
|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | EM, original evidence | 1 | 4.17 | [3.0, 5.4] | +4.2 | – | 260 | 125 | 3240 |
| state | R − C | EM, edited evidence | 1 | 0.52 | [0.2, 0.9] | +0.5 | – | 23 | 6 | 3240 |
| state | R − C | both right | 1 | 0.19 | [0.0, 0.4] | +0.2 | – | 7 | 1 | 3240 |
| state | R − C | original answer under edited evidence | 1 | 0.12 | [-0.6, 0.7] | +0.1 | – | 54 | 50 | 3240 |

## Documents with several questions, K=6

All questions are read from one memory, and their answers differ.

| access | arm | seeds | documents | questions | EM | all questions of a document right |
|---|---|---|---|---|---|---|
| state | C | 1 | 516 | 1109 | 4.49 | 0.00 |
| state | R | 1 | 516 | 1109 | 7.70 | 0.78 |
| full | Direct | 1 | 516 | 1109 | 64.37 | 40.31 |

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
