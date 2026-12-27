# gsm_main on test

Qwen2.5-0.5B, full tuning, dataset gsm_aug, training rows 32768, seeds [17, 29, 43].

## Results

Intervals resample source questions 10,000 times with all seeds and methods kept together. They are conditional on the fitted models. Seed SD is shown separately. Train GPU-h excludes the shared warm-up, which has its own row.

| arm | seeds | EM % | seed SD | per seed | vs C (pp) | 95% CI | wins/losses | malformed % | truncated % | new tokens | ms/example (batch 1) | ms/example (batch 32) | peak GB (batch 32) | positions/example | train GPU-h | trainable params (M) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Explicit CoT (warm-up) | 3 | 45.97 | 0.72 | 46.8 / 45.7 / 45.4 | 30.22 | [27.8, 32.7] | 1337/141 | 0.00 | 0.05 | 40.99 | 836.94 | 54.09 | 2.44 | 103.44 | 0.14 | 494.03 |
| Pause as thought | 3 | 15.42 | 0.69 | 15.9 / 15.7 / 14.6 | -0.33 | [-1.4, 0.7] | 198/211 | 0.00 | 0.00 | 5.59 | 206.88 | 9.30 | 2.37 | 74.28 | 0.71 | 494.03 |
| C Coconut | 3 | 15.74 | 0.44 | 15.9 / 15.2 / 16.1 | – | – | – | 0.03 | 0.00 | 5.59 | 206.00 | 9.39 | 2.37 | 74.28 | 0.71 | 494.03 |
| R Residual Coconut | 3 | 15.37 | 0.76 | 15.3 / 16.1 / 14.6 | -0.38 | [-1.4, 0.6] | 186/201 | 0.00 | 0.00 | 5.59 | 205.97 | 9.31 | 2.37 | 74.28 | 0.72 | 494.03 |
| AGCLR (adapted) | 3 | 15.67 | 0.81 | 16.6 / 15.2 / 15.2 | -0.08 | [-1.1, 0.9] | 192/195 | 0.00 | 0.00 | 5.59 | 207.63 | 9.44 | 2.38 | 74.28 | 0.72 | 496.44 |
| M restore magnitude | 3 | 15.90 | 0.29 | 16.2 / 15.7 / 15.8 | 0.15 | [-0.8, 1.1] | 213/207 | 0.00 | 0.00 | 5.58 | 212.46 | 9.60 | 2.37 | 74.26 | 0.71 | 494.03 |
| D restore direction | 3 | 14.89 | 0.42 | 15.2 / 14.4 / 15.1 | -0.86 | [-1.8, 0.1] | 174/208 | 0.00 | 0.00 | 5.58 | 213.79 | 9.63 | 2.37 | 74.28 | 0.71 | 494.03 |
| R, skip gradient stopped | 3 | 16.22 | 0.68 | 16.9 / 16.2 / 15.5 | 0.48 | [-0.5, 1.5] | 205/186 | 0.00 | 0.00 | 5.59 | 208.92 | 9.38 | 2.37 | 74.28 | 0.70 | 494.03 |

## Contrasts

Only the first row is the primary endpoint. All others are exploratory. Wins and losses count question-seed pairs. An interval that covers zero does not show equivalence.

| contrast | seeds | difference_pp | ci_low | ci_high | seed_sd | per_seed | wins | losses |
|---|---|---|---|---|---|---|---|---|
| R − C (primary) | 3 | -0.38 | -1.36 | 0.58 | 1.19 | -0.6 / +0.9 / -1.4 | 186 | 201 |
| R − M | 3 | -0.53 | -1.49 | 0.43 | 0.86 | -0.9 / +0.5 / -1.1 | 183 | 204 |
| R − D | 3 | 0.48 | -0.43 | 1.34 | 1.14 | +0.2 / +1.7 / -0.5 | 174 | 155 |
| R − M − D + C (interaction) | 3 | 0.33 | -0.99 | 1.64 | 0.83 | -0.2 / +1.3 / -0.2 | 281 | 269 |
| R − R with skip gradient stopped (retrained) | 3 | -0.86 | -1.82 | 0.08 | 0.76 | -1.6 / -0.1 / -0.9 | 174 | 208 |
| R − AGCLR | 3 | -0.30 | -1.31 | 0.68 | 1.12 | -1.3 / +0.9 / -0.5 | 198 | 210 |
| C − pause | 3 | 0.33 | -0.68 | 1.36 | 0.99 | +0.0 / -0.5 / +1.4 | 211 | 198 |
| R − pause | 3 | -0.05 | -1.01 | 0.88 | 0.53 | -0.6 / +0.5 / +0.0 | 192 | 194 |
| C weights: R rule − C rule | 3 | 0.03 | -0.18 | 0.23 | 0.12 | +0.2 / +0.0 / -0.1 | 10 | 9 |
| R weights: R rule − C rule | 3 | -0.35 | -0.76 | 0.03 | 0.29 | -0.2 / -0.2 / -0.7 | 22 | 36 |
| C weights: intact − replay x1 | 3 | 0.03 | -0.23 | 0.28 | 0.42 | -0.4 / +0.0 / +0.5 | 12 | 11 |
| R weights: intact − replay x1 | 3 | -0.40 | -0.73 | -0.05 | 0.54 | +0.1 / -0.3 / -1.0 | 16 | 32 |
| C weights: intact − other question's inputs | 3 | 0.00 | -0.18 | 0.18 | 0.13 | -0.1 / -0.1 / +0.2 | 7 | 7 |
| R weights: intact − other question's inputs | 3 | -0.13 | -0.45 | 0.18 | 0.29 | +0.1 / +0.0 / -0.5 | 17 | 22 |
| R weights: full R − first carry shortened | 3 | -0.25 | -0.48 | -0.05 | 0.16 | -0.1 / -0.3 / -0.4 | 4 | 14 |
| M weights: per-example − fixed schedule | 3 | 0.08 | -0.20 | 0.35 | 0.26 | -0.2 / +0.2 / +0.2 | 16 | 13 |

## Training rule by inference rule (EM %)

Fixed weights within a row. Does not isolate gradient effects.

| trained as | run as coconut | run as residual | run as magnitude | run as direction |
|---|---|---|---|---|
| C Coconut | 15.74 | 15.77 | 15.72 | 15.69 |
| R Residual Coconut | 15.72 | 15.37 | 15.77 | 15.57 |

## Inference budget (EM %)

Trained at K=6. Larger K is extrapolation, and any change in K also shifts the end marker.

| arm | K=0 | K=1 | K=2 | K=4 | K=6 | K=8 | K=12 |
|---|---|---|---|---|---|---|---|
| Pause as thought | 15.39 | 15.52 | 15.64 | 15.62 | 15.42 | 15.26 | 15.44 |
| C Coconut | 15.85 | 15.79 | 15.85 | 15.57 | 15.74 | 15.77 | 15.79 |
| R Residual Coconut | 15.92 | 15.64 | 15.64 | 15.54 | 15.37 | 15.64 | 15.77 |
| AGCLR (adapted) | 15.82 | 15.67 | 15.74 | 15.67 | 15.67 | 15.95 | 15.85 |
| M restore magnitude | 15.77 | 15.67 | 16.00 | 15.90 | 15.90 | 15.97 | 16.00 |
| D restore direction | 14.78 | 14.81 | 14.86 | 14.99 | 14.89 | 14.78 | 14.86 |
| R, skip gradient stopped | 16.12 | 16.33 | 16.50 | 16.40 | 16.22 | 16.65 | 16.33 |

## Flips between 6 and 12 slots

| arm | seed | change from K=6 to K=12 | questions |
|---|---|---|---|
| C Coconut | 17 | correct_to_wrong | 17 |
| C Coconut | 17 | wrong_to_correct | 14 |
| C Coconut | 29 | correct_to_wrong | 9 |
| C Coconut | 29 | wrong_to_correct | 14 |
| C Coconut | 43 | correct_to_wrong | 13 |
| C Coconut | 43 | wrong_to_correct | 13 |
| R Residual Coconut | 17 | correct_to_wrong | 10 |
| R Residual Coconut | 17 | wrong_to_correct | 10 |
| R Residual Coconut | 29 | correct_to_wrong | 10 |
| R Residual Coconut | 29 | wrong_to_correct | 14 |
| R Residual Coconut | 43 | correct_to_wrong | 5 |
| R Residual Coconut | 43 | wrong_to_correct | 17 |

## Residual embedding refinement at inference (Wang et al. eq. 3 only)

| seed | alpha | EM % | C EM % |
|---|---|---|---|
| 17 | 0.25 | 15.77 | 15.92 |
| 29 | 0.0 | 15.24 | 15.24 |
| 43 | 0.75 | 16.00 | 16.07 |

## One replaced transition (validation subset)

| weights | carry used once at t=3 | median turn of x4 (deg) | median relative change of x4 | mean change in answer NLL | change in EM (pp) |
|---|---|---|---|---|---|
| C Coconut | C Coconut | 0.00 | 0.00 | 0.00 | 0.00 |
| C Coconut | M restore magnitude | 1.55 | 0.03 | -0.00 | 0.13 |
| C Coconut | D restore direction | 16.10 | 0.29 | -0.00 | -0.13 |
| C Coconut | R Residual Coconut | 15.56 | 0.28 | -0.01 | 0.13 |
| R Residual Coconut | C Coconut | 13.30 | 0.38 | 0.01 | -0.26 |
| R Residual Coconut | M restore magnitude | 14.63 | 0.41 | 0.01 | -0.13 |
| R Residual Coconut | D restore direction | 4.10 | 0.07 | 0.00 | -0.26 |
| R Residual Coconut | R Residual Coconut | 0.00 | 0.00 | 0.00 | 0.00 |

## Median answer-NLL gradient norm at each raw state (validation subset)

A surrogate-gradient comparison at identical weights. It says nothing about training benefit by itself.

| weights | backward pass | s1 | s2 | s3 | s4 | s5 | s6 |
|---|---|---|---|---|---|---|---|
| C Coconut | R Residual Coconut | 0.00316 | 0.00171 | 0.0013 | 0.00105 | 0.000866 | 0.000714 |
| C Coconut | R, skip gradient stopped | 0.00169 | 0.000597 | 0.000388 | 0.000345 | 0.000374 | 0.000714 |
| R Residual Coconut | R Residual Coconut | 0.00825 | 0.00264 | 0.00185 | 0.00148 | 0.00122 | 0.000958 |
| R Residual Coconut | R, skip gradient stopped | 0.0048 | 0.000942 | 0.000533 | 0.000486 | 0.000523 | 0.000958 |

Local VJP check with a unit upstream vector: the largest error of the identity term is 3.47e-03, and of I − P it is 3.47e-03.

## State scale, relative update and answer quality

![mechanism](mechanism.png)

Lines are medians with interquartile bands on the fixed validation subset. Exact match is the seed mean with the seed range, on test. Values are in trace.csv.
