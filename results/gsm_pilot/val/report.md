# gsm_pilot on val

Qwen2.5-0.5B, full tuning, dataset gsm_aug, training rows 4096, seeds [17].

## Results

Intervals resample source questions 10,000 times with all seeds and methods kept together. They are conditional on the fitted models. Seed SD is shown separately. Train GPU-h excludes the shared warm-up, which has its own row.

| arm | seeds | EM % | seed SD | per seed | vs C (pp) | 95% CI | wins/losses | malformed % | truncated % | new tokens | ms/example (batch 1) | ms/example (batch 32) | peak GB (batch 32) | positions/example | train GPU-h | trainable params (M) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Explicit CoT (warm-up) | 1 | 41.00 | – | 41.0 | 34.20 | [29.6, 38.8] | 182/11 | 0.00 | 0.00 | 40.29 | 702.44 | 56.81 | 2.46 | 102.29 | 0.02 | 494.03 |
| C Coconut | 1 | 6.80 | – | 6.8 | – | – | – | 0.00 | 0.00 | 5.58 | 202.42 | 9.39 | 2.41 | 73.45 | 0.09 | 494.03 |
| R Residual Coconut | 1 | 6.60 | – | 6.6 | -0.20 | [-2.4, 2.0] | 15/16 | 0.00 | 0.00 | 5.63 | 218.62 | 9.66 | 2.40 | 73.51 | 0.09 | 494.03 |

## Contrasts

Only the first row is the primary endpoint. All others are exploratory. Wins and losses count question-seed pairs. An interval that covers zero does not show equivalence.

| contrast | seeds | difference_pp | ci_low | ci_high | seed_sd | per_seed | wins | losses |
|---|---|---|---|---|---|---|---|---|
| R − C (primary) | 1 | -0.20 | -2.40 | 2.00 | – | -0.2 | 15 | 16 |
| C weights: R rule − C rule | 1 | 0.20 | 0.00 | 0.60 | – | +0.2 | 1 | 0 |
| R weights: R rule − C rule | 1 | 0.00 | -1.00 | 1.00 | – | +0.0 | 3 | 3 |
| C weights: intact − replay x1 | 1 | -0.80 | -1.60 | -0.20 | – | -0.8 | 0 | 4 |
| R weights: intact − replay x1 | 1 | -0.40 | -1.40 | 0.40 | – | -0.4 | 2 | 4 |
| C weights: intact − other question's inputs | 1 | -0.60 | -1.40 | 0.00 | – | -0.6 | 0 | 3 |
| R weights: intact − other question's inputs | 1 | -0.20 | -0.60 | 0.00 | – | -0.2 | 0 | 1 |
| R weights: full R − first carry shortened | 1 | -0.40 | -1.00 | 0.00 | – | -0.4 | 0 | 2 |

## Training rule by inference rule (EM %)

Fixed weights within a row. Does not isolate gradient effects.

| trained as | run as coconut | run as residual | run as magnitude | run as direction |
|---|---|---|---|---|
| C Coconut | 6.80 | 7.00 | 6.80 | 7.20 |
| R Residual Coconut | 6.60 | 6.60 | 6.60 | 7.00 |

## Inference budget (EM %)

Trained at K=6. Larger K is extrapolation, and any change in K also shifts the end marker.

| arm | K=0 | K=1 | K=2 | K=4 | K=6 | K=8 | K=12 |
|---|---|---|---|---|---|---|---|
| C Coconut | 7.40 | 8.00 | 8.00 | 7.40 | 6.80 | 7.40 | 7.40 |
| R Residual Coconut | 7.00 | 7.20 | 6.80 | 7.00 | 6.60 | 7.00 | 6.40 |

## Flips between 6 and 12 slots

| arm | seed | change from K=6 to K=12 | questions |
|---|---|---|---|
| C Coconut | 17 | correct_to_wrong | 2 |
| C Coconut | 17 | wrong_to_correct | 5 |
| R Residual Coconut | 17 | correct_to_wrong | 4 |
| R Residual Coconut | 17 | wrong_to_correct | 3 |

## Residual embedding refinement at inference (Wang et al. eq. 3 only)

| seed | alpha | EM % | C EM % |
|---|---|---|---|
| 17 | 0.0 | 6.80 | 6.80 |
| 17 | 0.25 | 7.00 | 6.80 |
| 17 | 0.5 | 7.40 | 6.80 |
| 17 | 0.75 | 7.60 | 6.80 |

## One replaced transition (validation subset)

| weights | carry used once at t=3 | median turn of x4 (deg) | median relative change of x4 | mean change in answer NLL | change in EM (pp) |
|---|---|---|---|---|---|
| C Coconut | C Coconut | 0.00 | 0.00 | 0.00 | 0.00 |
| C Coconut | M restore magnitude | 0.92 | 0.02 | -0.01 | 0.00 |
| C Coconut | D restore direction | 14.37 | 0.27 | -0.00 | 0.00 |
| C Coconut | R Residual Coconut | 13.64 | 0.26 | -0.00 | 0.00 |
| R Residual Coconut | C Coconut | 12.50 | 0.36 | 0.01 | 0.39 |
| R Residual Coconut | M restore magnitude | 13.69 | 0.39 | 0.01 | 0.39 |
| R Residual Coconut | D restore direction | 4.87 | 0.09 | 0.01 | 0.39 |
| R Residual Coconut | R Residual Coconut | 0.00 | 0.00 | 0.00 | 0.00 |

## Median answer-NLL gradient norm at each raw state (validation subset)

A surrogate-gradient comparison at identical weights. It says nothing about training benefit by itself.

| weights | backward pass | s1 | s2 | s3 | s4 | s5 | s6 |
|---|---|---|---|---|---|---|---|
| C Coconut | R Residual Coconut | 0.00984 | 0.00479 | 0.0039 | 0.00305 | 0.00228 | 0.00166 |
| C Coconut | R, skip gradient stopped | 0.00663 | 0.00196 | 0.00138 | 0.00111 | 0.00114 | 0.00166 |
| R Residual Coconut | R Residual Coconut | 0.00906 | 0.00206 | 0.00155 | 0.00123 | 0.00101 | 0.000773 |
| R Residual Coconut | R, skip gradient stopped | 0.00727 | 0.000805 | 0.000514 | 0.000414 | 0.000425 | 0.000773 |

Local VJP check with a unit upstream vector: the largest error of the identity term is 2.53e-03, and of I − P it is 4.08e-03.

## State scale, relative update and answer quality

![mechanism](mechanism.png)

Lines are medians with interquartile bands on the fixed validation subset. Exact match is the seed mean with the seed range, on val. Values are in trace.csv.
