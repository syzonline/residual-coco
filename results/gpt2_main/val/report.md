# gpt2_main on val

gpt2, full tuning, dataset gsm_aug, training rows all, seeds [17].

## Results

Intervals resample source questions 10,000 times with all seeds and methods kept together. They are conditional on the fitted models. Seed SD is shown separately. Train GPU-h excludes the shared warm-up, which has its own row.

| arm | seeds | EM % | seed SD | per seed | vs C (pp) | 95% CI | wins/losses | malformed % | truncated % | new tokens | ms/example (batch 1) | ms/example (batch 32) | peak GB (batch 32) | positions/example | train GPU-h | trainable params (M) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Explicit CoT (warm-up) | 1 | 29.80 | – | 29.8 | 6.60 | [2.4, 11.0] | 78/45 | 0.00 | 0.20 | 31.14 | – | – | – | – | 0.48 | 124.44 |
| C Coconut | 1 | 23.20 | – | 23.2 | – | – | – | 0.00 | 0.00 | 3.26 | – | – | – | – | 3.66 | 124.44 |
| R Residual Coconut | 1 | 21.80 | – | 21.8 | -1.40 | [-4.8, 2.0] | 33/40 | 0.00 | 0.00 | 3.25 | – | – | – | – | 3.62 | 124.44 |

## Contrasts

Only the first row is the primary endpoint. All others are exploratory. Wins and losses count question-seed pairs. An interval that covers zero does not show equivalence.

| contrast | seeds | difference_pp | ci_low | ci_high | seed_sd | per_seed | wins | losses |
|---|---|---|---|---|---|---|---|---|
| R − C (primary) | 1 | -1.40 | -4.80 | 2.00 | – | -1.4 | 33 | 40 |
| C weights: R rule − C rule | 1 | -11.40 | -14.80 | -8.00 | – | -11.4 | 10 | 67 |
| R weights: R rule − C rule | 1 | 1.40 | -1.20 | 4.00 | – | +1.4 | 26 | 19 |
| C weights: intact − replay x1 | 1 | 12.80 | 9.00 | 16.60 | – | +12.8 | 81 | 17 |
| R weights: intact − replay x1 | 1 | 9.20 | 6.00 | 12.60 | – | +9.2 | 61 | 15 |
| C weights: intact − other question's inputs | 1 | 21.20 | 17.40 | 25.00 | – | +21.2 | 110 | 4 |
| R weights: intact − other question's inputs | 1 | 20.60 | 17.00 | 24.20 | – | +20.6 | 105 | 2 |
| C weights: intact − no slots | 1 | 16.60 | 13.00 | 20.40 | – | +16.6 | 92 | 9 |
| R weights: intact − no slots | 1 | 13.40 | 9.80 | 17.00 | – | +13.4 | 80 | 13 |
| (R − C) in intact − no slots | 1 | -3.20 | -7.20 | 0.80 | – | -3.2 | 39 | 52 |
| (R − C) in intact − other question's inputs | 1 | -0.60 | -4.40 | 3.00 | – | -0.6 | 40 | 44 |
| C weights: intact − x2 repeated after slot 2 | 1 | 16.20 | 12.40 | 20.00 | – | +16.2 | 94 | 13 |
| R weights: intact − x2 repeated after slot 2 | 1 | 3.40 | 0.80 | 6.00 | – | +3.4 | 32 | 15 |
| (R − C) in intact − x2 repeated after slot 2 | 1 | -12.80 | -17.20 | -8.60 | – | -12.8 | 28 | 87 |
| R weights: full R − first carry shortened | 1 | 0.00 | -1.80 | 1.80 | – | +0.0 | 10 | 10 |

## Training rule by inference rule (EM %)

Fixed weights within a row. Does not isolate gradient effects.

| trained as | run as coconut | run as residual | run as magnitude | run as direction |
|---|---|---|---|---|
| C Coconut | 23.20 | 11.80 | 6.00 | 24.40 |
| R Residual Coconut | 20.40 | 21.80 | 10.40 | 17.20 |

## Inference budget (EM %)

Trained at K=6. Larger K is extrapolation, and any change in K also shifts the end marker.

| arm | K=0 | K=1 | K=2 | K=4 | K=6 | K=8 | K=12 |
|---|---|---|---|---|---|---|---|
| C Coconut | 6.60 | 8.00 | 10.00 | 19.80 | 23.20 | 22.80 | 21.60 |
| R Residual Coconut | 8.40 | 10.80 | 18.60 | 21.00 | 21.80 | 20.80 | 19.80 |

## What the slots are worth (nats per question, validation)

Loss of the text that follows the slots in the last stage. A positive addition means that the run reads its own slots. Intervals resample questions.

| weights | own slots | added by no slots | added by another question's | added by random inputs |
|---|---|---|---|---|
| C Coconut | 3.72 [3.46, 3.97] | 1.11 [0.90, 1.31] | 3.07 [2.73, 3.42] | 1.15 [0.95, 1.35] |
| R Residual Coconut | 3.89 [3.62, 4.17] | 0.98 [0.78, 1.19] | 2.63 [2.31, 2.96] | 1.18 [0.95, 1.41] |
| R − C, paired | 0.18 [0.01, 0.35] | -0.13 [-0.32, 0.06] | -0.43 [-0.72, -0.15] | 0.03 [-0.17, 0.23] |

## Which slots the answer depends on (EM %)

All other slots keep the inputs of the intact run.

| arm | slot inputs | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 |
|---|---|---|---|---|---|---|---|
| C Coconut | another question's in slot t only | 23.00 | 15.40 | 22.20 | 7.60 | 23.60 | 16.20 |
| C Coconut | x_t repeated in every later slot | 10.40 | 7.00 | 12.00 | 19.00 | 21.40 | 23.20 |
| R Residual Coconut | another question's in slot t only | 20.40 | 12.40 | 18.00 | 19.00 | 18.80 | 19.40 |
| R Residual Coconut | x_t repeated in every later slot | 12.60 | 18.40 | 19.60 | 22.20 | 21.60 | 21.80 |

## Flips between 6 and 12 slots

| arm | seed | change from K=6 to K=12 | questions |
|---|---|---|---|
| C Coconut | 17 | correct_to_wrong | 15 |
| C Coconut | 17 | wrong_to_correct | 7 |
| R Residual Coconut | 17 | correct_to_wrong | 17 |
| R Residual Coconut | 17 | wrong_to_correct | 7 |

## State scale, relative update and answer quality

![mechanism](mechanism.png)

Lines are medians with interquartile bands on the fixed validation subset. Exact match is the seed mean with the seed range, on val. Values are in trace.csv.
