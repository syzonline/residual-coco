# gpt2_stage1 on val

gpt2, full tuning, dataset gsm_aug, training rows 131072, seeds [17].

## Results

Intervals resample source questions 10,000 times with all seeds and methods kept together. They are conditional on the fitted models. Seed SD is shown separately. Train GPU-h excludes the shared warm-up, which has its own row.

| arm | seeds | EM % | seed SD | per seed | vs C (pp) | 95% CI | wins/losses | malformed % | truncated % | new tokens | ms/example (batch 1) | ms/example (batch 32) | peak GB (batch 32) | positions/example | train GPU-h | trainable params (M) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Explicit CoT (warm-up) | 1 | 29.80 | – | 29.8 | 6.60 | [3.0, 10.2] | 61/28 | 0.00 | 0.20 | 31.14 | – | – | – | – | 0.48 | 124.44 |
| C Coconut | 1 | 23.20 | – | 23.2 | – | – | – | 0.20 | 0.00 | 23.80 | – | – | – | – | 0.11 | 124.44 |

## Contrasts

Only the first row is the primary endpoint. All others are exploratory. Wins and losses count question-seed pairs. An interval that covers zero does not show equivalence.

| contrast | seeds | difference_pp | ci_low | ci_high | seed_sd | per_seed | wins | losses |
|---|---|---|---|---|---|---|---|---|
| C weights: intact − replay x1 | 1 | 3.80 | -0.20 | 7.60 | – | +3.8 | 58 | 39 |
| C weights: intact − other question's inputs | 1 | 14.80 | 10.80 | 18.80 | – | +14.8 | 91 | 17 |
| C weights: intact − no slots | 1 | -0.40 | -4.20 | 3.40 | – | -0.4 | 46 | 48 |

## Inference budget (EM %)

Trained at K=2. Larger K is extrapolation, and any change in K also shifts the end marker.

| arm | K=0 |
|---|---|
| C Coconut | 23.60 |

## What the slots are worth (nats per question, validation)

Loss of the text that follows the slots in the last stage. A positive addition means that the run reads its own slots. Intervals resample questions.

| weights | own slots | added by no slots | added by another question's | added by random inputs |
|---|---|---|---|---|
| C Coconut | 12.43 [11.42, 13.50] | 1.59 [1.30, 1.87] | 1.77 [1.51, 2.04] | 1.35 [1.05, 1.64] |
