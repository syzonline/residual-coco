# stage1_size on val

Qwen2.5-0.5B, full tuning, dataset gsm_aug, training rows 131072, seeds [17].

## Results

Intervals resample source questions 10,000 times with all seeds and methods kept together. They are conditional on the fitted models. Seed SD is shown separately. Train GPU-h excludes the shared warm-up, which has its own row.

| arm | seeds | EM % | seed SD | per seed | vs C (pp) | 95% CI | wins/losses | malformed % | truncated % | new tokens | ms/example (batch 1) | ms/example (batch 32) | peak GB (batch 32) | positions/example | train GPU-h | trainable params (M) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Explicit CoT (warm-up) | 1 | 62.80 | – | 62.8 | 14.20 | [10.2, 18.2] | 94/23 | 0.00 | 0.20 | 40.22 | – | – | – | – | 1.71 | 494.03 |
| C Coconut | 1 | 48.60 | – | 48.6 | – | – | – | 0.00 | 0.00 | 29.07 | – | – | – | – | 0.81 | 494.03 |

## Contrasts

Only the first row is the primary endpoint. All others are exploratory. Wins and losses count question-seed pairs. An interval that covers zero does not show equivalence.

| contrast | seeds | difference_pp | ci_low | ci_high | seed_sd | per_seed | wins | losses |
|---|---|---|---|---|---|---|---|---|
| C weights: intact − replay x1 | 1 | 0.40 | -0.60 | 1.40 | – | +0.4 | 4 | 2 |
| C weights: intact − other question's inputs | 1 | 0.80 | 0.00 | 1.80 | – | +0.8 | 5 | 1 |
| C weights: intact − no slots | 1 | 1.20 | -1.40 | 3.80 | – | +1.2 | 25 | 19 |

## Inference budget (EM %)

Trained at K=2. Larger K is extrapolation, and any change in K also shifts the end marker.

| arm | K=0 |
|---|---|
| C Coconut | 47.40 |

## What the slots are worth (nats per question, validation)

Loss of the text that follows the slots in the last stage. A positive addition means that the run reads its own slots. Intervals resample questions.

| weights | own slots | added by no slots | added by another question's | added by random inputs |
|---|---|---|---|---|
| C Coconut | 8.36 [7.60, 9.18] | 0.06 [-0.03, 0.15] | -0.02 [-0.03, 0.00] | 0.00 [-0.04, 0.04] |
