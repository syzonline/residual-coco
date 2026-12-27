# stage1_lr on val

Qwen2.5-0.5B, full tuning, dataset gsm_aug, training rows 131072, seeds [17].

## Results

Intervals resample source questions 10,000 times with all seeds and methods kept together. They are conditional on the fitted models. Seed SD is shown separately. Train GPU-h excludes the shared warm-up, which has its own row.

| arm | seeds | EM % | seed SD | per seed | vs C (pp) | 95% CI | wins/losses | malformed % | truncated % | new tokens | ms/example (batch 1) | ms/example (batch 32) | peak GB (batch 32) | positions/example | train GPU-h | trainable params (M) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Explicit CoT (warm-up) | 1 | 62.80 | – | 62.8 | 37.40 | [33.0, 42.0] | 195/8 | 0.00 | 0.20 | 40.22 | – | – | – | – | 1.71 | 494.03 |
| C Coconut | 1 | 25.40 | – | 25.4 | – | – | – | 0.00 | 0.00 | 28.26 | – | – | – | – | 0.83 | 494.03 |

## Contrasts

Only the first row is the primary endpoint. All others are exploratory. Wins and losses count question-seed pairs. An interval that covers zero does not show equivalence.

| contrast | seeds | difference_pp | ci_low | ci_high | seed_sd | per_seed | wins | losses |
|---|---|---|---|---|---|---|---|---|
| C weights: intact − replay x1 | 1 | 0.20 | 0.00 | 0.60 | – | +0.2 | 1 | 0 |
| C weights: intact − other question's inputs | 1 | 0.20 | -0.40 | 1.00 | – | +0.2 | 2 | 1 |
| C weights: intact − no slots | 1 | 0.20 | -1.40 | 1.80 | – | +0.2 | 9 | 8 |

## Inference budget (EM %)

Trained at K=2. Larger K is extrapolation, and any change in K also shifts the end marker.

| arm | K=0 |
|---|---|
| C Coconut | 25.20 |

## What the slots are worth (nats per question, validation)

Loss of the text that follows the slots in the last stage. A positive addition means that the run reads its own slots. Intervals resample questions.

| weights | own slots | added by no slots | added by another question's | added by random inputs |
|---|---|---|---|---|
| C Coconut | 11.45 [10.55, 12.38] | -0.00 [-0.04, 0.03] | -0.00 [-0.01, 0.01] | -0.00 [-0.03, 0.03] |
