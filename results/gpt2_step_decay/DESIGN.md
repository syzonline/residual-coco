# Step decay on GPT-2: design note

Written on 2026-12-26, before any arm of this study was trained. The split between two servers was added when the second one became available, also
before any arm was trained. Only the choice to train the seed-43 pair of the two-slot study on the 4090 came later, a few minutes after the first runs had
started and before any of them had a result. The full specification is
[01-Residual-Coconut-Step-Decay.md](../../01-Residual-Coconut-Step-Decay.md). Base revision: `965f453d017ae6e7c5e6fe09364a3b3dfce8ecb1`, the
one the brief was written against, so nothing had to be reconciled.

**Question.** Can a strong carry from slot 1 to slot 2 keep the early answers of Residual Coconut (R), while weaker later carries bring back the
later improvement of Coconut (C)?

## What the archived pair shows

I recomputed the brief's numbers from `results/tables/` and all of them match. Validation, 500 questions, one seed:

| | C | R |
|---|---|---|
| EM after 2 / 4 / 6 slots | 10.0 / 19.8 / 23.2 | 18.6 / 21.0 / 21.8 |
| EM when slots 3 to 6 repeat the input of slot 2 | 7.0 | 18.4 |
| Wrong for both at 2 slots (387): right at 6 | 42 | 28 |
| Right for both at 2 slots (30): still right at 6 | 27 | 28 |

## The rule

$$s_{t+1}=(1-\alpha_t)\,z_t+\alpha_t\,(s_t+\Delta_t),\qquad \Delta_t=z_t-x_t-p_t .$$

C has $\alpha_t=0$, R has 1, First has 1 at $t=1$ and 0 afterwards, StepDecay has $0.5^{\,t-1}$. These statements follow from the equation:

1. **R, First and StepDecay are the same function up to slot 2.** With equal weights their first two inputs are identical. A difference in two-slot
   accuracy after separate six-slot training can only come from the learned weights.
2. **StepDecay forgets faster than its coefficients suggest.** The share of $s_1$ left in the state is the product of the coefficients: 1, 1/2, 1/8,
   1/64, 1/1024 after transitions 1 to 5. First and StepDecay therefore differ mostly at slots 3 and 4, and telling them apart will be hard.
3. **Late updates should move the input again.** If StepDecay writes updates as large as the archived R did (RMS about 21), an update would be about 1.2, 1.1,
   2, 6 and 15 times its carry. The archived R fell from 1.25 to 0.22, and C stayed between 11 and 17.
4. **The carry is not the only memory.** The answer attends to the stored keys and values of every slot, so a partial result from slot 2 stays readable in every
   arm. The rule only changes what the next slot starts from.

## Two accounts

**A. The early result is useful.** R's first transition keeps the question state next to the first update, so slot 2 holds a usable partial answer. The
later slots fail only because the state keeps growing.

- Predicts: First and StepDecay answer about as well as R after 2 slots, gain about as much as C from slots 3 to 6, and end above both.
- Weakened by: a good two-slot readout without a better six-slot result than C, or fewer corrections than C on the questions both get wrong at 2 slots.

**B. The computation moves, nothing is added.** R's later slots are weak, so training pushes the answer into the first two. The total stays the same.

- Predicts: once later slots work again, two-slot accuracy falls back toward C and six-slot accuracy matches C. When both are trained with only two slots,
  C catches up with R.
- Weakened by: StepDecay keeping R's two-slot accuracy while beating C at six slots, or R clearly beating C when both are trained with two slots.

| StepDecay at 6 slots, against C | StepDecay at 2 slots | Reading |
|---|---|---|
| better | near R | A, unless First, Pause or Direct does the same |
| equal | near R | The early answers are real but redundant with what C computes later. A is weakened |
| equal | near C | The early answers came from training weak later slots. Supports B |
| worse | either | The first carry takes something from the later slots |

If Pause or Direct reaches the same accuracy, latent steps are not shown to help at this training budget, whatever the rule. A larger turn of the input or a
stronger reaction to replaced slots is not evidence of useful reasoning by itself.

## Endpoint and power

- **Primary:** StepDecay minus C, exact match on the 1,319 test questions at six slots, seeds 17, 29 and 43. One coefficient, 0.5, fixed in advance.
- **Secondary:** StepDecay − R, First − C, First − R, StepDecay − First. Pause and Direct are compared separately.
- The test set is scored once all 18 runs have finished and validation has chosen each epoch.
- **Expected precision.** The archived pair disagreed on 14.6% of the questions. At that rate the 95% interval is about ±1.2 points if the three seeds err on
  different questions, and ±2.1 if they err on the same ones. A gain below roughly 1.5 points will probably stay inconclusive.

## Prior work on fading older states

[InfiLoop](https://arxiv.org/abs/2610.11570) (Table 2) fixes how fast older loop states lose weight. On Sudoku, weighting them down reaches 74.0%, equal weights 38.4%
and weighting them up 2.0%. That supports fading in principle. It is a different mechanism: a content-weighted average over loop iterations of a small
recurrent model, with a constant decay per step and no stored slot per iteration.

## Choices

- **C and R are trained again** next to the new arms, so that all six share code, data order and hardware conditions. The archived pair is reported separately.
- **Warm-ups.** Seed 17 reuses the archived one. Seeds 29 and 43 are trained with the same config.
- **Side by side.** Four runs share the GPU at the brief's micro-batch of 32, with NVIDIA MPS so that their kernels overlap. Together they train 494 examples per
  second, against 425 without MPS and 263 for two runs. Training hours are therefore only comparable between equally loaded runs. Inference is timed
  without MPS and with nothing else running.
- **Two servers, split by study and seed, never by arm.** All 18 main runs use one RTX 4090 in BF16, so hardware cannot explain any primary or secondary
  difference. The native two-slot study uses FP32 for every run, because seeds 17 and 29 run on a Tesla V100S, which has no BF16 hardware. Seed 43 follows on the
  4090, since the V100S has a quarter of its speed. Both arms of a seed always share a GPU. Setting this study next to truncated six-slot models also crosses
  precision and partly hardware, so that comparison is descriptive.
- **Size of the hardware effect.** The shared starting model of seed 17 gets the same verdict on 497 of 500 validation questions on the V100S in FP32 as on the
  4090 in BF16 (exact match 30.0 against 29.8).
- **Extra checkpoints.** The weights after stages 1 to 3 and of the epoch that was not selected are kept on the second server. They are not used for selection.
- **Slot losses** are saved per question after stage 2 as well as stage 3. It costs seconds, and stage 1 has too few slots for either control.
