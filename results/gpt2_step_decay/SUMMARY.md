# Step decay on GPT-2: results

Status on 2026-12-27. The main study is finished: 18 runs, three seeds, test set scored. Still running are the third seed of the two-slot study and
the follow-up with older slots hidden ([design](../gpt2_state_only/DESIGN.md)). Neither can change the primary result.

## In short

**Fading the residual does not improve Coconut.** On 1,319 test questions and three seeds, StepDecay scores 0.73 points below Coconut, [−1.9, 0.4].

- **It repairs Residual Coconut only by making it behave like Coconut.** StepDecay is 0.96 points above R, [−0.2, 2.1], and its later slots work again.
- **The full residual is harmful here.** R is 1.69 points below C, [−2.9, −0.4], and below it at every seed.
- **R's early answers do not come from the first carry.** First and StepDecay have the same first carry and lose those early answers.

| Arm | What the next slot starts from | Six slots, EM % | Per seed | Against C, points | Two slots, EM % | Corrected by slots 3 to 6 | Loss when slot 2 / 4 / 6 gets another question's input |
|---|---|---|---|---|---|---|---|
| C, Coconut | the last output | **22.1** | 22.0 / 21.5 / 22.8 | – | 10.7 | 553 | 8.7 / 14.9 / 7.6 |
| First | full carry once, then as C | 21.6 | 21.2 / 22.9 / 20.8 | −0.51 [−1.7, 0.7] | 10.8 | 529 | 7.4 / 13.0 / 6.9 |
| **StepDecay** | carry halved at every step | **21.4** | 21.0 / 22.3 / 20.8 | **−0.73 [−1.9, 0.4]** | 12.3 | 486 | 8.9 / 12.3 / 6.4 |
| R, Residual Coconut | full carry at every step | 20.4 | 20.2 / 20.8 / 20.2 | −1.69 [−2.9, −0.4] | 16.7 | 263 | 9.5 / 2.8 / 2.1 |
| Pause | nothing: one learned vector in every slot | 20.1 | 21.2 / 18.7 / 20.4 | −2.02 [−3.4, −0.7] | 18.9 | 111 | – |
| Direct | no slots | 19.2 | 18.5 / 19.9 / 19.2 | −2.93 [−4.3, −1.5] | – | – | – |
| Explicit CoT | written steps, the starting model of every arm | 32.3 | 31.6 / 33.1 / 32.4 | | | | |

EM is the exact match of the numeric answer. "Corrected" counts answers that are wrong after two slots and right after six, out of 3,957 (questions times
seeds). Brackets are 95% intervals from resampling the questions 10,000 times. Everything in this file is on the test set unless it says validation.

## The four answers

**1. Does the main arm improve six-slot test accuracy against C at the same training budget?** No. The difference is −0.73 points [−1.9, 0.4], at the
three seeds −1.0, +0.8 and −2.0. The answer loss does not differ either: +0.02 nats [−0.03, 0.07].

**2. Does it keep R's early answers while improving late performance and corrections?** It loses the first and gains the second, but only against R.

- After two slots it scores 12.3%, 4.4 points below R [3.2, 5.7] and 1.6 above C [0.5, 2.7].
- After six slots it is ahead of R at every seed, by 0.96 points on average [−0.2, 2.1]. Its answer loss is lower by 0.07 nats [0.02, 0.12].
- It corrects 486 answers, R 263 and C 553. It also reverses the most right answers: 125, against 114 in R and 100 in C.
- Where both are wrong after two slots, it corrects 289 answers and R 224. In the same comparison with C it corrects 399 and C 436.

**3. Is any benefit already achieved by First, Direct or Pause? Does a rule change at fixed weights explain it?** There is no benefit over C to explain.

- First recovers as much from R as StepDecay does: +1.19 points [−0.1, 2.5]. The fading later carries add nothing to that: −0.23 [−1.4, 0.9].
- Pause passes no state on and is level with R: R − Pause is +0.33 [−1.0, 1.6]. StepDecay is 1.29 points above Pause [0.0, 2.6], C is 2.02 above it.
- Changing the rule without training does not help. R's weights score 22.5% with their own rule and 21.5% with the StepDecay rule (validation). Every arm
  is best with the rule it was trained with.

**4. What evidence contradicts the proposed mechanism?**

- **The first carry is not the source of the early answers.** R, First and StepDecay compute the same function up to slot 2. After six-slot training only R
  answers well there. Pause does even better (18.9%) without any state, so a good early answer mostly shows that a model relies little on its later slots.
- **Trained with two slots, C catches up.** R's lead after two slots shrinks from 6.0 points to 0.4 [−1.0, 1.8] when both have two slots in every stage (two
  of three seeds, on the other GPU).
- **The decay does its job on the state, and accuracy still does not pass C.** The input of the next slot turns by 34 to 36 degrees at every transition,
  as in C (31 to 37). In R that falls from 38 to 5. Slot 4 matters again. So larger turns and stronger slot dependence brought no gain over C.
- **The fading carries are not used.** Setting the coefficient at transition 3 or 5 to zero changes the loss by 0.00 nats. Setting it to one makes it worse
  by 0.09 and 0.04 (validation).
- **Turning more does not reliably go with more corrections.** In C it does, across thirds of the questions. In First and StepDecay the middle third is best (validation).

The [design note](DESIGN.md) fixed the reading of each outcome before training. Equal to C at six slots and near C at two supports account B: training moves
R's computation into the first slots because its later ones are weak, and nothing is added.

## Why the residual does not help here

**R's state grows until its direction hardly changes.** Its size rises from 16 at slot 1 to 96 at slot 5, while each update stays near 21. After normalization,
slots 4 to 6 read almost the same vector and add little. R with six slots (20.4%) is no better than R trained with two (20.3%, two seeds).

**The carry replaces a link that already exists.** Every slot stays readable through attention. Taking that link or the carry away from the trained models
changes validation accuracy as follows (256 questions, three seeds, points):

| Removed | C | First | StepDecay | R |
|---|---|---|---|---|
| Attention from later slots to older slots | −10.4 [−13.7, −7.3] | −9.9 [−13.0, −6.9] | −7.0 [−9.8, −4.4] | −1.4 [−3.4, 0.5] |
| The carry | – | −1.7 [−3.1, −0.3] | −1.3 [−3.4, 0.9] | −4.0 [−6.2, −2.0] |

C links its slots mainly through attention, and R mainly through the carry. The second link is no better than the first. These cuts were made in models that
never trained with them, so the sizes are rough.

**The follow-up tests this directly.** It trains C and R with older slots hidden, so that the state is the only memory. If R wins there, the explanation holds.

## How far this goes

**It is fair to call the idea a failure in this setting:** GPT-2 small, GSM8K, six slots that all stay visible, five latent epochs. Neither the full carry
nor either reduced one beats plain Coconut, and accuracy rises as the carry gets weaker.

- **Training noise is as large as the differences.** The brackets hold for these trained models only. An interval over the three seeds is −4.3 to 2.8 for the
  primary difference and −3.9 to 0.5 for R − C. A small gain or loss cannot be excluded.
- **A second training changes as much as another rule.** C and R of seed 17, trained twice, change 13 to 14% of their verdicts (validation). Two different
  rules disagree on 14 to 15% (test). In the first stage R, First and StepDecay are one function, and C's loss lies within their spread at every seed.
- **There is little for a better rule to gain.** Passing C's state through six slots is worth 2.0 points over Pause at this budget, and written reasoning scores
  another 10 points higher. The original Coconut trains 22 latent epochs. A longer schedule could change the picture.
- **Not tested:** other tasks, larger models that use their slots, other decay rates.

**What follows.** I would not try more decay rates: from R to C, every step toward less carry was level or better, and a gain below about 1.5 points
would not be visible here. The next useful result is the follow-up.

## Runs and files

- Every arm: 385,620 rows, 30,130 updates after the shared warm-up, seeds 17, 29 and 43, one RTX 4090 in BF16. Epochs were chosen on validation, and
  the test set was scored after all 18 runs.
- Training takes 4.3 h per latent run with four side by side, and 2.1 h for Direct. The mix of jobs on the GPU changed during the study, and a CPU job of mine slowed
  four runs for about three minutes, so differences of a few percent mean nothing. An answer takes 57 ms with six slots, 26 ms without, and 206 ms with written steps.
- Commands: [README](../../README.md). Rebuild the tables with `bash scripts/run_step_decay.sh report`.

| File | Content |
|---|---|
| [test/report.md](test/report.md) | primary and secondary differences, corrections, slot replacement, cost |
| [val/report.md](val/report.md) | the same on validation, rule swaps, single changed coefficients, removed routes, scale and motion, noise |
| `test/horizons.png`, `val/late_slots.png` | accuracy by slots used; turn and update size against late corrections |
| `*/predictions.jsonl.gz` | every scored answer with its arm, seed, rule, budgets and intervention |
| [../gpt2_step_decay_native2](../gpt2_step_decay_native2) | C and R trained with two slots |
