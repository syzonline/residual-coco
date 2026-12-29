# Why the residual does not help Coconut

Status on 2026-12-27. All runs are finished and scored on the test set: the main study (18 GPT-2 runs), the two-slot pairs (6 runs), both with three seeds,
and the pairs with older slots hidden ([design](gpt2_state_only/DESIGN.md), 4 runs, two seeds). The follow-up on a task where the carry does help is in
[recall/SUMMARY.md](recall/SUMMARY.md).

## In short

**The idea fails in this setting.** Carrying the raw state from slot to slot makes Coconut 1.7 points worse on the GSM8K test set. Fading the carry brings
it back to about Coconut's level, not above it.

**Root cause: the residual protects information that Coconut does not lose, and the protection has a price.**

1. **Nothing to protect.** Coconut passes on what the next slot needs without a carry. This holds even with older slots hidden, when the state is the only
   link between slots: Coconut then answers 20.7% and Residual Coconut 19.7%.
2. **The price.** The carried sum grows with every slot, so each new update counts for less. From slot 4 on, the input hardly changes and the slots
   contribute little. Going from two to six slots takes Coconut from 19.9 to 22.1% and leaves Residual Coconut at 20.4%.
3. **The early lead is not a gain.** Residual Coconut answers more questions after two slots because training moves the work forward, not because more
   work gets done.

**Judgement.** Failure can be declared for GPT-2 small on GSM8K with six slots and this training budget, whether older slots are visible or hidden, and
not beyond that. Points 2 and 3 are well supported. Point 1 is probable: its direct test has two seeds.

**Corrected after the last runs.** This summary used to give attention as the reason for point 1: later slots can look up earlier results, so a carry
is superfluous. That predicts a clear win for Residual Coconut once older slots are hidden. The win did not come, so the reason is withdrawn.

## 1. Results

A *slot* is a latent position between question and answer. Slot $t$ reads the normalized state $s_t$ and computes an update $\Delta_t$; its output is $z_t$.
The *carry* is the old state that is added to the update: $s_{t+1}=(1-\alpha_t)\,z_t+\alpha_t\,(s_t+\Delta_t)$.

| Arm | Next slot starts from | Test, % right | Per seed | Against C, points | Interval over seeds |
|---|---|---|---|---|---|
| C, Coconut | the last output, $\alpha=0$ | **22.1** | 22.0 / 21.5 / 22.8 | – | – |
| First | the full carry once, then as C | 21.6 | 21.2 / 22.9 / 20.8 | −0.5 [−1.7, 0.7] | [−4.8, 3.8] |
| **StepDecay**, the main method | a carry halved at every step | **21.4** | 21.0 / 22.3 / 20.8 | **−0.7 [−1.9, 0.4]** | [−4.2, 2.7] |
| R, Residual Coconut | the full carry at every step, $\alpha=1$ | 20.4 | 20.2 / 20.8 / 20.2 | −1.7 [−2.9, −0.4] | [−4.0, 0.6] |
| Pause | nothing: one learned vector in every slot | 20.1 | 21.2 / 18.7 / 20.4 | −2.0 [−3.4, −0.7] | [−4.6, 0.6] |
| Direct | no slots | 19.2 | 18.5 / 19.9 / 19.2 | −2.9 [−4.3, −1.5] | [−5.7, −0.2] |
| Explicit CoT | written steps, the starting model of every arm | 32.3 | 31.6 / 33.1 / 32.4 | | |

Exact match of the numeric answer on 1,319 questions. The first interval (95%) resamples the questions and holds for these trained models. The second covers
the luck of a training run, estimated from three seeds only.

C and R were also trained in two other ways:

| Trained with | Seeds | C, % right | R, % right | R − C, points | Per seed |
|---|---|---|---|---|---|
| Two slots | 3 | 19.9 | 20.4 | +0.6 [−0.6, 1.8] | +0.4 / +0.4 / +1.0 |
| Six slots (as above) | 3 | 22.1 | 20.4 | −1.7 [−2.9, −0.4] | −1.7 / −0.8 / −2.6 |
| Six slots, older ones hidden | 2 | 20.7 | 19.7 | −0.9 [−2.3, 0.4] | −0.7 / −1.2 |
| Six slots, all visible, the same two seeds | 2 | 21.8 | 20.5 | −1.3 [−2.7, 0.3] | −1.7 / −0.8 |

*Hidden* means that a slot sees the question and itself, and the answer sees the question and the last slot.

## 2. Root cause

![Accuracy by slots used, turn of the input, cost of replaced slots, difference to Coconut in three training setups](root_cause.png)

The table shows what each arm does inside its slots. Intervals are in the reports ([test](gpt2_step_decay/test/report.md),
[validation](gpt2_step_decay/val/report.md), [two slots](gpt2_step_decay_native2/test/report.md), [older slots hidden](gpt2_state_only/test/report.md)).

| | Measured | C | First | StepDecay | R |
|---|---|---|---|---|---|
| | **What links the slots** (validation, points lost) | | | | |
| 1 | Attention from later to older slots removed | 10.4 | 9.9 | 7.0 | 1.4 |
| 2 | Carry removed | has none | 1.7 | 1.3 | 4.0 |
| 3 | Answer sees only the last slot | 14.1 | 13.9 | 12.6 | 10.3 |
| | **What the later slots do** | | | | |
| 4 | Turn of the input at slots 2 to 6, degrees (validation) | 31, 37, 36, 36, 33 | 37, 38, 43, 39, 34 | 35, 35, 34, 36, 34 | 38, 20, 11, 7, 5 |
| 5 | Another question's input in slot 4, points lost (test) | 14.9 | 13.0 | 12.3 | 2.8 |
| 6 | Slot 4's input repeated in slots 5 and 6, points lost (test) | 2.9 | 2.6 | 2.4 | 0.4 |
| 7 | Wrong after two slots, right after six (test, of 3,957) | 553 | 529 | 486 | 263 |
| | **When the answer is there** | | | | |
| 8 | Right after 2 / 4 / 6 slots, % (test) | 10.7 / 19.7 / 22.1 | 10.8 / 19.6 / 21.6 | 12.3 / 19.9 / 21.4 | 16.7 / 19.4 / 20.4 |
| 9 | Result of the first step readable by slot 2 / slot 6, % (validation) | 28 / 64 | 36 / 65 | 35 / 64 | 54 / 60 |
| 10 | Right when trained with two slots, % (test) | 19.9 | – | – | 20.4 |

Row 7 counts 1,319 questions at three seeds. In row 9 a result is readable if its first token is among the five most likely next tokens at one of these
slots. For the result of another question this happens in 23 to 27% of the cases.

### There is nothing to protect

- **The carry does not help even where it should matter most.** With older slots hidden, the state is the only link between slots. R − C is still −0.9 points
  [−2.3, 0.4].
- **Coconut hardly needs help there.** Hiding older slots costs it 1.1 points [−0.5, 2.7] on the test set. A perfect memory could win back no more than that.
- **The updates carry what is needed.** With older slots hidden, each Coconut update is 7 to 15 times as large as what remains of the old state, so the old
  state is practically overwritten. In R, removing every carry from the finished models still leaves 18.3 of 21.2% (validation).
- **Where the sum cannot grow, the carry brings no clear gain.** Trained with two slots, R − C is +0.6 points [−0.6, 1.8]. With a single carry in six
  slots, First − C is −0.5 [−1.7, 0.7].
- **Attention is used, but not needed.** Cutting it in the finished models costs C 10.4 points [7.3, 13.7] and R 1.4 [−0.5, 3.4] (row 1). Trained without it from
  the start, C learns to do without.

### The growing sum weakens the later slots

- **The input stops moving.** R's state grows from 16 to 96 over five slots while each update stays near 21. A slot reads only the direction of the
  state, and that turns less and less (row 4).
- **So the later slots contribute little.** A wrong input in slot 4 costs R 2.8 points and C 14.9 (row 5). Repeating slot 4's input in the last two slots costs
  R 0.4 [−0.1, 0.8] and C 2.9 [1.9, 3.9] (row 6).
- **This is where R falls behind.** After four slots it is level with C, −0.3 [−1.6, 1.0]. From slots 5 and 6 it gains 1.4 points less [0.3, 2.5].
- **More slots help C and not R.** From two to six trained slots C gains 2.2 points [0.9, 3.6] and R 0.0 [−1.2, 1.1]. The two studies used different GPUs, but
  the two models of a pair always shared one.
- **It happens again with older slots hidden.** R's input turns by 23, 13, 8, 5 and 4 degrees. After four slots R is level with C, +0.5 [−0.9, 1.9], and from slots
  5 and 6 it gains 1.5 points less [0.3, 2.7].
- **Stopping the growth undoes it.** First and StepDecay keep the first carry and drop or fade the rest. Turn, slot dependence and corrections return (rows 4 to 7).
- **It starts early in training.** After the stage with four slots, a wrong input in slot 4 adds 0.2 nats to R's loss and 1.3 to C's (validation).

### The early lead is the same work done sooner

- **The carry does not produce it.** R, First and StepDecay compute the same function up to slot 2, yet only R answers well there (row 8). Pause passes no
  state on at all and answers 18.9% after two slots.
- **Coconut catches up when it is trained for two slots** (row 10). R's lead after two slots is 6.0 points [4.6, 7.3] in the six-slot models and 0.6 in these.
- **Coconut can answer early, too.** With older slots hidden, C of seed 29 is right on 16.1% after two slots, R on 15.2%. After six slots C is still ahead.
- **R finds the first result sooner, not more often.** By slot 2 it is readable in 54% of the questions, against 28% in C, which is chance level. By slot 6 it is
  60% and 64% (row 9).

### Why a fading carry stops at Coconut's level

It removes the price, and there is no benefit left to collect. The later slots work again and most of the early lead is gone. The model does not use the faded
carries: setting the third or fifth coefficient to zero changes the loss by 0.00 nats (validation).

## 3. Other explanations

| Explanation | Evidence | Verdict |
|---|---|---|
| Attention makes the carry superfluous | Predicts that R wins with older slots hidden. R − C is −0.9 points [−2.3, 0.4], only 0.3 [−1.7, 2.3] higher than with visible slots | Not supported. A small part is possible |
| R only needs more training | In the last epoch both arms still gain about 3 points on validation, but the gap does not close: −1.1, then −1.4. C's validation loss still falls (−0.05 / −0.05 / −0.00 by seed), R's does not (+0.04 / +0.00 / +0.02) | Not supported. Longer schedules were not tested |
| The decay rate is wrong | Carrying once, halving, and carrying fully give 21.6, 21.4 and 20.4%, all below C | Unlikely. A gain under about 1.5 points would not be visible here |
| The rule helps if it is only applied at test time | With fixed weights, every arm is best with the rule it was trained with (validation) | Not supported |
| The slots do not matter in this model | Another question's slots take C from 22.1 to 2.9% | Excluded |
| A programming error | All arms share one code path and differ in one coefficient. Tests recompute the rollouts independently. A published GPT-2 Coconut scores 35.4% in this evaluator (validation) | Unlikely |
| Chance | R is below C at every seed, and its answer loss is higher by 0.10 nats [0.04, 0.15] | Unlikely for R, open for the small differences of First and StepDecay |

## 4. What speaks against this account

- **The mechanism changes far more than the accuracy.** R depends on slot 4 a fifth as much as C and loses 1.7 points. Most of the lost late work is made up for in
  the first slots.
- **More movement does not reliably mean more corrections.** Across the questions of one arm this holds in C. In First and StepDecay the middle third
  is best (validation).
- **The recovery is not certain in accuracy.** StepDecay is 1.0 point above R [−0.2, 2.1] and First 1.2 [−0.1, 2.5]. Only their answer losses are clearly
  lower, by 0.07 [0.02, 0.12] and 0.06 nats [0.01, 0.12].
- **With two slots R is slightly ahead at every seed** (+0.4, +0.4 and +1.0 points on the test set, but −0.5 [−2.3, 1.3] on validation). A small gain from a single
  carry cannot be excluded.
- **Validation leaves room for a small memory benefit.** There, hiding older slots costs C 3.5 points [1.0, 6.1] and R 1.9 [−0.4, 4.1], and R − C is −0.1 [−2.3, 2.1].
- **The growing sum may hide a benefit.** Only C and R were trained with older slots hidden, on two seeds. A fading carry was not tried there.

## 5. Judgement

| Claim | How sure | Why |
|---|---|---|
| The full carry does not improve Coconut here | Established for this setting | Worse at every seed. Neither interval allows a gain above 0.6 points |
| A single or fading carry does not improve it either | Probable | No gain measured. For these models at most 0.7 points are possible, for new seeds up to 3.8 |
| The growing sum weakens R's later slots | Well supported | Seen in the state, in the replaced slots and during training, and undone by both arms that stop the growth |
| This is why R ends below C | Probable | The gap opens in slots 5 and 6, where R's input has almost stopped moving. There is no such gap between models trained with two slots |
| R's early lead is not extra work | Well supported | Three arms share the function up to slot 2 and only R leads there. A two-slot Coconut catches up |
| The carry does not help when the state is the only link either | Probable | Below C at both seeds, and at most 0.4 points of gain possible for these models. Only two seeds |
| Coconut has no memory problem here | Probable | Hiding older slots costs it about one point on the test set, though 3.5 on validation |
| The same holds for other models, tasks or longer training | Unknown | Not tested |

**What the data support:** "On GPT-2 small and GSM8K, carrying the raw state across six latent slots does not improve Coconut (−1.7 points on the test set, 95% interval
[−2.9, −0.4], three seeds). Halving the carry at every step brings accuracy back to about Coconut's level, not above it (−0.7 [−1.9, 0.4]). The carry does not
help when it is the only link between slots either (−0.9 [−2.3, 0.4], two seeds)."

**What they do not support:** that a residual state never helps latent reasoning, that StepDecay equals Coconut, or that attention explains the failure.

**What could change this judgement**

- **A task with more to remember.** Here every slot can still read the question, and only a few intermediate results have to be passed on. If facts disappear
  before they are asked for, a carry could matter. **Tested since then:** it does if one vector is all that is left of the text, by 15.0 points
  [14.7, 15.3] in delayed recall. It does not while the text can still be read, and a fact that keeps changing is its weak point ([study 2](recall/SUMMARY.md)).
- **A longer schedule.** These models train 5 latent epochs, the original Coconut 22, and C reaches 22.1% here against the 34.1% of the paper.

**What I would do.** Stop varying the carry in this setting: from R to C, every step toward less carry was level or better. Passing C's state on is worth only 2.0 points
over Pause, while written steps score 10 points more. What the later slots compute has more room for improvement than what they remember.

## 6. The brief's four questions

1. **Does StepDecay improve six-slot accuracy against C?** No: −0.7 points [−1.9, 0.4], at the three seeds −1.0, +0.8 and −2.0.
2. **Does it keep R's early answers and improve the late ones?** Only the second part. After two slots it scores 12.3% against R's 16.7. After six it is 1.0 point above R
   [−0.2, 2.1] and corrects 486 answers instead of 263. C corrects 553.
3. **Do First, Direct, Pause or a rule change at fixed weights already give the benefit?** There is no benefit over C to explain. First recovers as much from R as
   StepDecay does. Changing the rule at fixed weights helps no arm.
4. **What contradicts the proposed mechanism?** The first carry is not the source of the early answers, a two-slot Coconut catches up with R, and restored later slots do not lift
   accuracy above C. With older slots hidden, where a carry should matter most, R does not win.

## 7. Setting and files

- **Runs.** GPT-2 small, all 385,620 training rows, 30,130 updates per run after a shared warm-up, seeds 17, 29 and 43. Epochs were chosen on validation, and the test set was
  scored after all runs of a study had finished. The main runs and the pairs with older slots hidden used one RTX 4090 in BF16, the two-slot pairs a Tesla V100S in FP32.
- **Noise.** Training C and R of seed 17 a second time changes 13 to 14% of their verdicts, about as many as changing the rule.
- **Rebuild.** `bash scripts/run_step_decay.sh report` writes every table and figure from saved rows. The rows are now in an archive on both servers, and the weights are deleted, see the
  [README](../README.md).

| Path | Content |
|---|---|
| `gpt2_step_decay/` | main study: [design and predictions](gpt2_step_decay/DESIGN.md), `test/`, `val/` |
| `gpt2_step_decay_native2/` | C and R trained with two slots in every stage |
| `gpt2_state_only/` | C and R with older slots hidden: [design and predictions](gpt2_state_only/DESIGN.md), `test/`, `val/` |
| `<study>/<split>/report.md` | all tables with intervals. Each is also a CSV |
| `<study>/<split>/predictions.jsonl.gz` | every scored answer with arm, seed, rule, slots and intervention |

**The earlier study** was replaced by this one and stays in git: `git show 965f453:results/SUMMARY.md`. Its GPT-2 pair (one seed, validation) pointed the same way, C 23.2 and R
21.8%. Its Qwen2.5-0.5B models ignored their slots, so they could not test the rule: R − C was −0.4 points [−1.4, 0.6].
