# Residual Coconut: results, settings and analysis

Status on 2026-12-26. All approved runs are finished and nothing is running. Numbers come from the files in [`tables/`](tables)
unless a source is named, and [section 9](#9-files) says which file holds what.

## 1. In short

**Question.** At six latent slots, does carrying the raw, unnormalized state from one slot to the next improve Coconut on GSM8K?

**Answer so far: no gain found on GPT-2, the only model here that can test it.**

| Model | Scored on | Coconut (C) | Residual Coconut (R) | R − C, points | Does it use its slots? |
|---|---|---|---|---|---|
| GPT-2 small, 1 seed | validation, 500 questions | 23.2% | 21.8% | −1.4 [−4.8, 2.0] | yes |
| Qwen2.5-0.5B, 3 seeds | test, 1,319 questions | 15.7% | 15.4% | −0.4 [−1.4, 0.6] | no |

- **The Qwen result says nothing about the rule.** Those models answer equally well without slots, or with another question's slots.
  How the slots are linked cannot matter there.
- **On GPT-2 both models need their slots, but use them differently.** C improves with every added pair of slots. R gets most of its
  gain from the first two and little from the other four.
- **Likely reason.** R's state only grows, so each slot reads something close to a running average of everything written so far, and
  that average changes less and less. This fits the slot measurements. It is not proven.
- **Largest gap.** We never trained a GPT-2 model without usable slots. So we can say that the trained models depend on their slots,
  not that latent steps raise accuracy at this training budget.
- **GPT-2 is preliminary.** One seed, validation only. The pair has not been scored on the test set.

## 2. Terms

| Term | Meaning |
|---|---|
| Slot | One latent position between question and answer. The model reads a vector there instead of a token |
| $s_t$, $x_t$, $\Delta_t$ | Raw state before slot $t$; what the slot reads, $x_t=N(s_t)$ with the model's own final normalization $N$; what the layers add to $x_t$ |
| C, Coconut | $s_{t+1}=x_t+\Delta_t$ |
| R, Residual Coconut | $s_{t+1}=s_t+\Delta_t$. The only difference from C |
| M and D | R's carry split in two. M keeps only the length of $s_t$, D only its direction |
| Carry | The vector the update is added to: $x_t$ in C, $s_t$ in R |
| Another question's slots | The slots receive the inputs computed for a different question. If accuracy holds, the slots are not being used |
| EM | Exact match of the numeric answer, in percent. Differences are in percentage points |
| [a, b] | 95% interval from resampling the questions 10,000 times. It does not cover the luck of a training seed |
| Loss, in nats | Summed over the text after the slots, per question. Lower is better |

## 3. Settings

| | GPT-2 pair | Qwen main study | Recipe pilot |
|---|---|---|---|
| Name in the files | `gpt2_main` | `gsm_main` | `stage1_*`, `gpt2_stage1` |
| Model | GPT-2 small, 124.4M weights | Qwen2.5-0.5B base, 494.0M weights | both |
| Purpose | C against R where slots matter | Planned main comparison | Find a recipe that makes slots matter |
| Arms | C, R | C, R, M, D, pause, AGCLR (2.4M extra weights), R with the skip gradient stopped | C |
| Seeds | 17 | 17, 29, 43 | 17 |
| Training rows | 385,620 (all) | 32,768 | 131,072 |
| Starting point | 2 epochs of explicit reasoning, all rows | the same, on the 32,768 rows, per seed | the same, on all rows |
| Latent stages | all four | all four | first only |
| Learning rate | 1e-4, constant | 2e-5, cosine to 0 in each stage | both, see 4.3 |
| Updates per run | 30,130 | 2,560 | 2,048 |
| Training time per run | 3.6 to 3.7 h, two runs side by side | 0.7 h | 0.8 h, GPT-2 0.1 h |
| Scored on | validation, 500 | test, 1,319 | validation, 500 |

Same for every run:

- **Curriculum.** Hide 1 reasoning step behind 2 slots, then 2 behind 4, then 3 behind 6, one epoch each. Then hide all steps behind
  6 slots for two epochs.
- **Training.** Full fine-tuning (no LoRA), AdamW reset at each stage, 5% learning-rate warm-up, weight decay 0.01, batch 64, gradient
  clipping 1.0, FP32 weights with BF16 autocast.
- **Matching.** All arms of a seed start from the same warm-up weights and see the same rows in the same order.
- **Selection.** Validation EM chose between the two epochs of the last stage. It picked the second one in every run.
- **Scoring.** Greedy decoding, up to 32 new tokens (256 where a model writes out reasoning), numeric exact match. Unparsable or cut-off
  answers count as wrong.
- **Data.** Coconut's augmented GSM8K: 385,620 / 500 / 1,319 rows, none dropped, no validation or test question in the training rows.
- **GPT-2 only.** Dropout is off, and the position embedding is kept out of the update, otherwise R would accumulate it.
- **Machine.** One RTX 4090 (48 GB), torch 2.12.1, transformers 4.51.3. 36 runs, 28.4 training hours in total.

An earlier pilot (`gsm_pilot`, Qwen, 4,096 rows, seed 17) gave C 6.8% and R 6.6% on validation. Exact settings of every run are in
[`tables/settings.csv`](tables/settings.csv).

## 4. Core results

### 4.1 C against R on GPT-2 (validation, seed 17)

| | C | R | R − C |
|---|---|---|---|
| **EM, six own slots** | **23.2** | **21.8** | **−1.4 [−4.8, 2.0]** |
| EM, no slots | 6.6 | 8.4 | |
| EM, another question's slots | 2.0 | 1.2 | |
| EM, slot 1's input in all six slots | 10.4 | 12.6 | |
| EM, slot 2's input repeated in slots 3 to 6 | 7.0 | 18.4 | |
| Points gained from slots 3 to 6 (six slots minus two) | +13.2 [9.6, 17.0] | +3.2 [0.6, 5.8] | −10.0 [−14.4, −5.8] |
| Loss with own slots | 3.72 | 3.89 | +0.18 [0.01, 0.35] |
| Loss added by another question's slots | +3.07 | +2.63 | −0.43 [−0.72, −0.15] |

Only the first row is the planned endpoint. R wins 33 questions and loses 40. The model that writes its reasoning out, from which both
start, scores 29.8%.

Same weights, run with each of the four rules at test time (EM):

| Trained as | C rule | R rule | M rule | D rule |
|---|---|---|---|---|
| C | 23.2 | 11.8 | 6.0 | 24.4 |
| R | 20.4 | 21.8 | 10.4 | 17.2 |

Switching a trained C model to R's rule halves its accuracy, so R's 21.8% needs weights that were trained with the rule.

### 4.2 Qwen main study (test, three seeds)

| Arm | EM | Seeds 17 / 29 / 43 | Against C | EM without slots |
|---|---|---|---|---|
| Explicit reasoning | 45.97 | 46.8 / 45.7 / 45.4 | +30.2 [27.8, 32.7] | |
| **C** | **15.74** | 15.9 / 15.2 / 16.1 | | 15.85 |
| **R** | **15.37** | 15.3 / 16.1 / 14.6 | **−0.38 [−1.36, 0.58]** | 15.92 |
| Pause (one learned vector in every slot) | 15.42 | 15.9 / 15.7 / 14.6 | −0.33 [−1.4, 0.7] | 15.39 |
| AGCLR (closest published method, adapted) | 15.67 | 16.6 / 15.2 / 15.2 | −0.08 [−1.1, 0.9] | 15.82 |
| M | 15.90 | 16.2 / 15.7 / 15.8 | +0.15 [−0.8, 1.1] | 15.77 |
| D | 14.89 | 15.2 / 14.4 / 15.1 | −0.86 [−1.8, 0.1] | 14.78 |
| R, skip gradient stopped | 16.22 | 16.9 / 16.2 / 15.5 | +0.48 [−0.5, 1.5] | 16.12 |

- No latent arm differs clearly from C. Removing the slots costs no arm more than 0.13 points, and R even scores 0.56 points higher
  without them [0.13, 0.99].
- With another question's slots, C scores 15.74 and R 15.49. Only 5.9% and 7.4% of their answers change at all.
- C and R at the same seed disagree on 9.0 to 10.5% of the questions. Two seeds of C disagree on 10.1 to 12.1%.
- C and R cost the same: 206 ms per question one at a time and 9.3 to 9.4 ms in batches of 32, against 837 and 54 ms for explicit reasoning
  (from `gsm_main/test/main.csv`). The GPT-2 pair was not timed.

### 4.3 Recipe pilot: can the slots be made to matter? (validation, C, first stage only)

| Model | Slot input | Learning rate | EM | Loss added by another question's slots |
|---|---|---|---|---|
| Qwen | $N(s)$ | 2e-5, cosine | 48.4 | +0.02 [−0.06, 0.10] |
| Qwen | rescaled to token size | 2e-5, cosine | 48.6 | −0.02 [−0.03, 0.00] |
| Qwen | $N(s)$ | 1e-4, constant | 25.4 | 0.00 [−0.01, 0.01] |
| Qwen | rescaled to token size | 1e-4, constant | 28.0 | 0.00 [−0.02, 0.01] |
| GPT-2 | $N(s)$ | 1e-4, constant | 23.2 | **+1.77 [1.51, 2.04]** |

After this stage the models still write out all but one reasoning step, so these EM values do not compare with 4.1 and 4.2. Before the
pilot I had set 1 nat as the minimum for calling the slots used.

### 4.4 Check against a published model

A public reproduction of GPT-2 Coconut (`darpanaswal/coconut-gpt2-gsm`) scores 35.4% in our evaluator, 6.4% without slots and 2.6% with
another question's slots. So the evaluation code can detect slot use, and our 23.2% is well below what that model reaches.

## 5. Analysis

### 5.1 Why the Qwen study cannot test the rule

- **The answers do not depend on what the slots hold.** Swapping the slots costs C 0.00 points [−0.18, 0.18] and R −0.13 [−0.45, 0.18].
- **It is not a bug in the shared code.** The same code, rows and learning rate produce slot use on GPT-2 but not on Qwen.
- **C already keeps most of its state on Qwen.** Its update is only 0.45 to 0.28 times the size of what it is added to. On GPT-2 it is
  11 to 17 times as large. So the two rules differ far less on Qwen to begin with.
- **Other work points the same way.** The official code on Qwen2.5-0.5B-Instruct gives 28.2%, against 27.3% for a model trained without any
  reasoning ([Table 8](https://arxiv.org/pdf/2610.06666)).

Why Qwen learns to ignore its slots is still open.

![Loss added by another question's slots during training](figures/slot_use_in_training.png)

Left: on the same rows, GPT-2 comes to rely on its slots within the first stage and Qwen never does. Right: the reliance grows through the
curriculum in both GPT-2 arms.

### 5.2 What R does differently on GPT-2

![Accuracy by slots used and by slot replaced](figures/slots_gpt2.png)

EM when the answer is requested after fewer slots:

| Questions | Arm | 0 slots | 1 | 2 | 4 | 6 |
|---|---|---|---|---|---|---|
| 2 steps (155) | C | 8.4 | 11.6 | 17.4 | 41.3 | 41.3 |
| | R | 15.5 | 19.4 | 35.5 | 40.0 | 41.3 |
| 3 steps (140) | C | 7.9 | 8.6 | 6.4 | 14.3 | 23.6 |
| | R | 6.4 | 7.9 | 12.1 | 15.0 | 15.7 |
| All (500) | C | 6.6 | 8.0 | 10.0 | 19.8 | 23.2 |
| | R | 8.4 | 10.8 | 18.6 | 21.0 | 21.8 |

- **C needs two slots per reasoning step, as the curriculum teaches.** Two-step questions peak at four slots, three-step questions at six.
- **C writes something new in slots 2, 4 and 6.** Another question's input in just one of them costs 7.8, 15.6 and 7.0 points. In slot 1, 3
  or 5 it costs at most 1 point.
- **R does two-step questions with two slots, then gains little.** On three-step questions, slots 3 to 6 give C +17.1 points
  [10.0, 24.3] and R +3.6 [−2.1, 9.3].
- **This is where R falls behind.** On three-step questions R − C is −7.9 [−14.3, −1.4]. In the other step groups it is between 0.0 and
  +3.7, and each interval includes zero. I looked at five groups after seeing the data, so treat this as a lead, not a finding.

### 5.3 Likely reason: R reads a running average

![State size, relative update and turn of the input, by slot](figures/state_by_slot.png)

- **From the equations.** $N$ removes overall length. Reading $s_t$ is then the same as reading the average of $s_1$ and all updates so far, and
  a new update weighs about $1/t$ in it, unless the model learns to write larger ones.
- **Measured on GPT-2.** R does not write larger ones: update size stays at 21 to 22 while the state grows from 18 to 119. An update is 1.25
  times the state at slot 1 and 0.22 times at slot 5. It also points mostly along the state (cosine 0.83 at slot 1, 0.96 at slot 5).
- **Effect on the input.** From one slot to the next, C's input turns by 32 to 38°. R's turns by 31° at first and by 6° between slots 5 and 6.
- **So C nearly overwrites and R nearly averages.** That would explain why R stores a first partial result well and later ones poorly.

### 5.4 What speaks against this reading

1. **The overall scores do not differ clearly.** Using the late slots less has not been shown to cost accuracy over all questions.
2. **More movement does not mean more correct answers within R.** Across 256 questions, the turn of the later inputs has a rank correlation of
   −0.03 with correctness, given the number of steps. It is +0.22 with how much slots 3 to 6 help (turn columns in `questions_gpt2_val.csv`).
3. **R does read its later slots.** Another question's input in one of slots 3 to 6 costs R 2.4 to 3.8 points, and in all four at once it
   drops R from 21.6% to 8.0% (`slot_tests.csv`). Their own content mostly repeats slot 2, but it is not ignored.
4. **Repeating slot 2 is a milder change for R by construction,** because its later inputs already resemble slot 2. Answering after fewer slots
   does not have this problem, but C was only trained to finish with six. The two tests agree, and neither is clean.
5. **R may simply need longer.** Its EM rose by 4.4 points [1.2, 7.6] in the last epoch, C's by 0.6 [−2.6, 3.8]. But R's validation loss got worse
   in that epoch (1.242 to 1.267 per token) while C's improved (1.242 to 1.208), so the evidence is mixed.

## 6. Verdict

- **Efficacy (measured).** No gain from R at six slots on GPT-2: −1.4 points [−4.8, 2.0]. One seed cannot exclude a gain of up to about 2 points or
  a loss of up to about 5. On Qwen the rule was not tested, because the slots are unused.
- **Simplest supported mechanism (derived, and consistent with measurements).** R turns the slot input into a running average. The model can
  still store a first partial result, but later updates barely move the input.
- **Strongest counterevidence (measured).** R and C do not differ clearly overall, and within R, questions whose inputs move more are not answered better.
- **Next decisive experiment (not run).** On GPT-2, train two more arms side by side from the same warm-up: a pause control, and R with a fading
  carry, $s_{t+1}=0.5\,s_t+\Delta_t$. If pause also reaches about 23%, latent steps add nothing measurable at this budget, and
  the pair must be trained longer before comparing rules. If the fading carry restores the gain from slots 3 to 6, the shrinking update is the cause.

## 7. Limits

- GPT-2 has one training seed. On Qwen, R − C varied between seeds with a standard deviation of 1.2 points.
- The same 500 validation questions chose the epoch and gave the GPT-2 scores, so both are slightly optimistic.
- We train 5 latent epochs. The official GPT-2 configuration (`args/gsm_coconut.yaml`) trains 22, of which 13 hide all steps.
- The comparison of C and R is matched, but the recipe was published for C. R might need a different one.
- The [Coconut paper](https://arxiv.org/html/2412.06769v4) reports 34.1% for Coconut on the test set. With the same curriculum but no slots it
  reports 21.6%, and with pause tokens in the slots 24.1%. Our C is at the level of those two. Split and budget differ, so this is
  context, not a comparison.
- Everything except the two R − C rows in section 1 is exploratory.

## 8. Not run, and options

From the brief, not run: ProsQA, Qwen2.5-1.5B, training with 12 slots, the arm without slots, a retrained fixed-length carry, SIM-CoT, and the
Qwen latent stages on all rows. 1.5B and ProsQA are on hold until slots are shown to matter there.

| Option on GPT-2 | What it would settle | GPU time |
|---|---|---|
| **Pause control and fading carry, side by side (my suggestion)** | Whether slots pay off at all, and why R's later slots add little | about 3.7 h |
| Longer last stage for C and R | Whether R catches up | about 0.8 h per extra epoch, both arms |
| Seeds 29 and 43 for C and R | Whether −1.4 holds | about 4.2 h per seed |
| Test set, after the seeds | A final number, with an estimated interval of ±1.2 points | minutes |

None of these is approved or started. The fading carry and the longer stage each need a small code change.

## 9. Files

### Tables

All are plain CSV. `study` is the name from section 3, and arms are `coconut` (C), `residual` (R), `magnitude` (M), `direction` (D), `pause`, `agclr`,
`residual_stopgrad` and `warmup` (explicit reasoning).

| File in `tables/` | One row per | Use it for |
|---|---|---|
| `accuracy.csv` | run and test condition | Every EM and answer loss. `condition` is explained in `meaning` |
| `contrasts.csv` | paired difference | Every difference with interval, per-seed values, wins and losses. `kind` marks the planned endpoint as `primary` |
| `by_steps.csv` | arm and number of reasoning steps | EM by question difficulty and slots used |
| `questions_gpt2_val.csv` | validation question | Question, reference steps, answers of CoT, C and R, right or wrong in each slot test |
| `questions_qwen_test.csv` | test question | The same for Qwen, all arms and seeds |
| `slot_tests.csv` | replaced slot pattern | Which slots matter, for our pair and the published model. Up to 0.4 points off `accuracy.csv` from different batching |
| `slot_loss.csv` | arm and measure | What the slots are worth, in nats |
| `slot_geometry.csv` | arm and slot | Medians and quartiles of state size, update size, turn. Slots 7 to 12 are beyond training (`trained_range` is False) |
| `slot_use_in_training.csv` | probe during training | When slot use appears |
| `validation_by_stage.csv` | epoch | Validation loss and EM through the curriculum |
| `training_log.csv` | 20 updates | Loss and gradient norm |
| `runs.csv` | trained model | Updates, hours, memory, selected epoch, whether the weights are still on the server |
| `settings.csv` | setting | Exact settings, one column per study |

### Reports and raw data

- `<study>/<split>/report.md` is the generated report of one study. The Qwen one also has the one-transition and gradient tests.
- `<study>/<split>/predictions.jsonl.gz` has every prediction with question id and seed.
- `raw_outputs.tar.gz` (16 MB) has all logs, predictions and diagnostics of the 36 runs, without weights.

To rebuild all tables and figures (about 20 seconds, no GPU):

```bash
tar xzf results/raw_outputs.tar.gz -C workspace   # only if workspace/runs is empty
.venv/bin/python results/build_tables.py
```

### Questions worth checking yourself

1. **Is the three-step gap real?** Filter `questions_gpt2_val.csv` on `gold_steps` = 3 and read the 16 questions only C solves and the 5 only R solves.
2. **Would R catch up?** Compare loss and EM in `validation_by_stage.csv`, and the `by epoch` rows in `contrasts.csv`. They disagree for R.
3. **What do R's later slots hold?** In `slot_tests.csv`, compare `hold_t`, `swap_after_t` and `only_t` between C, R and the published model.
4. **Is Qwen indifferent to its slots on every kind of question?** In `questions_qwen_test.csv`, compare `C s17 correct` with `C no slots s17 correct`.
