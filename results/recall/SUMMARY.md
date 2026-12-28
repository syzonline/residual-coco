# Where the residual helps Coconut

Study 02, restricted recall. Status on 2026-12-28. All models are GPT-2 small, and the main comparisons have three seeds. The test sets were opened after the last training run.
Questions, predictions and every change of the recipe are in [DESIGN.md](DESIGN.md). Study 01, on GSM8K, is in [../SUMMARY.md](../SUMMARY.md).

## In short

**The residual helps when the slots cannot look up again what they have to remember.** Here one vector is all that is left of a document when the question arrives. After six slots
Residual Coconut (R) beats Coconut (C) in all three tasks and at every seed:

| Test set, six slots | C | R | R − C, points | Per seed |
|---|---|---|---|---|
| **Delayed recall:** one of 2 to 16 stored facts, % right | 58.1 | 73.1 | **+15.0** [14.7, 15.3] | +15.5 / +14.3 / +15.2 |
| **Edit:** one fact changed, another one kept, both right, % | 41.3 | 60.5 | **+19.2** [18.3, 20.0] | +17.8 / +19.9 / +19.8 |
| **Short SQuAD:** a question about one sentence, exact match, % | 12.9 | 19.0 | **+6.1** [5.4, 6.9] | +6.4 / +6.0 / +6.0 |

1. **Why.** C writes its whole memory anew at every slot and loses a part of it each time. R adds to the old state, so what is stored stays in it.
2. **It is more than a copy.** Identity never changes its state. It keeps facts best, but takes in 0% of the changes. R takes in 96%.
3. **More slots do not help a single vector.** Every rule is best with one slot. R only loses less on the way to six.
4. **While the text can still be read, there is no gain.** R − C is then −0.6 points [−1.5, 0.3] in the edit task, 0.0 [−0.7, 0.7] on SQuAD (one seed each) and
   +0.1 [0.1, 0.2] in delayed recall, where every arm is close to 100%.

## 1. Setting

A document is read once and leaves a state $s_1$. Each *slot* reads the normalized state $x_t$ and computes an update $\Delta_t$. The arms differ only in what the next slot gets:

| Arm | Next state | In words |
|---|---|---|
| C, Coconut | $x_t+p_t+\Delta_t$ | the output of the slot ($p_t$ is the position vector) |
| R, Residual Coconut | $s_t+\Delta_t$ | the old state plus the update |
| StepDecay | between C and R | the carried part is halved at every step: 1, 0.5, 0.25, … |
| First | as R once, then as C | the old state is carried over the first step only |
| Identity | $s_t$ | nothing changes. The same model as one memory vector without further slots |

**Access.** In the main condition, `state`, every slot starts with an empty cache. The last state is the only thing the reader gets: 768 numbers and no text.

| Task | What is stored | What is asked at the end |
|---|---|---|
| Delayed recall | 1 to 32 random key-value pairs. The main score is the mean over 2, 4, 8 and 16 | the value of one key |
| Edit | 4, 8 or 16 pairs. A new value for one key arrives at the third of five transitions | the changed fact and an unchanged one |
| Short SQuAD | the sentence that contains the answer | the SQuAD question |

**Training.** GPT-2 small is fine-tuned in full for three epochs, with the same batches for every arm of a seed. The two synthetic tasks start from a warm-up that all arms share, because
without any warm-up every one-vector arm stays at chance. This and every other change was decided on validation data.

## 2. Results

![Delayed recall by slots, both facts after an edit, SQuAD by slots, likeness of the stored content to slot 1](overview.png)

### One vector is all that is left

| Arm | Delayed recall after 1 / 2 / 4 / 6 slots | Edit: both right | kept | changed | old value | SQuAD after 1 / 6 slots |
|---|---|---|---|---|---|---|
| C, Coconut | 76.8 / 73.9 / 66.8 / 58.1 | 41.3 | 44.0 | 95.2 | 2.4 | 20.9 / 12.9 |
| First | 76.9 / 75.3 / 66.5 / 56.9 | 43.9 | 47.2 | 94.3 | 2.8 | – |
| StepDecay | 77.7 / 76.2 / 71.2 / 62.1 | 49.2 | 51.4 | 96.2 | 2.0 | 20.8 / 14.4 |
| **R, Residual Coconut** | 78.7 / 77.6 / 75.3 / 73.1 | 60.5 | 62.9 | 96.3 | 2.4 | 21.9 / 19.0 |
| Identity | 79.9 at any number | 0.0 | 73.7 | 0.0 | 73.7 | 22.7 |

Percent right on the test sets. *Kept* and *changed* are the two questions of the edit task. *Old value* counts changed facts that are answered as before. First has one seed.

Brackets are 95% intervals from resampling the test documents, for SQuAD whole articles. They hold for these trained models. The luck of a training run shows in the values per seed.

- **The gap opens on the way.** With one slot R − C is only +2.0 points in delayed recall. From one to six slots R loses 13.0 points less than C [12.7, 13.4].
- **It depends on the load.** With two facts C is right in 95% and R in 98%, with eight in 42 and 69%, with 32 in 7 and 13%.
- **It goes on beyond the trained number of slots.** At twelve slots, which no model has seen, C falls to 23% and R to 68%.
- **R keeps more and updates as well.** It keeps 18.9 points more of the other facts than C [18.1, 19.7] and takes in 1.1 points more of the changes [0.7, 1.5]. The old value comes back equally often (−0.1 [−0.4, 0.3]).
- **The time of the change does not matter.** With the change at the first, third or fifth transition R has both facts right in 61 / 60 / 60%, C in 40 / 41 / 43%.
- **StepDecay lies in between.** It gains +4.0 [3.7, 4.3], +7.9 [7.1, 8.6] and +1.5 [1.2, 1.9] points over C in the three tasks. R is another 11.0, 11.3 and 4.6 points better.
  A single carry (First, seed 17) gives almost nothing: +0.2 [−0.3, 0.7] points in delayed recall and +1.7 [0.5, 2.9] in the edit task.
- **One vector holds little text.** With the sentence in view the same GPT-2 answers 71.9% on SQuAD, and 2.6% without any text.
- **With more text to store the gain stays.** If two other sentences of the same article have to be stored as well (seed 17), C answers 5.9% and R 8.9%, a gain of 2.9 points [2.4, 3.4]. With all three sentences in view it is 67.9%.
- **SQuAD answers follow the sentence, R's more often.** For 3,256 questions there is a second version of the sentence with another answer. Both versions are answered right by C in 0.9%, by R in 3.0%
  (+2.0 points [1.6, 2.4]). The old answer under the new sentence is rare: 1.8 and 1.6%.

### The gain depends on what the reader can still see

| The reader gets | Size | Task | C | R | R − C, points | Seeds |
|---|---|---|---|---|---|---|
| The last state (`state`) | 768 numbers | Delayed recall | 58.1 | 73.1 | +15.0 [14.7, 15.3] | 3 |
|  |  | Edit, both right | 41.3 | 60.5 | +19.2 [18.3, 20.0] | 3 |
|  |  | Short SQuAD | 12.9 | 19.0 | +6.1 [5.4, 6.9] | 3 |
| Keys and values of the six slots (`slot_kv`) | 110,592 numbers | Delayed recall | 82.8 | 81.5 | −1.3 [−1.6, −1.0] | 3 |
| Everything, as in Coconut (`full`) | text and slots | Delayed recall | 99.2 | 99.4 | +0.1 [0.1, 0.2] | 3 |
|  |  | Edit, both right | 93.0 | 92.4 | −0.6 [−1.5, 0.3] | 1 |
|  |  | Short SQuAD | 71.3 | 71.3 | 0.0 [−0.7, 0.7] | 1 |

- **With the text in reach, the slots are not needed.** Without any slot the same GPT-2 is at least as good: 99.5% in delayed recall, 95.3% in the edit task and 72.2% on SQuAD (seed 17 in the last two).
  And if the finished models lose the text and keep only their slots, C answers 9.3% and R 6.3% in delayed recall, and 0.1 and 0.0% on SQuAD.
- **With the keys and values of all six slots R has no advantage either.** It is even a little behind, but the seeds differ (−0.1 / −1.8 / −1.9). The feedback itself is not needed there: with a learned input for every slot
  that knows nothing of the text (Gist), the model is as good as C, 82.6 against 81.5% at seed 17. With the same input in every slot (Pause) it reaches 75.0%.
- **More room helps, more steps do not.** Six slots with their keys and values hold more than one: C goes from 79.6 to 82.8% there, and six memory vectors (RMT) reach 84.5 against 79.4% with one. In a single vector every further
  slot costs something.

## 3. Why R wins here

These checks change the finished models at test time, without any new training.

|  | % right on the test sets | C | StepDecay | R |
|---|---|---|---|---|
| 1 | Delayed recall, six slots, as trained | 58.2 | 62.3 | 72.7 |
| 2 | The same weights run with R's rule | 70.9 | 72.1 | – |
| 3 | The same weights run with C's rule | – | 53.7 | 26.1 |
| 4 | The part that is passed on, replaced by an average | 56.1 | 25.3 | 0.5 |
| 5 | The update of every slot, replaced by an average | 0.6 | 0.4 | 9.3 |
| 6 | SQuAD, six slots, as trained | 12.9 | 14.4 | 19.0 |
| 7 | The same weights run with R's rule | 17.6 | 18.2 | – |
| 8 | Edit, both facts right, as trained | 41.3 | 49.2 | 60.5 |
| 9 | Updates of the four quiet steps, replaced by an average | 0.0 | 0.0 | 59.6 |
| 10 | Update of the event, replaced by an average | 0.0 | 0.1 | 0.0 |
| 11 | … and the changed fact answered with its old value | 0.4 | 42.7 | 69.6 |
| 12 | Likeness of the stored content after six slots to that after one, cosine (recall / edit) | 0.50 / 0.49 | 0.54 / 0.52 | 0.68 / 0.78 |

Rows 1 to 5 use one question per document, so row 1 differs slightly from the table above. An average is taken over the documents of a batch, so it says nothing about a single one.

- **In C the next state is all update.** The input it passes on is small, 2.5 against 34 for the update, and averaging it out costs little (row 4). So everything that is stored goes
  through the network at every slot, five times in all, and each pass loses some.
- **R adds up.** It passes on the whole old state. Its updates point the same way (cosine 0.91 to 0.95 from the second slot on): the network writes the same content again, on top of a sum that has grown from 21 to 111.
  One poor rewrite has little weight in it. The updates are still needed (row 5): if every memory gets the same average update, the state grows and the facts in it do not.
- **The rule itself makes most of the difference.** C's finished weights run with R's rule score 70.9 instead of 58.2% (rows 1 and 2). That closes most of the gap in delayed recall and on SQuAD (rows 6 and 7), although these weights never saw that rule.
- **In the edit task R has learned to wait.** Its updates at the four steps without news can be replaced by an average at almost no cost (row 9). Only the update at the event matters. Without it the
  old value comes back (rows 10 and 11). C cannot wait: each of its updates is the next memory.
- **What is stored moves less in R** (row 12). In C half of the likeness is gone after six slots.
- **R is also easier to train.** In a warm-up of its own, with 1, 2, 4 and 6 slots from the start, C never learns to store two records with two possible keys: not in 6,000 updates at seed 17 and not in 2,000
  at seeds 29 and 43. R does so after 450 to 600 updates and reaches the full pool of 4,096 keys after 750 to 850.

## 4. Other explanations

| Explanation | Check | Verdict |
|---|---|---|
| R only copies the first state | Identity does that and takes in no change. R takes in 96% and keeps 63% of the other facts | Excluded for the edit task. In delayed recall and on SQuAD a copy would do, and Identity is better than R there |
| R stores more at the start | With one slot R is ahead by 2.0 points, with six by 15.0 | A small part of the gap |
| C needs more training | Nine epochs instead of three, seed 17: C 61.6, R 73.2%, R − C +11.6 [11.1, 12.1] | A part of the gap at most. With three epochs it is +15.5 at this seed |
| The shared warm-up favours R | It does: before the transitions are trained, its weights score 2% with C's rule and 34 to 41% with R's (validation). With a warm-up of their own, seed 17: C 22.9, R 72.3%, R − C +49.4 [49.0, 49.8]. SQuAD uses no warm-up and shows the same sign | Not the cause. The shared warm-up even helps C, which does not learn the task without it (section 3) |
| Training with 1, 2, 4 and 6 slots at once harms C | Six slots in every batch, seed 17: R − C +15.7 [15.2, 16.2]. Two slots in every batch: +3.7 [3.2, 4.1] | Excluded |
| The answers do not come from the memory | With the memory of another document C and R answer 0.4 and 0.4%, without any document 0.4% | Excluded |
| R needs a hint about the question | There is none in these tasks. Only if the key is named before the document are C and R equal, with 100 and 100% | Excluded |
| A programming error | All arms share one code path. A second implementation of the write and read steps gives the same answers to 98.6 to 100% of the test questions | Unlikely |
| Chance | Same sign at all three seeds in all three tasks, and the intervals are far from zero | Very unlikely |

## 5. What speaks against this account

- **R does not make the slots useful.** One slot, or Identity, is better than R at six slots in delayed recall (79.9 against 73.1%) and on SQuAD (22.7 against 19.0%). R limits a damage that the extra slots cause.
- **Only the edit task needs a transition at all.** The case for R as more than a copy rests on it, with one change per document.
- **C could learn the same function.** Nothing in its form forbids a transition that keeps everything. The comparison shows what the two rules learn within this budget, not what they can do at best.
- **One concern from study 01 did not come true.** There R's growing state weakened its later updates. It grows in delayed recall as well, from 21 to 136 over six slots. But in the edit task R has learned to keep it in check
  (30 to 35), and a late change is no harder for it than an early one.

## 6. The predictions

They were written down before the first run ([DESIGN.md](DESIGN.md)). A prediction counts as supported if the interval excludes zero and every seed has the same sign.

| # | Prediction | Result | Verdict |
|---|---|---|---|
| 1 | R is better in delayed recall at six slots | +15.0 [14.7, 15.3] | Supported |
| 2a | R keeps more facts when another one changes | +18.9 [18.1, 19.7] | Supported |
| 2b | R also returns the old value more often | −0.1 [−0.4, 0.3] | Not supported, there is no difference |
| 3 | The same sign on Short SQuAD, but smaller | +6.1 [5.4, 6.9] | Supported |
| 4 | No gain with full access | +0.1 [0.1, 0.2] | Supported. Here every arm is close to 100%, but the edit task and SQuAD are not, and show no gain either |

## 7. Judgement

| The reader gets | Claim | How sure | Why |
|---|---|---|---|
| One vector | R loses less than C over six slots | Established for this setting | Three tasks, three seeds each, the same sign everywhere, and none of the controls removes it |
| One vector | R can take in a change as well as C | Established for one change per document | R − C is +1.1 points [0.7, 1.5] on the changed fact |
| One vector | The carry is the reason | Well supported | The rule alone moves finished models most of the way (section 3) |
| One vector | More slots improve the memory | Not supported | One slot is best for every rule |
| Keys and values of six slots | R is better than C | Not supported | R − C is −1.3 points [−1.6, −1.0] in delayed recall |
| Everything, as in the original Coconut | R is better than C | Not supported | No gain in any of the three tasks (one seed in two of them), and none on GSM8K in study 01 |
| Everything, as in the original Coconut | The readable text is the reason | Well supported in these tasks, probable for GSM8K | A model without slots is as good, and the gain appears once the text is gone. On GSM8K every slot could read the question, even with older slots hidden |
| Any of these | The same holds for larger models, longer texts or several changes | Unknown | Not tested |

**What the data support:** "If a document is reduced to one vector and the question comes later, carrying the raw state across six latent slots preserves more of it than Coconut's own feedback: +15.0 points [14.7, 15.3] in
delayed recall, +19.2 [18.3, 20.0] when one fact changes on the way, +6.1 [5.4, 6.9] on Short SQuAD (GPT-2 small, three seeds)."

**What they do not support:** that Residual Coconut is a better Coconut, that latent slots help a model remember, or that R would win against a memory with more room.

## 8. What is open

**The main limitation: only one change per document.** Four of the five transitions have nothing to do, and there R only has to leave its state alone. Nothing here shows whether it can keep and write
at every step.

**The next experiment: several changes in a row.** The edit task with 1, 2, 3 or 5 changes, one per transition, always with six slots. Arms C, R and StepDecay, three seeds, scored by the number of
changes and by the place of the changed fact. If R's lead shrinks to nothing as the number grows, the carry only protects quiet steps, and a rule that forgets could win. If the lead stays, R is a memory
update in its own right. The model code already takes one event per transition. Only a new episode type is missing.

## 9. Runs, costs and files

| Study | Access | Arms | Seeds | Runs |
|---|---|---|---|---|
| Delayed recall | `state` | C, R, StepDecay, Identity | 17, 29, 43 | 12 |
|  | `state` | First | 17 | 1 |
|  | `full` | Direct, Question only, C, R | 17, 29, 43 | 12 |
|  | `full` | StepDecay, Pause | 17 | 2 |
|  | `slot_kv` | C, R | 17, 29, 43 | 6 |
|  | `slot_kv` | StepDecay, Pause, Gist | 17 | 3 |
|  | `vectors` | RMT | 17 | 1 |
| … two slots in every batch | `state` | C, R | 17 | 2 |
| … six slots in every batch | `state` | C, R, StepDecay | 17 | 3 |
| … nine epochs | `state` | C, R | 17 | 2 |
| … own warm-ups | `state` | C, R | 17 | 2 |
| … pilot without a warm-up | `state` | C, R, StepDecay | 17 | 3 |
|  | `full` | Direct | 17 | 1 |
| Edit | `state` | C, R, StepDecay, Identity | 17, 29, 43 | 12 |
|  | `state` | First | 17 | 1 |
|  | `full` | Direct, Question only | 17, 29, 43 | 6 |
|  | `full` | C, R | 17 | 2 |
| Short SQuAD | `state` | C, R, StepDecay, Identity | 17, 29, 43 | 12 |
|  | `full` | Direct, Question only | 17, 29, 43 | 6 |
|  | `full` | C, R | 17 | 2 |
| … with two distractor sentences | `state` | C, R | 17 | 2 |
|  | `full` | Direct | 17 | 1 |
| **All** |  |  |  | **94** |

Not counted: the three shared warm-ups, the two separate ones of seed 17 and their four shortened repeats.

- **Code and commands.** The branch `experiment/restricted-recall` starts from `81b95fe`, a descendant of the brief's `965f453`. All commands are in the
  [README](../../README.md#study-2-restricted-recall). The runs were started from several commits, between which the training code changed only in its memory use, not in what a run learns.
- **Data.** Training: 100,000 documents for each synthetic task, 70,178 SQuAD questions. Test: 12,000 documents for delayed recall, 6,000 for the edits, 10,561 SQuAD questions from 48 articles and
  3,256 question pairs from 44 others. No test document and no test article occurs in training.
- **Model.** 124.4 million trained weights, the same for every rule. Gist and RMT have 4,608 and 3,840 more for their write positions.
- **GPUs.** Delayed recall and the edits of seeds 17 and 29 ran on an RTX 4090 in BF16, SQuAD and the edits of seed 43 on a Tesla V100S in FP32. Two arms that are compared were always trained on the same GPU.
- **Interrupted runs.** 22 starts ended early because too many runs shared the memory of one GPU. All were started again from the beginning, and the training log of every finished run goes from the
  first to the last update without a gap or a repeat. The warm-up of seed 29 was started twice by mistake. The second copy was stopped, but it had overwritten the log of updates 500 to 900. The weights come from the first copy, which ran through.
- **Checks.** The 142 tests pass. Two separate scripts, not kept in the repository, recounted 2,732 values of the validation and test tables from the saved answers and found no difference.
  `scripts/check_recall.py` writes and reads the one-vector memory a second time without the main model code. It gives the same test answers in 100% of the cases in FP32 and in 98.6 to 99.7% in BF16, where rounding differs.

| Task | Access, arm | Memory, numbers / KB | Passes to write | Write, ms | Read, ms | Per question, if four share a memory, ms | Training, h | Peak, GB |
|---|---|---|---|---|---|---|---|---|
| Delayed recall, 16 pairs (68 tokens) | `state`, C | 768 / 3 | 6 | 30.2 | 5.9 | 1.5 | 0.8 | 9.4 |
|  | `state`, Identity | 768 / 3 | 1 | 6.0 | 6.3 | 1.6 | 0.5 | 9.2 |
|  | `full`, Direct | 1,253,376 / 2,507 | 1 | 5.7 | 6.7 | 1.7 | 0.4 | 10.2 |
|  | `full`, C | 1,363,968 / 2,728 | 7 | 39.7 | 7.0 | 1.8 | 0.7 | 12.9 |
|  | `slot_kv`, C | 110,592 / 221 | 7 | 36.7 | 6.4 | 1.7 | 0.8 | 11.3 |
|  | `slot_kv`, Gist | 110,592 / 221 | 7 | 36.3 | 6.4 | 1.7 | 0.8 | 10.6 |
|  | six vectors, RMT | 4,608 / 18 | 2 | 11.7 | 5.9 | 1.5 | 0.5 | 10.5 |
| Short SQuAD (31 tokens) | `state`, C | 768 / 3 | 6 | 40.9 | 7.3 | 1.8 | 1.0 | 8.7 |
|  | `state`, Identity | 768 / 3 | 1 | 7.2 | 7.2 | 1.8 | 0.7 | 8.6 |
|  | `full`, Direct | 571,392 / 2,286 | 1 | 6.9 | 8.0 | 2.1 | 0.8 | 13.3 |
|  | `full`, C | 681,984 / 2,728 | 7 | 50.7 | 8.5 | 2.2 | 1.0 | 13.1 |

Time is the median over single documents at six slots, on a GPU without other work. *Memory* is what the reader gets. Keys and values are stored in BF16 on the RTX 4090 and in FP32 on the V100S, single vectors in FP32.
R, StepDecay and First cost the same as C, because the rule is one addition. In training every forward pass has one backward pass. The runs add up to 44 hours on the RTX 4090 and 25 hours on the V100S, with 2 to 5 of them side by side.

**Not done.**

- Of the brief's list: the edit task under `slot_kv`, and with StepDecay under `full`. SQuAD under `slot_kv`. StepDecay, Identity and Question only with the distractor sentences. Whole SQuAD paragraphs.
- More seeds for First, Pause, Gist, RMT, for the training controls and for the edits and SQuAD under `full`. These have seed 17 only.
- The optional extensions bAbI QA1, CICM and MQAR. GradMem itself was not run. `recall/export_gradmem.py` writes our data in its format and gives the command.

**Published, not measured here.** On Short SQuAD the GradMem paper reports 64.2% exact match for GPT-2 with the sentence in view. With 32 memory vectors it reports 42.6% for RMT and 54.9% for GradMem
([Table 2](https://arxiv.org/html/2603.13875v1)). Its code accepts only the first reference answer. Counted that way, our GPT-2 with the sentence in view reaches 60.0%, and 71.9% with every reference answer, as in the tables here.
Our memory is one vector and the training differs, so the published memory scores are context, not baselines.

| File | Content |
|---|---|
| [DESIGN.md](DESIGN.md) | predictions, access conditions, data, and every change with its reason |
| `<study>/<split>/report.md` | all tables with intervals, each also as CSV, and a figure |
| `<study>/<split>/predictions.csv.gz` | every scored answer |
| `static/<split>/parts.csv`, `part_sizes.csv` | what a slot passes on and what it adds (section 3, rows 4 and 5) |
