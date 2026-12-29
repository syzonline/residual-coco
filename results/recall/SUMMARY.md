# Where the residual helps Coconut

Study 02, restricted recall. Status on 2026-12-28. All models are GPT-2 small, and the main comparisons have three seeds. Each test set was opened after the last training run of its task.
Questions, predictions and every change of the recipe are in [DESIGN.md](DESIGN.md). Study 01, on GSM8K, is in [../SUMMARY.md](../SUMMARY.md).

## In short

**The residual helps when the slots cannot look up again what they have to remember, as long as no fact is replaced more than once.** Here one vector is all that is left of a document
when the question arrives. After six slots Residual Coconut (R) beats Coconut (C) at every seed in the first four rows, and loses at every seed in the last one:

| Test set, six slots | C | R | R − C, points | Per seed |
|---|---|---|---|---|
| **Delayed recall:** one of 2 to 16 stored facts, % right | 58.1 | 73.1 | **+15.0** [14.7, 15.3] | +15.5 / +14.3 / +15.2 |
| **Edit:** one fact changed, another one kept, both right, % | 41.3 | 60.5 | **+19.2** [18.3, 20.0] | +17.8 / +19.9 / +19.8 |
| **Five edits:** five facts changed, one at every step. One of them and an unchanged one, both right, % | 21.3 | 37.1 | **+15.9** [15.1, 16.6] | +15.0 / +16.1 / +16.5 |
| **Short SQuAD:** a question about one sentence, exact match, % | 12.9 | 19.0 | **+6.1** [5.4, 6.9] | +6.4 / +6.0 / +6.0 |
| **One fact changed five times:** its last value and an unchanged fact, both right, % | 30.9 | 18.4 | **−12.5** [−13.3, −11.7] | −14.5 / −14.7 / −8.2 |

1. **Why.** C writes its whole memory anew at every slot and loses a part of it each time. R adds to the old state, so what is stored stays in it.
2. **R can keep and write at every step.** Its lead is +15.9 points with a change at every step and +15.0 with a single one. So it does not come from steps without news.
3. **R adds, it does not replace.** If one fact changes five times, C gives its last value in 62% and R in 28%. R rarely falls back to the value in the document (5%), but it mixes up the changes.
4. **StepDecay is the safer middle.** It is 5.0 points above C [4.2, 5.7] with five changes to different facts and level with C with five changes to one (−0.5 [−1.3, 0.3]).
5. **It is more than a copy.** Identity never changes its state. It keeps facts best, but takes in 0% of the changes. R takes in 96%.
6. **More slots do not help a single vector.** Every rule is best with one slot. R only loses less on the way to six.
7. **While the text can still be read, there is no gain.** R − C is then −0.6 points [−1.5, 0.3] in the edit task, 0.0 [−0.7, 0.7] on SQuAD (one seed each) and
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
| Several changes | 6, 8 or 16 pairs. One, two, three or five changes arrive, one per transition, each to another fact or all to the same one | a changed fact and an unchanged one |
| Short SQuAD | the sentence that contains the answer | the SQuAD question |

**Training.** GPT-2 small is fine-tuned in full for three epochs, with the same batches for every arm of a seed. The synthetic tasks start from a warm-up that all arms share, because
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

### Several changes in a row

In the edit task four of the five transitions bring nothing new, and there R only has to leave its state alone. This follow-up changes 1, 2, 3 or 5 facts of the same document, each at a transition of its own. With five
changes no transition is quiet. The two scored facts are the same in every version of a document. In a second set of versions all changes hit one fact. The levels cannot be compared with those of the edit task, where
half of the training questions asked for the fact of the event. Here every fact is asked for equally often, and 27% of the questions hit a changed one.

| Both facts right, % | 1 change | 2 | 3 | 5 |
|---|---|---|---|---|
| **Every change hits another fact** |  |  |  |  |
| C, Coconut | 35.9 | 33.1 | 29.0 | 21.3 |
| StepDecay | 42.7 | 39.4 | 35.2 | 26.2 |
| **R, Residual Coconut** | 50.9 | 48.5 | 45.2 | 37.1 |
| R − C, points | +15.0 [14.2, 15.9] | +15.4 [14.6, 16.2] | +16.1 [15.3, 16.9] | +15.9 [15.1, 16.6] |
| **All changes hit one fact** |  |  |  |  |
| C, Coconut | – | 32.8 | 31.2 | 30.9 |
| StepDecay | – | 36.3 | 33.1 | 30.3 |
| **R, Residual Coconut** | – | 30.2 | 23.6 | 18.4 |
| R − C, points | – | −2.7 [−3.5, −1.8] | −7.7 [−8.5, −6.8] | −12.5 [−13.3, −11.7] |

![Both facts, untouched fact and changed fact by the number of changes, facts by the time of their change, last value of a fact that keeps changing](series/test/figure.png)

- **R's lead does not come from quiet steps.** From one to five changes it goes from +15.0 to +15.9 points, a change of +0.8 [−0.1, 1.8]. The prediction was that it would shrink. Both rules lose with every further
  change: the untouched fact falls from 54 to 36% in C and from 71 to 56% in R.
- **C mostly remembers what is new, R also what is old.** With five changes C is right in 75% on the fact that changed last and in 36% on the one that never changed, R in 72 and 56%. So R − C is +19.7 points for the untouched fact,
  +12.7, +8.5, +6.1 and +3.6 for the first four changes and −3.0 [−3.8, −2.2] for the last, where the seeds differ (−5.0 / −8.4 / +4.5). For the same reason the lead shrinks if all facts of a document are counted, from +15.8 to +11.1
  points: with five changes more of them are new.
- **The lead holds at every size, but with many facts both rules get little right.** With 6, 8 and 16 facts and five changes R has both facts right in 55, 43 and 13%, C in 32, 25 and 7%.
- **R cannot replace a value again and again.** After five changes to one fact C gives its last value in 62% and R in 28%. If the four earlier changes hit other facts, the same last change is right in 75 and 72%.
  With five changes to different facts R also gives the old value of a changed fact more often (+4.9 points [4.3, 5.5]). In the edit task there was no such difference.
- **R notices the changes, but not their order.** Its answers after five changes are the last value in 28%, the four before it in 16, 13, 12 and 11%, and the value in the document in 5%. For C it is
  62%, then 12, 6, 4 and 2%, and 2%.
- **StepDecay gains less, but on both facts together it is never behind C.** With five changes to different facts it is 5.0 points above C [4.2, 5.7] and 10.9 below R. With two changes to one fact it is the best of the three, 3.5 points above C [2.7, 4.3], and with five it
  is level with C (−0.5 [−1.3, 0.3]). It gives the last value itself less often than C (−7.7 [−8.5, −6.8] after five changes, −7.5 / −15.7 / +0.2 by seed), but it keeps the other facts better.
- **With the text in view the task is easy.** The same GPT-2 without slots has both facts right in 96% after five changes to different facts and in 93% after five changes to one (seed 17).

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
  Where facts change, the rule alone is not enough. With five changes C's weights run with R's rule keep the untouched fact in 62 instead of 36%, but take in only 5% of the changes. The carry protects by itself. Writing into it has to be learned.
- **In the edit task R has learned to wait.** Its updates at the four steps without news can be replaced by an average at almost no cost (row 9). Only the update at the event matters. Without it the
  old value comes back (rows 10 and 11). C cannot wait: each of its updates is the next memory.
- **R's updates stay local even if every step brings a change.** If the first of five updates is replaced by an average, only its own fact is lost. The other changed facts are then right in 75% and the untouched one in 55%, against
  63 and 56% before. If it is the last one, the numbers are 64 and 60%. In C the last update is the memory: without it 0.5 and 0.5% are left.
- **This is also the likely reason why R replaces badly.** A sum keeps every update that was ever added, and it does not record which one came last. To get rid of an old value R would have to subtract it. C writes everything anew and can leave it out. This
  explanation fits the answers after repeated changes, but it was not tested on its own.
- **What is stored moves less in R** (row 12). In C half of the likeness is gone after six slots.
- **R is also easier to train.** In a warm-up of its own, with 1, 2, 4 and 6 slots from the start, C never learns to store two records with two possible keys: not in 6,000 updates at seed 17 and not in 2,000
  at seeds 29 and 43. R does so after 450 to 600 updates and reaches the full pool of 4,096 keys after 750 to 850.

## 4. Other explanations

| Explanation | Check | Verdict |
|---|---|---|
| R only copies the first state | Identity does that and takes in no change. R takes in 96% and keeps 63% of the other facts | Excluded for the edit task. In delayed recall and on SQuAD a copy would do, and Identity is better than R there |
| R only gains at steps without news | With a change at every one of the five steps R − C is +15.9 [15.1, 16.6], with a single change +15.0 [14.2, 15.9] | Excluded |
| R stores more at the start | With one slot R is ahead by 2.0 points, with six by 15.0 | A small part of the gap |
| C needs more training | Nine epochs instead of three, seed 17: C 61.6, R 73.2%, R − C +11.6 [11.1, 12.1] | A part of the gap at most. With three epochs it is +15.5 at this seed |
| The shared warm-up favours R | It does: before the transitions are trained, its weights score 2% with C's rule and 34 to 41% with R's (validation). With a warm-up of their own, seed 17: C 22.9, R 72.3%, R − C +49.4 [49.0, 49.8]. SQuAD uses no warm-up and shows the same sign | Not the cause. The shared warm-up even helps C, which does not learn the task without it (section 3) |
| Training with 1, 2, 4 and 6 slots at once harms C | Six slots in every batch, seed 17: R − C +15.7 [15.2, 16.2]. Two slots in every batch: +3.7 [3.2, 4.1] | Excluded |
| The answers do not come from the memory | With the memory of another document C and R answer 0.4 and 0.4%, without any document 0.4% | Excluded |
| R needs a hint about the question | There is none in these tasks. Only if the key is named before the document are C and R equal, with 100 and 100% | Excluded |
| A programming error | All arms share one code path. A second implementation of the write and read steps gives the same answers to 98.6 to 100% of the test questions | Unlikely |
| Chance | Same sign at all three seeds in all four tasks, and the intervals are far from zero | Very unlikely |

## 5. What speaks against this account

- **R does not make the slots useful.** One slot, or Identity, is better than R at six slots in delayed recall (79.9 against 73.1%) and on SQuAD (22.7 against 19.0%). R limits a damage that the extra slots cause.
- **R fails where a memory has to forget.** If one fact changes two, three or five times, R − C is −2.7, −7.7 and −12.5 points, with one seed on the other side after two changes. A task that keeps one changing quantity, such as a running total, is of this kind.
- **Only the tasks with changes need a transition at all.** The case for R as more than a copy rests on them. Their facts are random words, and every change is announced.
- **Each rule could learn what the other does.** Nothing in C's form forbids a transition that keeps everything, and nothing in R's form forbids an update that subtracts an old value. The comparisons show what the two rules learn within this budget, not what they
  can do at best.
- **One concern from study 01 did not come true.** There R's growing state weakened its later updates. It grows in delayed recall as well, from 21 to 136 over six slots. But in the edit task R has learned to keep it in check
  (30 to 35), and a late change is no harder for it than an early one.

## 6. The predictions

Numbers 1 to 4 were written down before the first run of the study, 5 to 9 before the first run with several changes ([DESIGN.md](DESIGN.md)). A prediction counts as supported if the interval excludes zero and every seed has the same sign.

| # | Prediction | Result | Verdict |
|---|---|---|---|
| 1 | R is better in delayed recall at six slots | +15.0 [14.7, 15.3] | Supported |
| 2a | R keeps more facts when another one changes | +18.9 [18.1, 19.7] | Supported |
| 2b | R also returns the old value more often | −0.1 [−0.4, 0.3] | Not supported, there is no difference |
| 3 | The same sign on Short SQuAD, but smaller | +6.1 [5.4, 6.9] | Supported |
| 4 | No gain with full access | +0.1 [0.1, 0.2] | Supported. Here every arm is close to 100%, but the edit task and SQuAD are not, and show no gain either |
| 5 | With five changes R still has both facts right more often | +15.9 [15.1, 16.6] | Supported |
| 6 | This lead is smaller than with one change | It changes by +0.8 [−0.1, 1.8] | Not supported, the lead stays |
| 7 | With five changes the lead is largest for facts that never changed or changed early, and close to zero for the last change | Never +19.7, first +12.7, last −3.0 [−3.8, −2.2] | Supported. For the last change the seeds differ |
| 8 | If one fact changes again and again, R gives an earlier value more often | +31.4 [30.5, 32.3] after five changes | Supported. Here it outweighs R's lead on the untouched fact: both facts right −12.5 [−13.3, −11.7] |
| 9 | StepDecay lies between C and R | Five changes to different facts: +5.0 against C, −10.9 against R. To one fact: −0.5 and +12.0 | Supported. With two changes to one fact it is better than both |

## 7. Judgement

| The reader gets | Claim | How sure | Why |
|---|---|---|---|
| One vector | R loses less than C over six slots | Established for this setting | Four tasks, three seeds each, the same sign everywhere, and none of the controls removes it |
| One vector | R can take in a change as well as C | Established if the fact has not changed before | With one change R − C is +1.1 points [0.7, 1.5] on the changed fact. With five changes it is +6.5 [5.7, 7.4], but −3.0 for the last of them |
| One vector | R can keep old facts and write new ones at every step | Established for this setting | +15.9 points [15.1, 16.6] with a change at every step, as much as with one |
| One vector | R can replace the same fact several times | Refuted for this training | Last value after five changes: −34.4 points [−35.3, −33.5] |
| One vector | StepDecay keeps a part of R's gain without its weakness | Well supported in this task | +5.0 points [4.2, 5.7] against C with five different changes, −0.5 [−1.3, 0.3] with five changes to one fact |
| One vector | The carry is the reason | Well supported | The rule alone moves finished models most of the way in delayed recall and on SQuAD, though not where facts change (section 3) |
| One vector | More slots improve the memory | Not supported | One slot is best for every rule |
| Keys and values of six slots | R is better than C | Not supported | R − C is −1.3 points [−1.6, −1.0] in delayed recall |
| Everything, as in the original Coconut | R is better than C | Not supported | No gain in any of the three tasks (one seed in two of them), and none on GSM8K in study 01 |
| Everything, as in the original Coconut | The readable text is the reason | Well supported in these tasks, probable for GSM8K | A model without slots is as good, and the gain appears once the text is gone. On GSM8K every slot could read the question, even with older slots hidden |
| Any of these | The same holds for larger models or longer texts | Unknown | Not tested |

**What the data support:** "If a document is reduced to one vector and the question comes later, carrying the raw state across six latent slots preserves more of it than Coconut's own feedback: +15.0 points [14.7, 15.3] in
delayed recall, +19.2 [18.3, 20.0] when one fact changes on the way, +15.9 [15.1, 16.6] when five different facts change, +6.1 [5.4, 6.9] on Short SQuAD (GPT-2 small, three seeds)."

**What belongs next to it:** "If the same fact changes five times, Residual Coconut gives its last value less often than Coconut: −34.4 points [−35.3, −33.5]."

**What they do not support:** that Residual Coconut is a better Coconut, that latent slots help a model remember, or that R would win against a memory with more room.

## 8. What is open

**The main limitation: it is not known whether R cannot replace, or only did not learn it.** Repeated changes were rare in training: 19% of the documents had them, and only 2% of the questions asked
for a fact that had changed more than once. C learned to replace from the same documents.

**The next experiment: teach R to forget, in two ways.** First the same task with repeated changes in half of the training documents, C and R at three seeds. If R then gives the last value about as often as C and keeps its lead on
different facts, the rule is fine and only the training was short of examples. If not, the rule needs a way to remove something: a learned gate on the carried state, between R, which keeps everything, and C, which keeps nothing.
StepDecay is such a compromise, but a fixed one that treats every fact alike. The code of study 01 already has a rule with learned gates, AGCLR, after the closest published method.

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
| Several changes | `state` | C, R, StepDecay | 17, 29, 43 | 9 |
|  | `full` | Direct | 17 | 1 |
| Short SQuAD | `state` | C, R, StepDecay, Identity | 17, 29, 43 | 12 |
|  | `full` | Direct, Question only | 17, 29, 43 | 6 |
|  | `full` | C, R | 17 | 2 |
| … with two distractor sentences | `state` | C, R | 17 | 2 |
|  | `full` | Direct | 17 | 1 |
| **All** |  |  |  | **104** |

Not counted: the three shared warm-ups, the two separate ones of seed 17 and their four shortened repeats.

- **Code and commands.** The branch `experiment/restricted-recall` starts from `81b95fe`, a descendant of the brief's `965f453`. All commands are in the
  [README](../../README.md#study-2-restricted-recall). The runs were started from several commits, between which the training code changed only in its memory use and by the added task, not in what a run learns.
- **Data.** Training: 100,000 documents for each synthetic task, 70,178 SQuAD questions. Test: 12,000 documents for delayed recall, 6,000 each for the edits and for several changes, 10,561 SQuAD questions from 48 articles and
  3,256 question pairs from 44 others. No test document and no test article occurs in training.
- **Model.** 124.4 million trained weights, the same for every rule. Gist and RMT have 4,608 and 3,840 more for their write positions.
- **GPUs.** Delayed recall, and the tasks with changes at seeds 17 and 29, ran on an RTX 4090 in BF16. SQuAD, and the tasks with changes at seed 43, ran on a Tesla V100S in FP32. Two arms that are compared were always trained on the same GPU.
- **Interrupted runs.** 22 starts ended early because too many runs shared the memory of one GPU. All were started again from the beginning, and the training log of every finished run goes from the
  first to the last update without a gap or a repeat. The warm-up of seed 29 was started twice by mistake. The second copy was stopped, but it had overwritten the log of updates 500 to 900. The weights come from the first copy, which ran through.
- **Checks.** The 149 tests pass. Three separate scripts, not kept in the repository, recounted 7,184 values of the validation and test tables from the saved answers and found no difference.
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
R, StepDecay and First cost the same as C, because the rule is one addition. In training every forward pass has one backward pass. The runs add up to 47 hours on the RTX 4090 and 30 hours on the V100S, with 2 to 5 of them side by side.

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
