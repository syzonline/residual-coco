# Restricted recall: design review

Written on 2026-12-27, before the first run. The task is specified in [02-Residual-Coconut-Restricted-Recall.md](../../02-Residual-Coconut-Restricted-Recall.md). The brief refers to revision `965f453`; this branch starts from the newer `81b95fe`, which already contains the First and StepDecay rules. The earlier GSM8K study is in [SUMMARY.md](../SUMMARY.md).

## Questions and predictions

| # | Contrast | Setting | Prediction |
|---|---|---|---|
| 1 | R − C, recall | Delayed recall, uncued, `state`, K=6, mean over N=2, 4, 8, 16 | R is higher. Without an event a transition has nothing to compute. C has to pass everything through the network five times, R can leave its state alone |
| 2 | R − C, keep, update, stale and joint rates | Timed edit, `state`, K=6, event at t=3, mean over N=4, 8, 16 | R keeps more and also returns more stale values |
| 3 | R − C, EM and F1 | Short SQuAD, `state`, K=6 | Same sign as 1, smaller |
| 4 | R − C, recall | As 1, but `full` access | No gain, because the source stays readable |

A prediction counts as supported if the 95% interval over documents excludes zero and every seed has the same sign. K=1 is reported next to every K=6 result, because a better first encoding is not better preservation.

**What would change the reading.** If Identity matches R in 1 and R fails in 2, the carry is a way to copy. If R gains only with cues, it helps targeted retention. If only the restricted conditions show a gain, nothing is claimed for the original architecture.

## Access conditions

| Condition | Writer sees | Reader gets | Handed over |
|---|---|---|---|
| `full` | Document, events, older slots | All of it | Every KV column |
| `slot_kv` | The same | KV of the K slots in every layer | 2·12·K·768 numbers |
| `state` | After `<bot>` only its own state and the event of the current step | x_K as first input of a fresh pass | 768 numbers |

`write` has no argument for a query or an answer. Several queries branch from copies of one memory. Slot columns are recorded one by one, because an event can lie between two slots. In `slot_kv` the reader keeps the position numbers it would have under `full`. In `state` every pass starts at position zero.

## Arms that are the same model, run once

- **Identity** at any K is the one-slot exit of C under `state`. It is also RMT with one memory vector, where `<bot>` is the write token.
- **Pause under `slot_kv`** is Gist with one shared embedding. The Gist arm therefore uses a separate learned embedding for each slot.
- **Pause under `state`** hands over a constant. Question only already measures that, so it is not trained.
- With identical weights all rules agree at K=1, and R, First and StepDecay agree at K=2. Trained models still differ there, because each one is trained on all budgets.

RMT with m vectors: the document is followed by `<bot>` and m−1 learned write tokens. Their final hidden vectors are the first inputs of a fresh query segment. The first segment has no earlier memory to read.

## Data

Keys (4,096), values (256) and filler words (1,024) are disjoint pools of single GPT-2 tokens, each a space and at least three letters. A record is `key : value newline`, four tokens. The reader gets `<eot> key :` and has to produce one token.

- **Delayed recall:** 100,000 training episodes, balanced over six loads, cued or uncued, and plain or filled up to the length of 32 records. An uncued episode asks up to four independent questions, a cued one asks for the cued key. Every document counts once.
- **Timed edits:** 100,000 training episodes, balanced over N=4, 8, 16 and t=1, 3, 5. Four of five events change a value, the fifth repeats it. Each episode asks for the key of the event and for another key in the same words, and averages the two losses.
- **Held out:** 500 validation and 2,000 test documents per load, drawn first. Training documents that repeat one of them are redrawn.
- **SQuAD:** whole articles of the training set are split 80/10/10 into training, validation and counterfactual evaluation. The official development set is the ordinary test set.

## Training and evaluation

All arms start from the pretrained GPT-2 with the same new marker rows and follow the recipe of the brief: three epochs, batch 64, learning rate 1e-4 (constant after 5% warm-up). Episode order and the slot budget of every batch depend only on the seed. A run on delayed recall or SQuAD serves the budgets 1, 2, 4 and 6; 12 is evaluated as extrapolation.

One server supports BF16 and the other does not. All arms of one study and seed therefore run on the same server, and the report lists the precision.

Predictions are the most likely token of the whole vocabulary. Intervals resample documents within each load, or whole SQuAD articles, 10,000 times, with all seeds and variants of a document together.

## If the pilot is at floor or at ceiling

Only shared training conditions may change, for every arm, based on validation data and before any test document is scored. The original grid of loads stays in the report. Each change is recorded below.

### Changes after the first run

All of them were decided on 2026-12-28 on validation data, before any test document was scored.

**1. A shared start for the two synthetic tasks.** With the recipe above, the one-vector arms stay at the floor. At seed 17 and K=6 the mean over N=2, 4, 8, 16 is 22.7 for C, 23.5 for R and 23.2 for StepDecay, and every load sits at 1/N. The [pilot report](static_pretrained/val/report.md) has the details. The checks that the brief asks for pass:

- One record: 100% for every arm, so the copy through one vector works.
- Direct: 100% at every load, so the labels and the reader work.
- Cued questions: 100%, so one vector can hold any single record of the document.
- Without a cue, 91 to 99% of the answers are values of the right document. The vector holds the set of values, but not which value belongs to which key.

The edit task shows the same after one epoch, where I stopped it: 80 to 86% of the edited facts are right, 3% of the kept ones, and at most 0.3% of the documents have both.

Trials with one slot, where all carry rules are the same model (seed 17, recall in percent):

| Training condition | Updates | N=2 | N=4 |
|---|---|---|---|
| N=1 to 4, all keys, learning rate 1e-4 | 1,000 | 50 | 25 |
| The same with 3e-4 | 2,500 | 50 | 25 |
| N=2 only, all keys, 256 documents per batch | 750 | 55 | 20 |
| The same with 16 keys | 500 | 51 | 28 |
| N=2 only, all keys, two vectors instead of one | 2,500 | 54 | 27 |
| N=1 and 2, with extra questions about keys that are not in the document | 4,000 | 86 | 21 |
| N=2 with 2 keys at first, doubled whenever it is learned, then N=4 | 4,750 | 99 | 95 |

So the obstacle is learning to bind, not the size of the memory. The last condition became [recall/warmup.py](../../recall/warmup.py): one slot, one vector, learning rate 3e-4, 256 documents per batch, and a key pool that grows from 2 to 4,096 before the loads 4, 8 and 16 join one by one. There is one such run per seed. Every arm under every access condition continues from its last weights with the recipe above and on the original grid of loads and budgets.

What this changes in the reading: the arms no longer have to discover binding. They have to keep, move or update a state that already holds several records. The start is trained with the same reader and the same first state as C, R, StepDecay, First and Identity. Arms with another kind of memory (`slot_kv`, RMT, Gist) also start from it, but it was not made for them.

**2. Micro-batches of natural text** are now also limited by their padded length. This changes memory use only.

**3. Runs with one fixed slot budget.** With the shared start, C stays well behind R under `state` access. The brief asks for fixed-budget runs if a result may depend on training several budgets together. `recall_static_k6` therefore trains C, R and StepDecay with six slots in every batch, and `recall_static_k2` C and R with two. Seed 17 only.

**4. A longer run of C and R.** C still improves from epoch to epoch (51.6, 55.2, 57.2% on validation at K=6, seed 17), so the gap could be a matter of training time. `recall_static_long` trains both for nine epochs, seed 17 only. The main runs keep three epochs.

**5. One more control on natural text.** The weights of C, R and StepDecay are also scored with the carry of C or of R, as delayed recall did from the beginning.

**6. Three more test-time controls, to see what the transitions do.** They were added after the validation scores of seed 17.

- *Mean updates:* the update of a transition is replaced by its mean over the documents of the batch. The mean says nothing about a single document, so only the carry can still hold its content. In the edit task this is done at the event only, or at the four other steps only.
- *Carry at the quiet steps:* in the edit task the coefficient is set to 1 at all steps without an event. This asks whether the weights of C keep more if nothing else changes.
- *Document part of the state:* its difference from the mean over the batch. The reports give its cosine with the one in slot 1 and the size of each update relative to it.

**7. First is run at seed 17 only.** There it equals C within half a point on delayed recall and on the edit task, so the time goes to the other access conditions.

**Frozen for the test set.** Models, scoring code and the choices above are fixed from here on. Test scores are computed by the same queue, but not opened before all validation runs are finished.

**8. C and R with their own warm-up. Added after the freeze, before any test score was opened.** The table below shows that the shared start suits R better than C, and a longer run of C still begins there. `recall_static_own` removes this difference: each of the two goes through the whole warm-up with its own rule, with 1, 2, 4 or 6 slots per batch from the first update, and then through the same main training. The curriculum still advances by the loss, so each one moves at its own pace, with the same number of updates. Seed 17 only. If the gap between C and R closes here, it belongs to the shared start and not to the rule. No other run or score changes.

**9. Edits with the document still readable: C and R only, seed 17.** The config lists C, R and StepDecay under `full` and `slot_kv` as optional runs. C and R run under `full`, next to
Direct and Question only of the same seed. The other optional edit runs are left out. If time is left after that, C, R and Direct run on Short SQuAD with two distractor sentences, seed 17.
Queued before any test score was opened.

**10. The first part of the separate warm-ups at seeds 29 and 43. Added after item 8 had ended, before any test score was opened.** At seed 17, C never left the first stage of its own
warm-up, two records with two possible keys, in 6,000 updates. R left it before update 550. To see whether that is chance, both warm-ups are repeated at the other two seeds. C is stopped
after 2,000 updates, R once it knows all keys. No main training follows, so these runs have no scores.

**11. What a slot passes on and what it adds. Added for the explanation, after the validation scores of all three seeds, before any test score was opened.** Every next state is the sum
of a part that is passed on and an update. In C the first one is only the normalized input of the slot. [recall/parts.py](../../recall/parts.py) measures both and replaces one of them at a
time by its mean over the documents, in the finished models of delayed recall. No prediction was made.

### What the start can do before any transition is trained

The start was trained with one slot, where all rules are the same model. These are its scores with more slots, on validation, target question only, mean over N=2, 4, 8, 16, in percent:

| Rule | K=1, seeds 17 / 29 / 43 | K=2 | K=4 | K=6 |
|---|---|---|---|---|
| C | 81.4 / 82.7 / 79.4 | 45.2 / 51.3 / 50.1 | 11.4 / 11.6 / 11.6 | 1.8 / 2.2 / 2.2 |
| R | 81.4 / 82.7 / 79.4 | 58.9 / 61.3 / 61.4 | 41.7 / 44.9 / 46.7 | 33.8 / 37.0 / 40.6 |
| StepDecay | 81.4 / 82.7 / 79.4 | 58.9 / 61.3 / 61.4 | 27.0 / 27.8 / 30.8 | 6.7 / 7.4 / 7.8 |
| First | 81.4 / 82.7 / 79.4 | 58.9 / 61.3 / 61.4 | 14.8 / 13.9 / 15.9 | 2.4 / 2.6 / 2.7 |

An untrained transition of R already keeps a part of the memory. An untrained transition of C destroys nearly all of it within five steps. So R begins closer to the goal, and all arms then get the same number of updates on the same batches. The comparison says which rule learns to keep and edit a memory within this budget, not what either rule could reach without a limit. Item 4 tests a part of that question.

## Follow-up: several changes in a row

Written on 2026-12-28, before the first run of this task. The results of the main study were known by then. The task has its own documents, so no test document is used twice.

**Question.** In the edit task one fact changes and four of the five transitions are quiet. R's lead there could come from the quiet ones alone, where it only has to leave its state as it is. Can R keep facts and write new ones at every transition?

**Task** (`recall_series`). A document holds 6, 8 or 16 facts. One, two, three or five of them change, each at a transition of its own, drawn at random. With five changes no transition is quiet. One fact never changes. The smallest load is 6 instead of 4, because five facts can change and one has to stay.

**The same document in every version.** Each evaluation document is scored with 1, 2, 3 and 5 changes. A version contains all changes of the smaller ones. The two scored facts are the same everywhere: the one that never changes, and the one that changes in every version, with the same new value at the same transition. So only the number of other changes differs.

**One fact again and again.** In a second set of versions all changes hit the same fact, and the last event stays the same. Whoever adds to an old state has to remove every earlier value.

**Training.** As in the edit task: `state` access, always six slots, 100,000 documents, the shared start of the seed, three epochs, the same batches for every arm. The four numbers of changes are equally frequent. One in four documents with several changes changes one fact again and again. No training document is without a change. One thing is different: four facts picked at random are asked for, changed or not. In the edit task half of the questions were about the changed fact. Here that would give a changed fact another weight for every number of changes.

**Arms.** C, R and StepDecay at seeds 17, 29 and 43. Direct (`full` access) at seed 17, to see that the task can be solved with the text in view. The epoch is chosen on validation by the share of documents with both facts right, averaged over the four numbers of changes.

**Primary endpoint.** R − C, both facts right, five changes, mean over N=6, 8, 16. Supported as above: the 95% interval excludes zero and every seed has the same sign.

| # | Prediction | Reason |
|---|---|---|
| 5 | With five changes R still has both facts right more often than C | In the edit task the change cost R less of the other facts than C |
| 6 | The lead is smaller than with one change | A quiet transition costs R almost nothing, and C a full rewrite. With five changes R has none left |
| 7 | With five changes the lead is largest for facts that never changed or changed early, and close to zero for the last change | Only the former have to pass through further transitions |
| 8 | If one fact changes again and again, R answers with an earlier value more often than C | R has to cancel each old value inside a sum. C writes a new state |
| 9 | StepDecay lies between C and R | It did in all tasks so far |

**What would change the reading.** If R − C is zero or negative with five changes, the carry only protects quiet steps, and the edit result of the main study shrinks to that. If 5 holds and 6 does not, quiet steps do not explain the lead. If 8 holds and outweighs the lead, R is a memory for different facts but not for one that keeps changing.

Two test-time checks go with it. The finished weights are also run with the carry of C or R. And with five changes the update of one transition at a time is replaced by its mean over the documents: if an update writes only its own change, only that fact is lost.

**Added to the report after the validation scores of seeds 17 and 29, before the test set was opened.** On validation R often gives an earlier value of a fact that keeps changing. So a new table shows which of its values the answer is, and the figure shows its last value beside the same last change after changes to other facts. No score, endpoint or prediction changed.

One correction applies to all reports. Two averages that are equal can differ by 1e-17 on a computer, and the number of documents where one arm is better counted that as a win. Only this number changes: for `all facts` in this task, and for F1 on SQuAD, where it moves by 1 to 5 questions out of several thousand.

## Follow-up: the same task with more repeated changes in training

Written on 2026-12-28, before the first run with this training file. All results above were known.

**Question.** After five changes to one fact, R gives its last value in 28% of the cases and C in 62%. But only 2.2% of the training questions asked for a fact that had changed more than once. Can R not replace a fact several times, or did it only see too few examples?

**Training** (`recall_series_again`). The same 100,000 documents in the same order, with the same records, new values and transitions. In five of nine documents that changed several facts, all changes now hit one fact, the one whose turn comes last. So half of the documents change one fact again and again (before: 18.75%), a quarter change several facts (before: 56.25%), and a quarter have a single change, as before. A fact that changes again and again is now always among the four questions. That makes 12.5% of all questions instead of 2.2%. The start, the epochs, the batches and the two rules stay as they were.

**Arms.** C and R at seeds 17, 29 and 43, each seed on the same GPU as before.

**Choice of the epoch.** As before, on validation documents with changes to different facts. So the endpoint below has no part in it. After each epoch the log now also shows the scores after five changes to one fact. They tell whether an arm is still improving when the training ends.

**Test documents.** The same as before, so the two trainings can be compared document by document. They have been scored once, and this experiment was planned from those results. Nothing is tuned on them.

**Primary endpoint.** R − C, both facts right after five changes to one fact, mean over N=6, 8, 16. With the first training it was −12.5 points [−13.3, −11.7].

| # | Prediction | Reason |
|---|---|---|
| 10 | R gives the last value after five changes to one fact more often than with the first training | After a single change R rarely falls back to the old value, in 17% of the answers against 15% in C. It hardly ever practised to do this again and again |
| 11 | In this last value R stays behind C, but by less than half of the old 34.4 points | R has to cancel every earlier value. C only has to leave it out |
| 12 | In the primary endpoint R is no longer behind C | R keeps the untouched fact more often, 63 against 47%. That can make up for a smaller gap |
| 13 | With five changes to different facts R stays ahead of C | The rule that keeps them is the same, though there are fewer examples of this kind |

10 and 13 count as supported as above: the interval excludes zero and every seed has the same sign. 11 is supported if the interval of the gap lies between −17.2 and 0, and 12 if the interval of the endpoint does not lie below zero.

**What would change the reading.** If 10 to 12 hold, R can learn to replace a fact, and the first training was short of examples. If R stays behind in the primary endpoint and the gap in the last value stays above half of the old one, the sum is in the way. The next step is then a learned gate on the carried state. Anything in between is reported as that: R learns it in part. All of this holds for this amount of training.

**Added while these runs were training, before any of their scores were read.** The explanation for the first result was that R only adds, so the old values stay in its sum. `recall.removal` tests this directly. The update of the last transition is computed from a twin document in which the asked fact had another value right before its last change, and is then added to the real state. If an update removes the value that it replaces, it now removes a wrong one, and the real one comes back. A trial on validation documents with R from the first training (seeds 17 and 29) shows no such return, neither after five changes nor after a single one: its updates only add. If R learns to replace a fact, the same test tells whether it learned to remove. There is no prediction for it.

**Added after the validation scores of seeds 17 and 29, before the test set was opened.** Two observations called for a closer look. R gives the last value far more often than after the first training, but the twin test still shows no removal. And with five changes the last one always comes at the last transition, so the primary endpoint cannot tell whether R replaces a value at any time or only there. The report therefore has two more tables. One shows the last value by the transition of the last change, for two, three and five changes. The other scales single updates in R's final sum, to see whether the loudest one wins. In the new models the last update is 1.45 times as large as in the old ones (validation, seeds 17 and 29). So the old models are read with their last update times 1.45, and the new ones with theirs times 0.69. If each then answers like the other, the second training taught R mainly to write the last change louder. No score, endpoint or prediction changed.
