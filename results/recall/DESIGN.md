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

None so far.
