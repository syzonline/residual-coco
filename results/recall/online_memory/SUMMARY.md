# Online state tracking with one vector

Study 03, finished on 2026-12-29. All 45 runs of the brief are done: five update rules, three tasks, three seeds, GPT-2 small. The epoch of every run was chosen before the first test score, and the test sets were scored once.
The task, the arms and eight predictions are in [DESIGN.md](DESIGN.md), all tables in the [test report](test/report.md). The study before this one, on synthetic facts and SQuAD, is in [../SUMMARY.md](../SUMMARY.md).

## In short

**Residual Coconut (R) tracks a dialogue better than Coconut (C) and a one-vector RMT, on both benchmarks. But it is not the best of the five rules: a learned gate beats it on both.**

One vector of 768 numbers is all that is kept of a dialogue. It is updated once per user turn, and then every field of the dialogue state is read from it. Joint goal accuracy (JGA) counts a turn as right only if all its fields are.
Both benchmarks are used as one-vector streaming adaptations, so the scores cannot be compared with published ones (section 5).

| | MultiWOZ 2.4: JGA over all test turns, % | R minus this arm, points | SGD: official JGA over all test frames, % | R minus this arm, points | Consistent advantage of R? |
|---|---|---|---|---|---|
| **Residual Coconut (R)** | 37.8 | | 35.6 | | |
| Coconut (C) | 34.8 | **+3.1** [2.3, 3.8]<br>+2.7 / +2.4 / +4.2 | 34.6 | **+1.1** [0.8, 1.3]<br>+0.1 / +0.7 / +2.4 | yes |
| Online RMT-1 | 34.2 | **+3.7** [2.8, 4.5]<br>+3.2 / +3.2 / +4.6 | 34.1 | **+1.6** [1.3, 1.9]<br>+0.8 / +1.8 / +2.1 | yes |
| Gated blend | 38.7 | **−0.8** [−1.5, −0.1]<br>−0.7 / −0.9 / −0.9 | 37.6 | **−2.0** [−2.2, −1.7]<br>−2.5 / −1.5 / −1.8 | no, R is behind on both |
| Fixed blend | 36.1 | **+1.7** [1.0, 2.4]<br>+1.4 / +2.9 / +0.9 | 36.9 | **−1.2** [−1.5, −1.0]<br>−1.7 / −1.2 / −0.9 | no, only on MultiWOZ |

Brackets are 95% intervals from resampling whole dialogues. The second line has the seeds 17 / 29 / 43. By the rule of the brief, an advantage is consistent if R gains on both full test scores at every seed and both intervals exclude zero.

1. **Against Coconut.** The gain is clear on MultiWOZ and small on SGD, where it depends on the training run: 0.1 points at seed 17 and 2.4 at seed 43. There it comes mostly from services that were in the training data: +2.8 points [2.2, 3.4]. On the
   others it is +0.5 [0.2, 0.8], and two of three seeds are slightly behind (−0.3 / −0.2 / +2.0).
2. **Against the blends.** The gated blend is ahead of R at every seed on both sets. The fixed blend, a plain average of old and new, is behind R on MultiWOZ and ahead on SGD. On average both blends beat C on both sets as well, and they store normalized vectors.
   So what helps is to keep part of the old vector. It does not have to be the raw state.
3. **R wins by keeping.** Its lead over C grows with the age of a value. After eight or more writes it is +14.0 points on MultiWOZ [11.3, 16.7] and +4.1 on SGD [3.1, 5.1].
4. **R pays for this when it writes.** On values that change it is behind C by 5.7 points on MultiWOZ [−8.1, −3.2] and by 3.0 on SGD [−3.9, −2.1]. On values that are new it is behind by 3.0 points on SGD [−3.4, −2.7], and not clearly on MultiWOZ
   (−0.7 [−1.5, 0.2]). When a value changes, R answers with an earlier one more often than any other arm.
5. **The Series shows both sides most clearly.** If five different facts change, R is the best arm: 37.3% against 21.4 for C and 35.8 for the gated blend. If one fact changes five times, R is the worst: its last value is right in 28.0%, with C in 61.6%.

## 1. Setting

At every user turn the writer reads the last system utterance, the new user utterance and the stored vector. The earlier dialogue, the labels and the questions never reach it. The arms differ only in the next vector:

| Arm | The next vector |
|---|---|
| C, Coconut | the output of this pass |
| R, Residual Coconut | the old raw vector plus what this pass added to its input |
| Online RMT-1 | as C, but the old vector also stands in front of the text |
| Gated blend | for each coordinate a learned share of the old vector, the rest from the new one. The gate has 1,180,416 parameters, about 1% of the model |
| Fixed blend | half of the old vector, half of the new one. No added parameters |

All arms of a seed share the start weights, the examples and their order, the reader and the recipe: three epochs, all weights trained. No setting was chosen in favour of one arm.
The epoch is chosen by JGA on the full development set, in the Series by the validation score of the earlier study.

## 2. Results

### Keeping, writing and changing

| Score within a turn, % | Turns (dialogues) | R | C | RMT-1 | Gated | Fixed | R − C, points |
|---|---|---|---|---|---|---|---|
| **MultiWOZ 2.4:** kept fields | 3,476 (987) | 84.8 | 82.5 | 82.6 | 85.3 | 83.9 | +2.3 [1.8, 2.8] |
| new fields of the same turns | | 70.7 | 71.4 | 71.7 | 73.2 | 69.9 | −0.7 [−1.5, 0.2] |
| JGA of the same turns | | 32.5 | 29.6 | 29.1 | 33.4 | 30.8 | +2.9 [2.0, 3.9] |
| fields whose value changes, all turns | 439 (324) | 57.4 | 63.1 | 62.4 | 65.1 | 61.0 | −5.7 [−8.1, −3.2] |
| **SGD:** kept fields | 13,511 (3,971) | 67.2 | 65.3 | 65.4 | 69.2 | 68.4 | +1.9 [1.6, 2.2] |
| new fields of the same frames | | 61.5 | 64.6 | 65.0 | 66.2 | 66.0 | −3.0 [−3.4, −2.7] |
| JGA of the same frames | | 22.5 | 21.7 | 21.4 | 25.1 | 24.6 | +0.8 [0.4, 1.2] |
| fields whose value changes, all frames | 2,097 (1,551) | 66.6 | 69.6 | 69.8 | 70.7 | 68.9 | −3.0 [−3.9, −2.1] |

Kept and new fields are counted in the turns that the brief asks for: they keep a filled field, fill one that never had a value, and change nothing else. These gains cannot stand for the whole benchmark.

![Filled fields by the age of their value, and the lead of R in joint goal accuracy by user turn](test/figure.png)

- **The lead over C grows with the age of a value.** On MultiWOZ R − C is −0.5 points [−1.1, 0.1] in the turn that sets the value, +4.4 [3.8, 5.0] after three or four writes and +14.0 [11.3, 16.7] after eight or more. On SGD it goes from −2.1 [−2.4, −1.9] to +4.1 [3.1, 5.1].
- **The gated blend keeps and writes better than R.** It is ahead at every age: by 2.5 and 3.8 points in the turn that sets the value (MultiWOZ and SGD), and by 4.7 and 2.9 points after eight or more writes.
- **The lead over C shows from the middle of a dialogue on.** On MultiWOZ it is +0.5 points [−0.5, 1.4] at the first turn, which has no update yet, +4.7 [3.4, 6.1] at turns 4 to 6 and +4.8 [3.6, 6.0] at turns 7 to 10. Late turns are rarely right as a whole in any arm: at turns 7 to 10 in 7.9% with R and 3.1% with C.
- **The arms make different mistakes.** Where a value should stay, C more often gives one that the field never had: 12.8 against 9.4% on MultiWOZ, 26.2 against 22.1% on SGD. Where a value changes, R more often gives an earlier one: 27.9% on MultiWOZ and 11.0% on SGD, against 21.8 and 8.2% in C
  and 19.8 and 7.8% in the gated blend.
- **On SGD the blends win on unseen services.** Three of four test frames belong to services that are not in the training data. There the gated blend is 2.4 points above R [2.1, 2.7] and the fixed one 1.8 [1.5, 2.0]. On seen services R is only 0.8 points behind the gated blend [0.2, 1.3] and level with the fixed one
  (+0.3 [−0.3, 0.9]).

### The Series

Here nothing is repeated in the input. Five edits follow each other, either to five different facts or five times to the same one. The last event is the same in both cases.

| 6,000 new documents, % right | R | C | RMT-1 | Gated | Fixed |
|---|---|---|---|---|---|
| **Five different facts change:** an untouched and a changed fact, both right (H × E) | **37.3** | 21.4 | 25.1 | 35.8 | 33.0 |
| untouched facts (H) | 56.0 | 36.2 | 39.3 | 53.2 | 51.4 |
| changed facts (E) | 62.9 | 56.9 | 61.3 | 63.8 | 61.3 |
| the fact of the last event | 71.8 | 75.3 | 79.1 | 76.2 | 73.2 |
| one untouched fact and the fact of the last event, both right | 42.2 | 28.1 | 32.2 | 42.3 | 39.1 |
| **One fact changes five times:** its last value | 28.0 | 61.6 | 67.4 | 33.3 | 42.2 |
| the same untouched fact and this one, both right | 18.4 | 30.4 | 35.4 | 21.9 | 26.2 |
| **One fact minus five facts, points:** the fact of the last event | −43.7 | −13.7 | −11.7 | −43.0 | −31.0 |
| both right | −23.8 | +2.2 | +3.2 | −20.4 | −12.8 |

H × E averages over all pairs of an untouched and a changed fact in a document. It is not the sampled-pair score of the earlier study.

- **Five different facts:** R leads on H × E at every seed, by 15.9 points over C [15.5, 16.4], 12.2 over RMT-1 [11.7, 12.7], 4.3 over the fixed blend [3.9, 4.8] and 1.5 over the gated one [1.0, 2.0].
- **One fact five times:** R is behind every arm on the last value, by 33.6 points against C [−34.5, −32.7], 39.3 against RMT-1 [−40.2, −38.4], 14.1 against the fixed blend [−14.9, −13.3] and 5.3 against the gated one [−6.0, −4.5].
- **Keeping and replacing pull against each other.** The arms that keep the untouched facts best, R and the two blends, lose most when one fact changes again and again. The gate, trained on the same examples, has not learned a way around this.

### The predictions

| # | Prediction | Outcome on the test sets |
|---|---|---|
| 1 | R above C on MultiWOZ | Yes, +3.1 [2.3, 3.8] |
| 2 | R above C on SGD, by less | Yes, +1.1 [0.8, 1.3], but at seed 17 by 0.1 only |
| 3 | The gain is in the kept fields, not in the new ones | Yes. Kept +2.3 and +1.9, new −0.7 and −3.0 |
| 4 | R below C on values that change | Yes, −5.7 and −3.0 |
| 5 | R above the fixed blend on both | Half. +1.7 on MultiWOZ, but −1.2 on SGD, at every seed |
| 6 | Gated blend and RMT-1: open | R is behind the gated blend and ahead of RMT-1, on both |
| 7 | Series, five different facts: R highest | Yes, at every seed |
| 8 | Series, one fact five times: R loses most against five facts | Half. It loses 30.0, 32.0 and 12.7 points more than C, RMT-1 and the fixed blend, but the gated blend loses as much (−0.8 [−1.7, 0.2]) |

## 3. A closer look, after the test

These numbers were not planned. They come from [exploratory.md](exploratory.md) and change no score.

- **How much depends on the training run?** The intervals above hold for these trained models. If the three seeds are taken as a sample of possible training runs, the 95% interval for R − C is [0.7, 5.5] on MultiWOZ and [−1.9, 4.0] on SGD. So with other seeds the lead on SGD could be gone.
  The deficit against the gated blend is steadier: [−1.1, −0.5] and [−3.3, −0.7]. The gated blend is also the only arm whose lead over C stays above zero on both sets in this view. It is +3.9 points on MultiWOZ [3.1, 4.7] and +3.0 on SGD [2.8, 3.3], and [1.4, 6.5] and [0.4, 5.6] over seeds.
- **New values get harder for R as a dialogue goes on.** In the turn that brings a value for the first time, R − C on MultiWOZ is +0.9 points [0.3, 1.6] at turn 1 and −4.9 [−7.2, −2.5] at turns 7 to 10. On SGD it is −1.1 [−1.7, −0.5] and, from turn 11 on, −3.7 [−4.6, −2.7]. The development sets show the same trend.
- **A small share of the latest write does not explain this.** R adds each update to a sum that grows. The share of the latest write in the vector falls from 46 to 12% over seven writes on MultiWOZ and from 75 to 26% on SGD, in C only to 33 and 60%. But in the gated blend it falls as far as in R, to 8 and 25%, and this arm writes
  new values better than R. What the gate adds is a direct way to decide, for every coordinate, how much of the old vector stays. Whether this makes the difference was not tested.
- **What the gate has learned.** It keeps 53% of the old vector at the first write and 83% at the seventh on MultiWOZ, 44 and 80% on SGD. So it starts as an average and keeps more with every write. After seven writes 15 and 9% of a stored vector are still there directly, in the fixed blend 0.8%.

## 4. Limits

- **Training may be too short.** All 30 dialogue runs were best after the last of the three epochs. C and RMT-1 were catching up: from the second to the third epoch the lead of R over C on the development sets went from 4.4 to 3.0 points (MultiWOZ) and from 5.3 to 3.6 (SGD). Longer training was not tested.
- **Three seeds and one model.** Everything here is GPT-2 small.
- **Dialogues contain reminders.** A value that is kept may be said again later. Only the Series tests keeping without that.
- **The Series starts from a shared warm-up with one slot.** An untrained update of R keeps more of it than one of C, so the Series compares the rules from this start and not in general.
- **The gated blend is a little larger.** The fixed blend is not, and it is still ahead of R on SGD.

## 5. Published scores, for orientation only

Published systems see the dialogue history or their own earlier answers at every turn. Their scores show what one vector costs, not how good an update rule is.

| | JGA, % |
|---|---|
| MultiWOZ 2.4, [list of the dataset's authors](https://github.com/smartyfh/MultiWOZ2.4/tree/6807c1d85f547fcaae10494d26991d2d37c90a63) | from 55.05 (TRADE) over 66.78 (SOM-DST) to 80.10 (MetaASSIST with STAR) |
| SGD test set, [overview of the challenge](https://arxiv.org/abs/2002.01359), table 3 | 25.37 (baseline) and 86.53 (best entry). Seen services 41.25 and 92.41, unseen ones 20.00 and 84.56 |

No published result with one vector as the only memory was found, so none could replace a run. All five arms were trained here.

## 6. Runs, checks and files

- **Cells.** All 45 have run, none is missing. 39 runs are new. C and R of the Series are the six models of the earlier study, scored on new documents.
- **Checks before the test,** on the trained models of every seed: alignment with the releases, no leakage from later turns, one write for turns with two services, blends with full weight on the new vector equal to C, and paired events in the Series ([seed 17](checks.json), [29](checks_29.json), [43](checks_43.json)).
- **Scores.** The official SGD program gives exactly our score for all 15 SGD runs. A separate program that reads the released files and the saved answers confirms all 1,188 rows of the test and the [validation report](val/report.md). Its intervals come from its own random draws and differ by at most 3.2% of their width.
- **Answers.** At most 33 of 267,684 answers of a run were cut off at 32 tokens, and at most 2 were malformed. They count as they are.
- **Cost.** The 39 new runs add up to 34.8 hours of training, three side by side on one RTX 4090. A run takes about 0.6 hours on MultiWOZ, 1.3 to 1.7 on SGD and 0.4 to 0.5 on the Series. The writer reads 41.5 tokens per later turn on MultiWOZ and 32.5 on SGD, with RMT-1 one more.
- **Files.** `test/` and `val/` hold the reports, every number as CSV, and the answers of all runs with the IDs of the releases. The commands are in the [README](../../../README.md#study-3-online-state-tracking).
