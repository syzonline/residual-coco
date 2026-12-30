# Online state tracking with one vector: design

Written on 2026-12-29, before the first run. The task is specified in [03-Residual-Coconut-Online-Memory.md](../../../03-Residual-Coconut-Online-Memory.md). The branch starts from `81e3b72`, where the earlier study ended ([summary](../SUMMARY.md)).

**Question.** One vector follows a whole dialogue and nothing is ever read again. Does Residual Coconut (R) track the dialogue state better than Coconut (C) and three other update rules, when new information arrives and earlier constraints stay valid?

Both dialogue benchmarks are used as **one-vector streaming adaptations**. The model never sees the dialogue history or its own earlier answers, so the scores cannot be compared with published ones.

## Predictions

| # | Contrast | Measure | Prediction | Reason |
|---|---|---|---|---|
| 1 | R − C | JGA, all test turns of MultiWOZ 2.4 | R higher | A turn has 5.7 filled fields on average, and only 1.1 of them are new. C has to write all others again at every turn. R only adds to them |
| 2 | R − C | JGA, all test frames of SGD | R higher, by less | Only 3.2 filled fields per frame, and three of four test frames belong to services that are not in the training data |
| 3 | R − C | Turns that keep and fill fields and do nothing else | The gain is in the kept fields, not in the new ones | In the Series, R kept more and wrote no better |
| 4 | R − C | Fields whose value changes | R lower | R cancels the old value inside a sum. In the Series it often returned an earlier value |
| 5 | R − fixed blend | Both JGA | R higher | The blend halves the share of an old value with every write. After five writes 3% is left |
| 6 | R − gated blend, R − RMT-1 | Both JGA | Open | The gate can learn to keep single coordinates. RMT-1 reads the old vector before the event |
| 7 | R against the other four | Series, five different facts change | R highest | The same as 3 |
| 8 | R against the other four | Series, one fact changes five times | R loses most compared with five different changes | The same as 4 |

A prediction counts as supported if the paired 95% interval excludes zero and every seed has the same sign. The brief's decision rule for the overall claim is stricter: R has to gain on **both** full test scores at every seed, with both intervals above zero. Series and subset gains cannot establish an overall improvement.

## What the writer and the reader get

```
write at turn 1      User: <U_1><bot>
write at turn t > 1  System: <S_(t-1)>                 one forward pass over this text and the stored vector,
                     User: <U_t>                       positions start at zero, no KV cache is kept
question, MultiWOZ   <vector><eot>hotel: price range
                     Answer:
question, SGD        <vector><eot>Restaurants_2: Price range for the restaurant
                     Answer:
answer               " <value>" and the end-of-text token
```

- One write per user turn, also if the turn has several services. All its questions are read from copies of the one vector and cannot change it.
- The reply S_t enters with the write of turn t+1. Metadata, dialogue acts, API results, service names, labels and predictions never reach the writer.
- Utterances keep their case. White space is collapsed.
- The answer is decoded greedily up to 32 tokens. The longest reference has 21, so none is out of reach. An answer that is empty or contains a line break counts as malformed, one without an end within 32 tokens as truncated. Both are scored as they are and reported.

## MultiWOZ 2.4

Each user turn is paired with the state in the metadata of the system turn after it, whose text is not used before the next write. All 30 fields are asked at every turn:

| Domain | From `semi` | From `book` | Fields |
|---|---|---|---|
| attraction | area, name, type | | 3 |
| hotel | area, internet, name, parking, pricerange, stars, type | day, people, stay | 10 |
| restaurant | area, food, name, pricerange | day, people, time | 7 |
| taxi | arriveBy, departure, destination, leaveAt | | 4 |
| train | arriveBy, day, departure, destination, leaveAt | people | 6 |

A question names the domain and the field in words: `pricerange` is "price range", `arriveBy` "arrive by", `leaveAt` "leave at", and a `book` field "booking day" and so on. `booked` is not used.

- **Normalization, the same for references and answers:** lower case and single spaces. Nothing else is corrected.
- **No value:** empty, missing, `not mentioned` and `none` all become the answer `none`. `dontcare` stays a value.
- **Alternatives:** `|`, `<` and `>` separate accepted values, as in the authors' own script. The first one is the training target.
- **JGA:** the share of user turns with all 30 fields right. A field that should be `none` counts like any other.

## SGD (DSTC8)

- For every service in a user turn, the questions cover the required and optional slots of **all** its intents: "service name: slot description". Neither the active intent nor the filled slots are used to choose them.
- The first listed variant is the training target. All variants are kept for scoring. An answer that is exactly `none` is left out of the predicted state, any other one is passed on as a string.
- **JGA:** the official `get_average_and_joint_goal_accuracy` with fuzzy matching, averaged over user frames. A nearly right value of a free-text slot earns partial credit. `#ALL_SERVICES` comes first. A service is "seen" if it is in the training schema.
- [The official files](../../../third_party/README.md) are used unchanged. `scripts/check_sgd_scorer.py` runs the complete official program on our answers. On 12,536 frames with invented mistakes of every kind, 1,246 of them with partial credit, it agrees exactly with our scores.

| | MultiWOZ 2.4 train / dev / test | SGD train / dev / test |
|---|---|---|
| Dialogues | 8,438 / 1,000 / 1,000 | 16,142 / 2,482 / 4,201 |
| User turns, one write and one training episode each | 56,778 / 7,374 / 7,372 | 164,982 / 24,363 / 42,297 |
| Scored units (turns or frames) | 56,778 / 7,374 / 7,372 | 175,780 / 26,077 / 46,116 |
| Turns with two services | none | 10,798 / 1,714 / 3,819 |
| Questions | 1,703,340 / 221,220 / 221,160 | 1,098,615 / 151,724 / 267,684 |
| Most user turns of a dialogue | 22 / 17 / 18 | 25 / 29 / 25 |
| JGA of the answer `none` everywhere, percent | 4.3 / 1.3 / 1.5 | 5.9 / 6.9 / 7.8 |

**Oddities of the releases, left as they are.** Three MultiWOZ dialogues have a system text in the place of a user turn (`SNG1213`, `PMUL0382`, `PMUL0237`). `book people` of a train is missing in 461 training turns, which makes it `none`. One value is spelled `nstaot mentioned` three times in training. In the SGD development set, 249 values of `subtitle_language` are the word `None`. Our answer for "no value" is `none` in lower case, so the two stay apart, but no arm can be expected to learn the difference.

## The five arms

N is the final LayerNorm, s the raw state, x = N(s), z the last output before that norm, p the position embedding added to the last input, e the text of the turn.

| Arm | Update | Stored vector | Reader gets | Added |
|---|---|---|---|---|
| Coconut | run [e, x], s' = z | s | N(s) | |
| **Residual Coconut** | run [e, x], s' = s + (z − x − p) | s | N(s) | |
| Online RMT-1 | run [x, e, x], s' = z | s | N(s) | one input token per write |
| Gated blend | run [e, u], v = N(z), g = sigmoid(W[u, v] + b), u' = (1−g)u + g v | u | u | 1,180,416 parameters |
| Fixed blend | the same with g = 0.5 | u | u | |

The first vector is the same for all: s₁ from the first utterance, or u₁ = N(s₁). W and b start at zero, so the gated blend begins as the fixed one. The stored vector is always FP32 with 768 numbers.

## Training and selection

Everything in this section is the same for all five arms. No setting was chosen for one of them.

- **Recipe of the brief:** pretrained GPT-2 small without a warm-up for the dialogues, all weights trained, three epochs, 64 prefixes per update, AdamW at 1e-4, 5% warm-up, clipping at 1. Seeds 17, 29 and 43. The seed fixes the order of the examples.
- **One episode per user turn.** Its loss is read after its last write only. Every question of a turn has the same weight, and the sum is divided as in the earlier studies. The gradient goes back through all writes.
- **Prefixes of different length.** The brief groups micro-batches by the number of writes. Here the prefixes of a batch are written together, and each one leaves after its own last write. The loss and the gradient are the same as with separate groups, which a test compares, but the batch needs as many passes as its longest prefix has turns, not the sum over all lengths.
- **Memory.** A batch is split if its writer holds more than 24,000 padded tokens, and questions are read in parts of 6,144. Both change memory use only.
- **Kernel.** The dialogue runs compute GPT-2's activation in one fused kernel instead of four operations. The formula is the same, and the largest difference in FP32 is 2.4e-7. It needs half of the memory.
- **Precision:** FP32 weights with BF16 autocast on an RTX 4090. The Series runs of C and R at seed 43 exist already and were trained in FP32 on another GPU, so the three new arms use FP32 at this seed as well.
- **Selection:** JGA on the full development set after each epoch, then lower answer NLL per token, then the earlier epoch.

## Series

The three new arms are trained like C and R before: `configs/recall_series.yaml`, six slots, the warm-up of the seed that all arms share, the same batches. C and R are the finished models of the earlier study. The warm-up was trained with one slot, where all rules are the same model. An untrained update of R keeps more of it than one of C ([earlier design](../DESIGN.md#what-the-start-can-do-before-any-transition-is-trained)), so the Series compares the rules from this start and not in general.

6,000 new documents (seed 20261230, 2,000 each with 6, 8 and 16 facts) share none with any earlier split. Every arm is scored on them twice with the same weights:

1. **Five different facts change.** All facts are asked for. H is the accuracy on the untouched ones, E on the changed ones. The score is H × E per document, averaged within each load and then over the loads. It is the chance that a random untouched and a random changed fact are both right. The sampled-pair score of the earlier study is a different number.
2. **One fact changes five times**, to the same five values in the same order, so the last event is the same. Both conditions are asked for the untouched fact `a` and for the fact of the last event. Reported: both right, the last fact alone, and the paired difference between the conditions.

## Diagnostics on the dialogues

A turn (or a frame, against the last frame of the same service) **qualifies** if it keeps at least one filled field, fills at least one that never had a value, and changes nothing else. Two values are the same if they share a spelling after lower case and single spaces. On the SGD development set this gives 26,077 frames in 2,482 dialogues, 7,764 of them qualifying, exactly the numbers in the brief.

| Subset, test set | MultiWOZ 2.4 | SGD |
|---|---|---|
| Qualifying turns or frames | 3,476 in 987 dialogues | 13,511 in 3,971 dialogues |
| Fields that keep their value, all turns | 33,764 | 113,817 |
| Fields that get a value for the first time | 8,078 | 32,788 |
| Filled fields whose value changes | 459 | 2,471 |

Reported for the qualifying subset: JGA, the score of the kept fields and of the new ones, each averaged within a turn first. For all turns with a changed value: the score of the changed fields, also averaged within the turn first. A kept value may be repeated in the input, so only the Series tests keeping without reminders.

Two further slices are for analysis only: JGA by the number of the user turn, and the score of filled fields by age, the number of writes since the value was set.

## Statistics

Differences are R minus the other arm, in percentage points, for each seed and as the mean over seeds. For the 95% intervals, whole dialogues are drawn 10,000 times with replacement, or documents within each load for the Series. All arms, seeds and conditions of a dialogue or document stay together, and each score is computed again for each draw. The intervals hold for the trained seeds. They do not include the variation between seeds.

## Published scores

The brief and the user allow published results to replace a baseline. A search found none with one vector as the only memory, so all five arms are trained here. The report quotes published full-history scores for orientation, marked as such.

## Order of work

1. Validation runs of all arms with seed 17.
2. Checks on the real data and the trained models: alignment with the releases, no leakage from later turns, one write for turns with two services, both scorers, the blends with all weight on the new vector, and the paired events of the Series (`scripts/check_online.py`).
3. Settings are frozen. Seeds 29 and 43.
4. Once every epoch is chosen, the test sets.

Every later change is recorded below.

## Changes after the first run

**Products of FP32 runs, 2026-12-29, before seeds 29 and 43.** The training program switched on TF32, a faster product with fewer digits, for every run. In a BF16 run only the gate computes FP32 products, so no other arm was affected. But the switch had two consequences:

- The three new Series arms at seed 43 would have trained with TF32 products, although C and R of that seed were trained in FP32.
- The gated blend was trained and selected with TF32 products and then scored without them. On the MultiWOZ validation set this gave 37.13% instead of 37.09% at seed 17. The other four arms repeat the score and the loss of their chosen epoch to the last digit.

TF32 is now on in BF16 runs and off in FP32 runs, in training and in scoring. The training of BF16 runs does not change, so every finished run stays. Only the validation answers of the gated blend at seed 17 are computed again. The checks now also require that the saved answers of every arm reproduce the score and the loss that chose its epoch.

**A tolerance of 1e-7 for the loss in that check, 2026-12-29, before seeds 29 and 43.** The first run of the checks stopped at two SGD arms whose loss differed by up to 7e-10. The GPU adds the token losses of an answer in no fixed order, which now and then moves the fourth decimal of one row. Memories, token losses, answers and scores have the same bits in every repetition, and scores and counts still have to be equal. The wrong products above shift the loss by 7e-7 and more.

**Settings frozen, 2026-12-29, after the validation runs of seed 17.** All checks pass on the trained models of that seed ([checks.json](checks.json)). The gated blend, scored again, now repeats the score and the loss of its chosen epoch on both dialogue sets. No setting, parser or scorer changes from here on. The models of seeds 29 and 43 get the same checks. The test sets are scored after that, once, for all 45 runs together. The test report and a second count of it by separate code were tried on invented answers before.

**One more table in the report, 2026-12-29, while seeds 29 and 43 were training.** For filled fields the report also counts what was answered: the right value, an earlier value of the same field, nothing, or something else. The validation answers of seed 17 suggested it. When an SGD value changed, R returned an earlier one in 13.8% of the cases, the other arms in 6.3 to 6.9%. The table reads saved answers. It changes no score and no decision.

**Test, 2026-12-29.** The same checks pass with the models of seeds 29 and 43 ([checks_29.json](checks_29.json), [checks_43.json](checks_43.json)). The chosen epochs of all 45 runs were then written down with their checksums, and only after that the test sets were scored, once. Nothing was changed in between. The results are in [SUMMARY.md](SUMMARY.md).

**Exploratory numbers, 2026-12-29, after the test.** `scripts/explore_online.py` looks at three questions that came up while reading the test results: how much the differences depend on the training run, how well new values are written late in a dialogue, and which share of the vector comes from the latest write. They had no predictions, are kept apart in [exploratory.md](exploratory.md) and change no score and no decision.

## Longer training: plan of 2026-12-29, written before its first run

**Why.** Three epochs do not settle the comparison. All 30 dialogue runs and 14 of the 15 Series runs were best after their last epoch, and on the development sets the lead of R over C was shrinking. The user asked for the full comparison at a length that a paper can report.

**What changes.** Every run trains for six epochs instead of three. This holds for all 45 cells: five arms, three seeds, both dialogue sets and the Series, where C and R are trained again as well. The learning rate is constant after the warm-up, and the warm-up keeps its number of updates. So the first three epochs of a run repeat the finished run with three epochs, and the development scores show whether they do.

**What stays.** Data, order of the examples, start weights, arms, reader, batch size, learning rate, choice of the epoch on the development set, scorers, intervals and decision rule. Nothing is tuned again, for any arm.

**What counts.**

- The test scores of the six-epoch models become the main result of the study, whatever they are. The three-epoch scores stay in the report as the shorter training.
- The decision rule of the brief is applied to the six-epoch scores.
- This is the second time that the test sets are scored. The new length comes from the development curves, but the test scores of the shorter training were known when it was set, and the report will say so. Nothing is chosen by a test score. The test sets are scored once more after all 45 epochs are chosen and all checks have passed.
- Six epochs are fixed. If many runs are again best after the last one, the report says that they may not be finished. Their optimizer states are kept, so the training could go on.

**Added to the report,** without a part in the decision: slot accuracy on MultiWOZ and the official average goal accuracy on SGD, which other work reports as well, the development scores by epoch, and for every main difference a t interval over the three seeds.

**Predictions for six epochs.** As before, one counts as supported if the paired interval excludes zero and every seed has the same sign.

| # | Contrast | Test, three epochs | Six epochs | Reason |
|---|---|---|---|---|
| 1 | R − C, MultiWOZ JGA | +3.1 | R higher, by less | C is catching up, but every write still replaces its vector |
| 2 | R − C, SGD JGA | +1.1 | Open | Small already, and very different between seeds |
| 3 | R − RMT-1, JGA | +3.7 / +1.6 | R higher on MultiWOZ, by less. Open on SGD | RMT-1 gained most in the last epoch |
| 4 | R − gated blend, JGA | −0.8 / −2.0 | R lower on both | The gate can keep and replace single coordinates |
| 5 | R − fixed blend, JGA | +1.7 / −1.2 | Same signs | No reason for a change |
| 6 | R − C, kept fields | +2.3 / +1.9 | R higher on both | Longer training does not change what the rule keeps |
| 7 | R − C, changed fields | −5.7 / −3.0 | R lower on both | The old value stays in the sum |
| 8 | Series, five different facts, H × E | R highest | R above C, RMT-1 and the fixed blend. Open against the gated blend | Only 1.5 points ahead of the gated blend |
| 9 | Series, one fact five times, last value | R lowest | R below C and RMT-1 | As 7 |

**Correction, 2026-12-29, minutes after the start: same seed, but not the same bits.** The first three epochs of a new run have the same batches in the same order and the same learning rates as the finished run, but they do not repeat it exactly. Already at update 20 the training losses are about 1% apart. The settings are the same. The reason is that the GPU adds up some gradients in no fixed order: the gradient of one batch, computed twice, has the same loss and differs by up to 0.4% in a tensor. In PyTorch's deterministic mode it is the same bit for bit. Adam makes such differences grow in the first updates, where it scales every weight's step to the same size. Nothing is changed because of this, since the finished runs were trained in the same way. The report will use it: a finished run and the first half of its new run show how far two trainings with the same seed lie apart.

## Two references: plan of 2026-12-29, written before their first run

**Why.** So far the five rules are only compared with each other. Two more models show what their scores mean: how much a memory is worth at all, and how much is lost because the history cannot be read again. The user agreed to them while the first of the 45 runs were training.

| Reference | What the writer gets at user turn t |
|---|---|
| `last_exchange` | Only the last exchange, `System: S_(t-1)` and `User: U_t`. This is the text that the five rules get at this turn |
| `whole_dialogue` | Everything said up to user turn t, one exchange per line pair, in a single pass |

**What they are.** Both write a new vector at every user turn and pass nothing on to the next one, so they have no update rule. Everything else is as for the five rules: the reader and its questions, the loss, the batches, seeds 17, 29 and 43, six epochs, learning rate and warm-up, the choice of the epoch on the development set, and the scorers. `whole_dialogue` also answers from a single vector. It is therefore the upper end for this reader, not a tracker that could be compared with published ones. The longest dialogue of both releases has 998 tokens, so nothing is cut off. The Series has no references: by its design, the last event says nothing about the untouched facts.

**What counts.** The 12 runs start after the 45. The test sets are still scored in one pass, which now waits until the epoch of all 57 runs is chosen and all checks have passed. The references have no part in the decision rule, and no setting of the five rules depends on them. The report shows them beside the rules, and how far each rule gets in test JGA on the way from `last_exchange` (0%) to `whole_dialogue` (100%).

**Predictions,** with the same meaning of supported as above.

| # | Contrast | Six epochs | Reason |
|---|---|---|---|
| 10 | R − last exchange, JGA | R higher on both | Most values were said before the last exchange |
| 11 | R − whole dialogue, JGA | R lower on both | R has to carry every value through all later writes |
| 12 | R − last exchange, changed fields | R lower on both | No old value competes with the new one |
