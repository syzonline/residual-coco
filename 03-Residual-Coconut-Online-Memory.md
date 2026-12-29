# Study 03 — Residual Coconut for online state tracking

Implement this study on [`syzonline/residual-coco`, branch `experiment/restricted-recall`](https://github.com/syzonline/residual-coco/tree/experiment/restricted-recall). Use the current checkout or clone that branch. Read `results/recall/DESIGN.md` and the [existing results](https://github.com/syzonline/residual-coco/blob/81e3b72295a6b31ce812a1b328b5230856d1583f/results/recall/SUMMARY.md). Preserve prior runs. Deliver runnable code, run the experiments resources permit and identify any unrun cells.

**Question.** With one persistent vector and no history replay, does Residual Coconut improve dialogue state tracking when new information arrives and earlier constraints remain valid?

The original [Series comparison](https://github.com/syzonline/residual-coco/tree/81e3b72295a6b31ce812a1b328b5230856d1583f/results/recall/series/test) motivates both a prediction and a failure case. Residual Coconut (R) beat Coconut (C) by 15.86 percentage points on the sampled joint score after five distinct edits. It trailed C by 34.41 points on the latest value after five edits to one key. Measure both retention and writing.

| Experiment | Role | Headline measure |
|---|---|---|
| MultiWOZ 2.4 | External benchmark | Joint goal accuracy (JGA) over **all test turns** |
| Schema-Guided Dialogue (SGD) | Independent external benchmark | Official JGA over **all test user frames** |
| Series | In-house controlled experiment | Joint success on distinct edits and latest-value loss under repeated edits |

Keep the external scores separate. Label both protocols as **one-vector streaming adaptations**. Preserve the official splits and scoring units. Use the full train, development and test sets for fitting, selection and reporting respectively. Reserve slices for analysis.

## 1. Shared streaming protocol

- Use GPT-2 small with full fine-tuning. Persist exactly **one FP32 vector of width 768 per dialogue**, including across service switches. Reset at dialogue boundaries. Discard all writer and reader KV caches between turns.
- Initialize from the first user utterance and the existing `<bot>` marker. At user turn `t > 1`, write only the preceding system utterance and current user utterance `[S_(t-1), U_t]` with speaker labels. Advance once per user turn, even when several services are active. The current reply `S_t` first enters at `t+1`.
- Keep queries, metadata, dialogue acts, API results, service IDs, belief labels and predictions out of the writer. After the write, fork independent field queries from the same memory. Each reader sees that vector and a fixed schema-based question. Reader outputs never modify memory.
- Use the existing LM head and answer-only cross-entropy through EOS. Retain the repository's per-episode query weighting. Use one deterministic training target per field and retain all annotated variants for scoring. Greedily decode up to 32 new tokens. Use explicit `none` for absent fields. Track malformed or truncated outputs and freeze parsing on validation.
- Use one training episode per user prefix with every required query. Group microbatches by actual prefix length `K=t`. Backpropagate through every write. At evaluation, stream each dialogue once. Padding creates no updates. Chunk reader queries as needed without changing loss weights or repeating writes.

## 2. External benchmarks

### MultiWOZ 2.4

Use the [complete release](https://raw.githubusercontent.com/smartyfh/MultiWOZ2.4/6807c1d85f547fcaae10494d26991d2d37c90a63/data/MULTIWOZ2.4.zip) and [official split lists](https://github.com/smartyfh/MultiWOZ2.4/blob/6807c1d85f547fcaae10494d26991d2d37c90a63/split.py). Pair each user utterance with the full belief state in the following system turn's metadata. Keep its text out of that write.

Query all 30 fields on every turn across attraction (3), hotel (10), restaurant (7), taxi (4) and train (6). Extract `semi` and tracked `book` fields, excluding `booked`. Freeze and publish the field mapping and normalization. Map empty, missing and `not mentioned` to `none`. Preserve `dontcare`. Use the same casing and whitespace rules for both sides. Match the single decoded answer to any accepted reference variant.

Compute [all-turn JGA](https://aclanthology.org/2022.sigdial-1.34/) as the fraction of user turns with all 30 fields correct, including absent fields. A spurious field fails the turn.

### SGD / DSTC8

Use the [original train, dev and test files](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/tree/e852981ae34990f4358979625854259302feaa78) and each split's `schema.json`. Follow the [challenge format](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/blob/e852981ae34990f4358979625854259302feaa78/dstc8.md).

- For each supplied user frame, give the reader the service name and field description. Query the union of required and optional slots across **all** intents of that service. Never select fields from the gold intent or filled-slot list. All frames in a turn share the one write.
- Supervise `frame.state.slot_values`. Use the first listed variant for training and `none` for an absent slot. For scoring, omit predicted `none` fields and emit one string in a list per predicted active slot. Preserve all reference aliases. Match predictions by dialogue ID, turn index and service. Include empty states.
- Use the official [goal metric](https://github.com/google-research/google-research/blob/5b09c22d73a9d35eb6c5d2a99b95677a45053466/schema_guided_dst/metrics.py) and [aggregation](https://github.com/google-research/google-research/blob/5b09c22d73a9d35eb6c5d2a99b95677a45053466/schema_guided_dst/evaluate.py). Call `get_average_and_joint_goal_accuracy` with `use_fuzzy_match=True` and average the joint score across user frames (`joint_acc_across_turn=False`). Preserve partial credit for non-categorical values. Report `#ALL_SERVICES` first and break out seen and unseen services by training-schema membership. Keep intent and request prediction outside scope.

### Prespecified diagnostics on both datasets

After scoring, identify turns or frames that **retain at least one populated field, fill at least one never-filled field, and make no other change**. Use the previous full state for MultiWOZ and the last observed frame of the same service for SGD. Track prior occupancy throughout the dialogue. On SGD, compare aliases after lowercasing and collapsing whitespace. A nonempty intersection counts as unchanged.

Report the subset size, dialogue count, JGA and separate scores for retained and newly filled fields. Average within each turn or frame first. Also report accuracy on changed values of already populated fields wherever they occur. A retained value may be repeated in the input. Use Series to test retention without reminders.

As a parsing check, the pinned SGD development data yielded 26,077 user frames across 2,482 dialogues, including 7,764 qualifying frames. Investigate discrepancies in grouping or alias handling before training.

## 3. Core baselines and ablations

Use these five arms on all three tasks. Share initial backbone weights, document encoding, reader, training examples, order and optimizer schedule within each task and seed. Record added parameters and writer token counts.

Let `N` be the final LayerNorm, `s` the raw state, `x = N(s)`, `z` the last pre-final-norm output, and `p` the position embedding added to the final input vector. Use the existing FP32 `rollout.next_state` for C and R.

| Arm | Update for event e | Comparison |
|---|---|---|
| Coconut | Run `[e, x]`, set `s_next = z` | Remove the raw cross-step carry |
| **Residual Coconut** | Run `[e, x]`, set `s_next = s + (z - x - p)` | Proposed rule |
| Online RMT-1 | Run `[x, e, x]`, set `s_next = z` | [Recurrent read/write memory](https://arxiv.org/pdf/2207.06881) with one extra token per update |
| Gated blend | `g = sigmoid(W concat(u,v) + b)`, `u_next = (1-g)*u + g*v` | Learn per-coordinate retention, initializing W and b to zero |
| Fixed blend | Same blend with `g = 0.5` in training and evaluation | Test [ordinary smoothing](https://arxiv.org/html/2506.08552v2) without a learned gate |

C, R and RMT-1 store only `s` and expose `N(s)` to the reader. The blends store only `u`. Initialize `u = N(s1)`, run `[e, u]` and set `v = N(z)`. Feed the blend directly to the next write and reader without a second normalization. Forcing `g = 1` must reproduce C at identical weights in evaluation mode.

## 4. Series — paired edit ablation

Keep the `configs/recall_series.yaml` training mixture, seed-specific shared warm-up, six slots and original validation selection. Reuse compatible checkpoints. Retain scheduled empty transitions in training. Use the same trained weights for both test conditions.

Generate a fresh held-out set with `series_row`, NumPy seed `20261230`, 2,000 documents per load (6, 8, 16), balanced `first` and signatures disjoint from existing splits.

1. **Distinct keys.** Call `series_episode(..., n=5, again=False, asked=list(range(load)))`. Query every key independently. For each document compute accuracy H on untouched keys and E on edited keys. Average **H × E per document** within load, then equally across loads. This equals the success rate over all pairs of one untouched and one edited key. Label it separately from the original sampled-pair score. Show H, E and fifth-write accuracy.
2. **Repeated key.** Switch to `again=True` on the same rows. Hold the document, five incoming values, final event and questions fixed. In both conditions ask for `row["a"]` and `row["changed"][-1]` by key. Match by key ID when reusing the all-key predictions. Report fixed-pair joint accuracy and the last key's accuracy in each condition, plus the paired repeated-minus-distinct difference. No retraining.

## 5. Execution and reporting

- Extend `recall/model.py`, `recall/runs.py` and the existing data, training and evaluation paths. Reuse `Episode`, `Query` and `Memory.take`. Register new `state` arms with their own transitions. The existing `vectors/rmt` rejects events. Include the gate in training and checkpoint loading. Keep prior configurations intact.
- Train separately with seeds **17, 29, 43** (45 combinations including reused checkpoints). For both external datasets start from pretrained GPT-2 without synthetic warm-up. Follow `configs/recall.yaml` for three epochs, effective batch 64 prefixes, AdamW at 1e-4, 5% warm-up and gradient clipping at 1. Select by each dataset's full development JGA, then lower answer NLL, then earlier epoch.
- Start with validation runs for seed 17. Check turn alignment, absence of future leakage, one write for multi-service turns, scorer parity, blend equivalence and paired final events. Freeze settings and select all checkpoints before testing. Provide single-GPU commands for preparation, training, testing and reporting.
- Save per-example predictions and IDs under `results/recall/online_memory/`. Produce one main table for the two external JGAs, one dialogue breakdown and one Series table. Show each seed and mean R-minus-comparator differences in percentage points. For paired 95% intervals, draw 10,000 bootstrap samples of whole dialogues for each external dataset and documents stratified by load for Series. Keep arms, seeds and paired conditions together. Recompute each benchmark's aggregate per draw. These intervals condition on the trained seeds.

**Decision rule.** Claim a consistent advantage over a named comparator across benchmarks only if R gains on both full test scores at every seed and both paired 95% intervals for the mean differences exclude zero. Otherwise report the supported dataset or subset explicitly. Report losses on new or revised values. Series and subset gains cannot establish an overall benchmark improvement.
