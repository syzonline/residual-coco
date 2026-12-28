# Residual Coconut 02 | Single-hop recall with restricted access to history

**Standalone implementation brief for a coding agent**  
**Repository** [syzonline/residual-coco](https://github.com/syzonline/residual-coco) · **Reference revision** [965f453](https://github.com/syzonline/residual-coco/tree/965f453d017ae6e7c5e6fe09364a3b3dfce8ecb1)  
**Primary experiment** GPT-2 small · delayed key–value recall · one-vector memory · fixed residual rules

## 1. Assignment and research claim

Work as the research engineer responsible for a complete, runnable extension. Build the data generators and adapters, model paths, matched training, interventions, scoring, plots and report. Inspect the repository first, write a short design review, then implement and run the highest-priority matched experiments that fit the available allocation. A fresh clone is sufficient. No other prompt, experimental branch, GSM8K weights or private dataset is a prerequisite.

**Question.** When the next query requires only one lookup, does carrying the unnormalized latent state help preserve an earlier fact through subsequent computation? Does the same carry make it harder to replace an obsolete fact while preserving another one?

In the original GPT-2 study, R beat C at an early two-slot exit, 18.6% versus 10.0%, and scored 21.8% versus 23.2% with six slots. These are single-seed validation observations. The original Qwen study showed that a model can answer while ignoring the slots. Neither result establishes a memory benefit. Read the [historical summary](https://github.com/syzonline/residual-coco/blob/965f453d017ae6e7c5e6fe09364a3b3dfce8ecb1/results/SUMMARY.md).

Separate three outcomes throughout the project.

- **Preservation** means a later, previously hidden query can recover a fact after the source disappears.
- **Updating** means the prediction tracks a newly assigned value, while unrelated facts remain available.
- **Utility in the original architecture** requires a gain when the usual full context remains available. A gain confined to a one-vector bottleneck has a narrower interpretation.

### Working copy and housekeeping

If a working copy is already provided, inspect it in place. Otherwise start independently.

```bash
git clone https://github.com/syzonline/residual-coco.git residual-coco-recall
cd residual-coco-recall
git switch -c experiment/restricted-recall
git status --short
git rev-parse HEAD
```

Record the actual base revision and reconcile newer code if needed. Read local instructions, `README.md`, `results/SUMMARY.md`, `backbone.py`, `rollout.py`, `checkpoints.py`, `data.py`, `train.py`, `evaluate.py` and `tests/test_checks.py`. Keep a short link to the legacy study. Preserve tracked historical reports, working model and data assets, other branches and user changes. Isolate this suite from old loaders, run names and generated outputs. Remove obsolete imports or duplication you create, without sweeping the project or deleting previous experiments. Keep shared locations such as `/yuntao229/Models` and `/yuntao229/Datasets` read-only. Work locally unless asked to publish.

## 2. Define the experiment before writing the trainer

### 2.1 Separate writing, transitions and reading

Use a decoder-only GPT-2 small. First encode a document $D$ and `<bot>`. The pre-final-LayerNorm state of `<bot>` is $s_1$. Only an explicitly declared cue may identify a target before the write. The normal query $Q$ arrives **after** the memory has been formed. Let $E_t$ denote an optional new record delivered at one specific transition.

$$
s_1=\operatorname{Encode}(D),\qquad
s_{t+1}=F_\theta(s_t,E_t),\qquad
\hat Y=\operatorname{Read}(M_K,Q).
$$

$M_K$ is defined separately for each access condition below. Design a `write` function whose ordinary call signature has no query or answer input. Allow a cue or event as explicit fields. A single write must support independent queries. Start each query branch from the same unmodified memory. Never feed one answer into the next question.

### 2.2 Use the native carry rules

Reuse `Backbone.run`, `GPT2Backbone.added`, `LatentReasoner.read` and the pure transition arithmetic in `rollout.py` wherever appropriate. Hook the raw output before the final norm. Preserve the learned GPT-2 position embedding and native LayerNorm including its bias.

$$
x_t=N(s_t),\qquad \Delta_t=z_t-x_t-p_t,\qquad
s_{t+1}=z_t+\alpha_t(s_t-x_t-p_t).
$$

Here $z_t$ is the raw output at the latent position and $p_t$ is its actual learned position embedding in that forward pass. The coefficient depends only on the one-based transition $t$. Keep gradients through the writer and every allowed path, external state additions in FP32 and dropout off.

| Method | Rule | Purpose |
|---|---|---|
| `coconut` | Return $z_t$ | C, full normalized feedback |
| `residual` | Return $s_t+\Delta_t$ | R, full raw carry |
| `residual_step_decay` | $\alpha_t=0.5^{t-1}$ | Reduce the raw carry coefficient on later transitions |
| `residual_first` | $\alpha_1=1$, then zero | Small ablation for a first-step effect |
| `identity` | $s_{t+1}=s_t$ | Pure preservation control |

Implement First and StepDecay here if absent. If already available, reuse them. `residual_first_short` is a different pre-existing rule. Keep coefficients fixed across all training epochs. No training-progress schedule, adaptive norm gate, trainable gate or auxiliary supervision belongs in the primary experiment.

$K$ counts the latent inputs $x_1,\ldots,x_K$. There are $K-1$ transitions. At identical weights C and R coincide at $K=1$, and R, First and StepDecay coincide through $K=2$. Use $K=1$ to measure initial encoding availability. A memory carrying $m$ vectors, a rollout consuming $K$ positions and a gradient writer taking $J$ inner steps represent three separate budgets.

### 2.3 Implement three access conditions

Train and evaluate under the same access rule. Give the conditions explicit names in configs, output paths, tables and predictions. Changing masks only at test time is a separate intervention.

| ID | What can a latent position see? | What reaches the query and answer? | Interpretation |
|---|---|---|---|
| `full` | Document, earlier positions, allowed events | All retained KV and latent KV | Ordinary full-access control with delayed query |
| `slot_kv` | Same writing path as `full` | Only the $K$ latent KV positions from each layer, plus the new reader tokens | Distributed memory without direct source retrieval at readout |
| `state` | After `<bot>`, only the current latent input and an optional event for this transition | One vector $x_K$ passed into a fresh reader | Strict test of the cross-step channel |

**Full.** Use the growing source and latent cache from the original code. At completion append `<eot>`, the query, the answer delimiter and the generated answer. This preserves full access but changes question timing relative to GSM8K. Include a conventional direct QA control that sees the same evidence and query without slots.

**Slot KV.** Let the writer attend to the document. Before appending even the first reader marker, gather the keys and values at the actual latent positions for every layer, or use a verified equivalent mask. Drop document, cue, `<bot>`, raw event tokens, padding and any other source-accessible delimiters. The reader may attend to the retained latent positions and its own causal prefix. Rebuild masks to match the cache. Track logical positions separately from compacted cache length. Match the full condition's reader positions for a given example. Use length-matched twins to rule out positional shortcuts. A final slot can reread the document while writing in this condition.

**State.** Compute $s_1$ once and discard every source KV including `<bot>`. For each of the first $K-1$ positions, start a new forward pass with an empty cache. Pass only $x_t$ or the current event tokens immediately followed by $x_t$. Keep the raw output at the latent position and discard the entire temporary cache. Carry only $s_{t+1}$. Consume $x_K$ exactly once as the first continuous input of a fresh reader, followed by `<eot>`, the query and answer delimiter. Use local position IDs starting at zero on each fresh pass. The latent position is zero without an event and equals the number of real event tokens with an event. The reader always starts at zero. Reset attention state, masks and position counters together. Never detach the retained vector in training.

```python
# Reference semantics for the strict state condition. All operations are batched.
s = encode_raw_bot(document_with_optional_cue)
for t in range(1, K):
    x = native_norm(s)
    z, p = fresh_forward_last_raw(event_at(t), x)
    s = shared_transition(rule, t, s, x, z, added=p)
memory = native_norm(s)                       # x_K, shape [batch, width]
for query in independent_queries:
    read_fresh(memory, query)                 # no document, event or old cache
```

Do not append $x_K$ to a writing cache and then consume it a second time in this path. Do not use the original `generate` unmodified. It currently starts generation at `<eot>` without a post-write query. A query token that sees the original document can leak the answer even when the answer token itself is masked.

A strict state transition with no event is a deliberate modification of Coconut. It can reward simple copying. Compare it against Identity, and use actual new events to test whether the model can update. The three modes differ in both access and memory capacity. For a clean readout comparison, additionally take the exact same trained `full` writer trajectory and evaluate full versus slot-only reader access, keeping positions fixed. Label that comparison as a test-time mask intervention.

For timed edits in `full` and `slot_kv`, append the event immediately before the designated latent input. Event tokens advance the actual position counter without advancing $t$. Track the latent indices explicitly. Taking the last $K$ cache columns is incorrect when an event is interleaved.

## 3. Datasets and causal controls

Build one structured episode representation. Keep `episode_id`, `group_id`, `split`, `task`, `document`, optional `cue`, ordered `events`, and a list of `queries` with their gold answers and roles. Keep target positions, edit labels, old values and twin IDs as evaluation metadata only. Synthetic records may be token IDs. Preserve original article and question IDs for natural data. Serialize the document and the reader suffix separately.

### Task 1 · Delayed random key–value recall

Base the controlled task on [GradMem, `3](https://arxiv.org/html/2603.13875v1) and [cued key–value recall, `3.4](https://arxiv.org/html/2611.40596v1). This is a short, single-token adaptation. Keep its scores separate from published datasets and from the original [MQAR protocol](https://github.com/HazyResearch/zoology).

1. Choose disjoint pools of 4,096 GPT-2 key IDs and 256 value IDs, excluding markers, delimiters, EOS and padding. Form records directly at the token-ID level. Never assume that a printable number or name is one GPT-2 token. Freeze the pools across splits and arms. Randomize the bindings from scratch in every episode. Use unique keys and distinct values within a document to make wrong-value attribution unambiguous.
2. Balance record count $N\in\{1,2,4,8,16,32\}$. Randomize record order and sample the queried key uniformly. Use equal-length records. Add a fixed-total-length variant in which independent filler replaces unused records, to separate interference from length. Keep all inputs within the model's actual position limit.
3. **Uncued** gives a neutral prefix, the records and `<bot>`. The query key first appears as a query after writing. **Cued** uses a matched-length prefix naming the target key before the records. Never reveal its value. Pair the two conditions on identical records and the same eventual query. Include a wrong-key cue for evaluation when $N>1$. For uncued runs, fork additional independent queries from the same write. Balance positions and count each source document once in aggregate estimates.
4. Generate 100,000 training episodes for the main synthetic task, balanced across cue conditions and loads, with disjoint random streams for train, validation and test. Use 500 validation and 2,000 test source documents per load, with matched variants. Save the generator settings and split seeds. Exclude duplicate full evaluation documents from training. Reuse exactly the same held-out groups for all arms and all model seeds.
5. Score greedy top-1 prediction of the first value token over the full LM vocabulary. Also record its NLL, per-position recall, cue effect, and the drop from $K=1$ to each later budget. A prediction outside the value pool is wrong. Never restrict generation to the values present in the document.

**Paired causal intervention.** For each selected uncued document, make a twin that changes only one target value to an unused value. Keep the query text and token lengths identical. Ask about both the changed key and an untouched key in separate reader calls. At fixed weights transplant the twin's $s_1$ into the original strict run, then recompute all later transitions. With identical non-memory inputs, the resulting logits must reproduce the donor's logits. This is an implementation check. The empirical outcome is whether both answers are correct in their respective worlds. Test whether the edited answer switches to the donor's value and the unrelated answer stays correct. Also replace the final memory with a whole unrelated memory of the same shape, and compare to the intact run. This is evidence of content use. In `full` mode the reader may still recover the original answer from the source.

### Task 2 · Preserve one binding while overwriting another

Use [CICM](https://github.com/JamesJunyuGuo/CICM) and [Why Edits Erase Untouched Facts](https://arxiv.org/abs/2612.13272) as design references. Implement a **new controlled synthetic task** first. An offline rewrite of a completed document cannot test online updating.

| Moment | Information supplied to the model |
|---|---|
| Document | A maps to 17, B to 35, C to 62, D to 41 |
| One transition, default $t=3$ at $K=6$ | B now maps to 89 |
| Query branch 1 | Ask for A. Correct answer is 17 |
| Query branch 2 | Ask for B. Correct answer is 89. Returning 35 is a stale-value error |

Use anonymous random token IDs in the real task. Both queries start from one final memory, with no knowledge of the other answer. No cue in this task. Use $N\in\{4,8,16\}$ and $K=6$ as the primary budget. Randomize which keys play A, B and C and where they occur. Balance transition indices 1, 3 and 5 in training. Evaluate each location on the same held-out documents and mark $t=3$ as primary. Every event appears only at the specified boundary. A later step in `state` cannot reread the event.

Construct matched worlds with the same input length and syntax.

- **Target edit** assigns a fresh value to B while A remains untouched.
- **Other-key edit** assigns the same fresh value to C while both A and B keep their original bindings. Ask the same questions as above. This catches a policy that blindly outputs the latest value.
- **Reaffirmation** repeats B's existing value. This controls for a target mention without a value change.
- **Untouched-fact twins** change the initial value of A only, followed by identical B edits. Require A to be recovered correctly in both worlds.

Use a separate 100,000-episode training stream and 500 validation / 2,000 test groups per load. Supervise a balanced mix of updated and preserved queries. If training on both questions together, average their losses per episode. Keep the query branches independent and training budgets matched. Include the same query roles under different event types. Reject a setup where the question's wording reveals whether its key was edited.

Report the following on the target-edit condition, with the two questions scored from one write.

$$
R_{\rm keep}=P(\hat A=A_{\rm old}),\quad
R_{\rm update}=P(\hat B=B_{\rm new}),\quad
R_{\rm stale}=P(\hat B=B_{\rm old}),\quad
R_{\rm joint}=P(\hat A=A_{\rm old}\ \land\ \hat B=B_{\rm new}).
$$

Break errors down into same-key old value, other-key value, and other prediction. Also report accuracy on the unchanged B in other-key edits, joint success across the two A worlds, and the fraction of changed predictions following an irrelevant edit. When difficulty is matched, higher keep accuracy accompanied by worse updating and more stale answers supports a trade-off in that setting. If both improve, report the improvement.

### Task 3 · Natural single-hop QA

**Core transfer experiment.** Use [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) and the [GradMem Short SQuAD setup](https://proceedings.mlr.press/v306/kuratov26a.html). Supply a reproducible preparation command for local official JSONs or a public dataset download. Use context offsets to locate the annotated answer span, never the first textual match of a repeated answer. Preserve all valid ground truths used for scoring.

| Variant | Construction | What it measures |
|---|---|---|
| `short_squad` | Extract the sentence containing the annotated span | Single-sentence memory under an oracle evidence selection |
| `short_squad_d2` | Add two similar-length distractor sentences without any accepted answer. Balance the evidence position | Interference under limited rereading |
| `squad_paragraph` | Entire original paragraph, with the question delayed | More realistic transfer without oracle sentence selection |

Keep questions requiring unavailable cross-sentence evidence out of the strictly single-hop analysis. The location of an answer span alone cannot prove single-sentence answerability. Document the filtering rule, audit a small random sample manually when possible, and label an unverified subset as answer-containing sentences. Start with short answers of 1–3 BPE tokens as a reported slice. Include the wider eligible set and disclose coverage. Sample distractors within the same split. Use the same evidence and ordering across models.

For a direct check against question-specific compression, take paragraphs with multiple questions having different answers and issue each query independently from a single write. Use normalized SQuAD EM and token F1, maximizing over valid references. Account for every excluded or truncated row.

**Counterfactual evaluation.** Provide an adapter for [Faithfulness-QA](https://github.com/qzhangFDU/faithfulness-qa-dataset). Pair `original_context` with `modified_context` under the same question, using `original_answer` and `faithful_answer` respectively. Report both EM values, their joint Pair-EM and the rate of giving the original value under edited evidence. Check that the answers differ after normalization and that each is supported in its own evidence.

The SQuAD part of this dataset comes from the original SQuAD training set. Join by original question ID and verify the document. Reserve entire source articles for counterfactual evaluation **before** training. For example, assign disjoint 80/10/10 article groups within SQuAD train for training, validation and counterfactual evaluation using a fixed seed. Use official SQuAD dev as a separate final ordinary QA evaluation. Quarantine unmatched pairs. Never mix the supplied sample-level counterfactual split with all of SQuAD train. An entity replacement tests context dependence, while Task 2 tests a real update arriving after encoding.

**Extensions.** Offer bAbI QA1 as a simple pipeline check. Add a separate adapter for CICM's published preference dialogues if available. Preserve their original chronology, report coverage and use the official scoring rules for the original protocol. Any shortened, segmented or reserialized version is an adaptation. If adding standard MQAR, preserve its native multi-query scoring in a separate table.

## 4. Baselines and fair comparisons

Implement the core controls with the same GPT-2 weights at initialization, tokenizer, answer interface, split IDs, optimizer budget and query order. Start from the pretrained GPT-2 checkpoint with the repository's deterministic marker initialization. Keep GSM8K fine-tuning and explicit reasoning warm-up out of this study. Train each method for the information interface on which it is evaluated.

| Control | Concrete configuration | Scope |
|---|---|---|
| Question only | Query and answer delimiter, no document, cue or event | Checks priors and generation bias |
| Full-context Direct | Document, any event in chronological order, query, answer. No slots | Checks whether the task is learnable without compression |
| Pause | A shared trainable placeholder at every slot, with the same positions and writer access | `full` and `slot_kv`. In `state` it cannot carry the source and serves only as a null check |
| Identity | Pass $s_1$ unchanged to the strict reader. Also evaluate the native one-slot exit | Checks whether additional transitions destroy information. An identity channel cannot incorporate edits |
| C, R, StepDecay, First | Use the rules in `2.2`. Report each at the same $K$ | Primary architecture comparison |
| Gist | Use $K$ learned compression positions, then allow only those per-layer KV positions to the reader | Compare with `slot_kv` using [gist masking](https://arxiv.org/abs/2304.08467). State whether positions share embeddings |
| Two-segment RMT | Encode the document with learned write positions, pass their final hidden vectors as continuous inputs to a fresh query segment | Main external baseline. Use $m=1$ against `state`, then $m=K$ as a wider reference |
| GradMem | Reuse the [official runner](https://github.com/yurakuratov/gradmem) for gradient writes, $J=1,5$ at the same $m$ where feasible | Extended comparison with a different write-compute budget |

Implement Gist and the two-segment forward writer within the shared task interface. If tied Gist and Pause under `slot_kv` are identical, run that condition once and label the equivalence. Check whether one-vector RMT reduces to a learned end-of-document token followed by the same fresh reader as the one-slot control. Avoid counting equivalent implementations as independent evidence. For RMT, document how the segment memory is initialized, written and read, following the [original method](https://arxiv.org/abs/2207.06881). For timed edits an external model must accept the event after the initial write to support an online comparison. Keep offline context baselines separate. Provide an optional, documented adapter or launch recipe for GradMem, keeping its gradient-based inner loop and meta-training semantics intact. Do not substitute repeated forward passes for gradient updates.

**Cost accounting.** Distinguish per-layer KV entries from final-layer vectors. Report source token count, number of backbone forwards and backwards, persistent memory passed to the reader in elements and bytes, training GPU-hours, peak allocated memory, write latency, read latency and latency per query for one versus multiple queries. Report the actual cache dtype. With GPT-2 multi-head attention a $K$-slot cache stores approximately $2LKd$ scalars per example for $L$ layers of width $d$, while a strict one-vector handoff stores $d$. Compare memory and compute separately.

**Published context for the agent.** [GradMem Table 1](https://arxiv.org/html/2603.13875v1) uses two-token keys and values, a small four-layer Llama and eight memory vectors. With five gradient writes its reported EM is 100.0%, 99.9%, 99.1% and 88.4% at 16, 32, 64 and 96 pairs respectively. Table 2 uses GPT-2 124M and 32 vectors for Short SQuAD. Treat these numbers as context for a different protocol. Do not copy published rows into the measured results.

## 5. Implementation plan and operating defaults

Use a small `recall/` package or equivalent focused modules. Maintain one training loop and one implementation of each memory policy. Keep `train.py` and the original GSM8K CLI functional. An example division of responsibilities follows.

| Module | Responsibility |
|---|---|
| `recall/data.py` | Typed episodes, token pools, synthetic tasks, natural data adapters, grouped splits, batching and answer masks |
| `recall/model.py` | Write and read API, layer-wise cache gathering, state-only passes, event injection, memory branching and comparison writers |
| `recall/train.py` | Fresh pretrained initialization, matched batches, optimization, validation, best checkpoint and resume |
| `recall/evaluate.py` | Greedy responses, teacher-forced NLL, interrupted writes, paired interventions and timing |
| `recall/analyze.py` | Episode-level joining, grouped statistics, coverage, plots and a short scientific report |
| `configs/recall*.yaml` and `scripts/run_recall.sh` | Inherited defaults and one repeatable experiment interface |

Reuse the repository's model loading, position handling, pure transitions, numerical precision, record paths and run helpers. In `config.py` the file stem names the experiment. Give every incompatible dataset, protocol and training budget a distinct run key. A `best.pt` for another access mode must never be reused accidentally. Save the resolved config with the checkpoint. Avoid a generic framework, duplicating the Transformer, an elaborate manifest system or repeated smoke runs.

### Loading, masking and training

- **Infrastructure.** Reuse `RC_WORKSPACE`, `RC_MODELS` and `RC_DATASETS` and the existing setup scripts. Write generated data to `workspace/records/recall/` and weights to `workspace/runs/recall/` or their configured equivalents. Do not require downloading GSM8K or Qwen. A missing optional dataset must not block synthetic experiments.
- **Loss.** Train only on answer tokens and the terminating EOS when the task requires one. Mask document, cues, markers, events, query, delimiter and padding. Shift labels once. For single-token retrieval, use the first answer logit and the true token ID. For natural text, start greedy decoding from the complete query and delimiter, stop at EOS, and allow up to 32 generated tokens. Avoid the legacy GSM numeric parser and any gold-token input at generation.
- **Recipe.** Use GPT-2 small, full fine-tuning, AdamW, learning rate $10^{-4}$ after 5% linear warm-up, weight decay 0.01, gradient clipping 1.0, batch 64, smaller microbatches as needed, FP32 parameters and BF16 autocast when supported. Keep dropout off. Start with three epochs per task, choose the checkpoint by validation score, then lower answer NLL, then earlier epoch. For validation, use uncued macro EM at six slots for static recall, joint success at transition 3 for the edit task and six-slot EM for Short SQuAD. Use the analogous query sets for zero-slot controls. Match the token or episode reduction and the number of updates between corresponding arms.
- **Budgets.** For static recall and natural QA train one model per arm and access mode with a predetermined balanced shuffle of batch budgets $K\in\{1,2,4,6\}$. Use identical draws across arms without a progressive schedule. Evaluate each fit at all four budgets on the same documents. Use 12 only as labeled extrapolation. For edits use a separate trained model at $K=6$. Direct and question-only baselines run once per task and seed. Use matched fixed-budget reruns at $K=2,6$ if a result depends on mixed-budget training. A fixed two-slot model needs only C and R among the four carry arms.
- **Seeds and splits.** Run seed 17 first, then 29 and 43 on the locked core recipe. Use independent generator seeds for data. Share the same example order, budget draws and group assignments across models for each seed. Resume from a consistent epoch or update with model and optimizer state, data order and the current phase.
- **Small-model calibration.** Inspect validation load curves for saturation or complete failure. If all methods are at floor, first check a single binding, Direct, the labels and the single-vector copy path. If necessary add a shorter or easier training condition shared by all methods. If saturated, increase load or distractors. Keep the original grid. Document changes before running test. Avoid selecting each method's most favorable load.

## 6. Run order and quantitative decisions

Deliver and exercise the following command interface. Keep the commands copyable from the repo root. Commands after setup describe new functionality to implement.

```bash
bash scripts/setup_env.sh
source .venv/bin/activate
bash scripts/prepare_models.sh gpt2
python -m pytest -q tests
bash scripts/run_recall.sh prepare-synthetic
GPUS=0 SEEDS="17" bash scripts/run_recall.sh pilot
GPUS=0 SEEDS="17" bash scripts/run_recall.sh access
GPUS=0 SEEDS="17" bash scripts/run_recall.sh edits
bash scripts/run_recall.sh prepare-text
GPUS=0 SEEDS="17" bash scripts/run_recall.sh text
GPUS=0 SEEDS="17 29 43" bash scripts/run_recall.sh confirm
bash scripts/run_recall.sh report
```

| Target | Complete implementation and run priority |
|---|---|
| `prepare-synthetic` | Build or deterministically stream the static and online-edit tasks, save fixed evaluation episodes, decode a few examples and summarize coverage |
| `pilot` | Validation only. Begin with Direct, Question-only, Identity and `state` C/R/StepDecay on static recall. Check data dependence and the full difficulty curve before scaling |
| `access` | Add First, run C/R/StepDecay in `full` and `slot_kv`, train the relevant Pause, Gist and RMT controls. Compare the two readouts of a common writer |
| `edits` | Run the strict paired edit task with C/R/StepDecay/First, Identity and Direct. Add the other access policies for matched comparison as allocation permits |
| `prepare-text` and `text` | Prepare article-disjoint text splits and the counterfactual join. Run Short SQuAD with Direct, Question-only, C, R, StepDecay and one-vector RMT. Add distractors and paragraph transfer. Keep new-task training distinct from evaluation-only transfer |
| `confirm` | Complete the core matched seed matrix for strict static recall, strict edits and Short SQuAD, plus C/R access controls. Evaluate held-out test groups with frozen choices. Track missing optional external baselines explicitly |
| `report` | Rebuild reports from the saved predictions, with no training, network download or dependency on old GSM results |

Implement all core targets even if GPU time limits execution. Estimate remaining jobs from measured pilot throughput. Use the assigned devices only. Finish matched cells before launching a larger sweep. On CPU, run the tiny numerical tests and data checks and leave exact commands for unfinished GPU work.

### Endpoints

1. **Primary retention contrast.** In uncued `state` at $K=6$, compare R minus C in macro-averaged exact recall across $N=2,4,8,16$. Also report $K=1$, $K=2$, the full curve and the difference in change from $K=1$ to $6$. A higher final score may come from better initial encoding. Use the paired trajectories and one-step interventions to investigate this.
2. **Primary edit contrast.** At $K=6$, $t=3$, macro-average equally over $N=4,8,16$. Report the R minus C differences in keep, update, stale and joint rates as a family. Compare StepDecay to both. State whether it improves joint performance or simply moves the trade-off.
3. **Transfer.** For Short SQuAD use strict $K=6$ EM and F1, plus paired counterfactual EM where available. Show Direct and question-only anchors. Separate these results from paragraph conditions and different memory sizes.
4. **Uncertainty.** Match predictions by group, query role, scenario, seed and budget. Average queries within a group. Use 10,000 paired cluster bootstrap draws by source document or article with all related variants and seeds together. For macro means resample within load. Report per-seed estimates and dispersion separately from sample intervals. Report denominators and paired wins/losses. Treat additional slices as exploratory.

At a fixed trained checkpoint, also intervene on the coefficient at the event transition alone. Fork the same pre-event state, feed the same update, force $\alpha_t=0$ or $1$, recompute the remaining trajectory and score both queries. This local comparison helps separate immediate sensitivity to history from differences learned across training runs.

## 7. Acceptance tests and deliverables

Use a few small deterministic FP32 tests with the repository's tiny GPT-2 fixture. Verify information flow before spending the main GPU budget.

1. **Causality and labels.** Under identical uncued documents and events, changing a future query or gold answer leaves every stored state unchanged. The first answer logit is computed before the first answer token. Check padded versus single-example behavior, independent query forks and the hand-computed answer mask.
2. **No forbidden paths.** For `slot_kv` check all layers contain exactly the selected latent positions at the reader boundary. Holding those tensors and positions fixed, changing discarded raw KV cannot change logits. For `state` assert empty incoming cache at each transition, no hidden access to document or event KV, and a one-vector handoff. Holding the final vector and query fixed, perturb earlier cached tensors and verify identical logits. A separately trained question-only control checks dataset shortcuts.
3. **Real dependence and gradients.** Verify reader gradients reach the writer through the allowed floating-point memory on a nondegenerate example. Check the one- and two-slot identities and the exact location of the GPT-2 positional term. In `state` with Identity and no event, identical weights and inputs must give the same prediction at every budget. Check that permuting memories at evaluation hurts a trained, nontrivial recall model before claiming memory use.
4. **Online edit and scoring.** In paired worlds, trace equality must hold before the event. The event occurs exactly once in the writer. Hand-score examples for correct preservation, stale answer, wrong key, wrong value and simultaneous success. Check that a held-out article and its counterfactual twin cannot appear in training. Verify a small save/reload/report cycle.

Produce `results/recall/<study>/<split>/` with a concise `report.md`, compact CSV tables, machine-readable per-query predictions and figures. Include the base revision, exact preparation and run commands, sample counts, coverage, parameter and memory budgets, seeds and unfinished work. Keep large raw assets out of Git. Save enough metadata to audit grouping, event time, cue, original and updated values, model, access mode, budget, prediction, NLL, correctness and donor ID when relevant.

Plot recall against load and budget, a keep-versus-update scatter with joint accuracy annotated, and a compact comparison of the three access conditions. Present conclusions separately for the original-access model and the modified memory bottlenecks. Address the strongest alternative explanation. If Identity matches R on static recall and R fails to incorporate edits, the evidence supports copying. If R gains only with prior cues, the result concerns targeted retention. If removing the document is necessary for any benefit, limit the application claim to restricted retrieval. If every method fails to encode even one binding, diagnose the setup before attributing the result to residual dynamics.

Finish with the code changes, actual tests run, the most informative matched result, one unresolved limitation and the next discriminating experiment. Keep estimated, archived, published and newly measured numbers clearly separated. Never fabricate runs.
