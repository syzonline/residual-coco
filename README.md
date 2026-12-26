# Residual Coconut

Does carrying the unnormalized state across latent positions improve Coconut? This repository trains matched
Qwen2.5 models that differ only in what crosses the boundary between consecutive latent inputs, and runs the
interventions needed to explain any difference. "Residual Coconut" is a working name, not a priority claim.

**Status (2026-12-26).** The 0.5B main study is finished: seven latent arms, three seeds, 32,768 training rows. On the
GSM8K test set every latent arm scores 15 to 16%, against 46% for explicit CoT, and R − C is −0.4 points [−1.4, 0.6].
**This does not test the carry rule**, because no arm uses its latent slots: removing them, or in C and R swapping in
another question's, costs no accuracy, and [no recipe we tried](#do-the-slots-matter) changes that on Qwen. On GPT-2 small
the same code does produce slot use, and there R does not improve on C either: 21.8% against 23.2% on validation,
−1.4 points [−4.8, 2.0], one seed (see [C against R on GPT-2](#c-against-r-on-gpt-2)).
The full specification is in [Residual-Coconut-Claude-Opus.md](Residual-Coconut-Claude-Opus.md).

## Run it on a server

Requirements: Python 3.10 to 3.12, a CUDA GPU with BF16, `git`, `wget`. Each run uses one GPU, and the scripts
spread runs over all visible GPUs.

```bash
bash scripts/setup_env.sh          # .venv, torch, requirements, then the three correctness checks
bash scripts/prepare_models.sh     # Qwen2.5-0.5B; add Qwen2.5-1.5B for the size replication
bash scripts/prepare_data.sh       # augmented GSM8K and ProsQA; check workspace/records/*/summary.json
bash scripts/run_pilot.sh          # 4,096 rows, seed 17, validation only, then a runtime estimate
bash scripts/run_main.sh           # C and R with every intervention first, then the other arms
```

- **CUDA build.** The default is `torch==2.6.0` for CUDA 12.4. Override with `TORCH_SPEC` and `TORCH_INDEX`, or
  set `SKIP_VENV=1` to use an environment you have already activated.
- **GPUs and seeds.** `GPUS=0,1,2,3 SEEDS="17 29" bash scripts/run_main.sh`.
- **Time limits.** Rerun the same command. Finished runs return at once and unfinished ones resume after the last
  completed curriculum stage. Evaluations are recomputed.
- **Only the minimum study.** `STEP=core bash scripts/run_main.sh` stops after C and R.
- **No augmented data.** `bash scripts/prepare_data.sh gsm_original`, then
  `CONFIG=configs/gsm_original.yaml bash scripts/run_main.sh`. This is a separate lower-data protocol.
- **No direct Hugging Face access.** Set `HF_ENDPOINT` to a mirror, or copy the model folders in by hand.
- **GPU memory.** `micro_batch` is sized for a 48 GB card. Peaks measured on the largest batch of each fixed data order:
  32 GB for GSM8K at 0.5B, 41 GB at 1.5B and 33 GB for ProsQA. Lower it on smaller cards. If full fine-tuning still does not fit, use
  `configs/gsm_main_lora.yaml` for the whole matched block.
- **Disk.** Every finished run keeps FP32 weights: 2 GB at 0.5B, 6 GB at 1.5B, and up to three times that while it
  trains. The core study needs about 25 GB and all of `run_main.sh` about 55 GB. `PRUNE=1 bash scripts/run_main.sh`
  deletes the secondary arms' weights at the end, and `scripts/run_by_seed.sh` runs a follow-up one seed at a time and
  deletes weights as it goes. Both check first that every prediction and diagnostic file is complete.

Follow-ups are conditional on the main result: `bash scripts/run_followups.sh prosqa|size|k12|full|schedule|first_norm|direct`.

### Where things live

| Path | Content | In git |
|---|---|---|
| `workspace/codebases/` | clone of `facebookresearch/coconut` | no |
| `workspace/models/` | `Qwen2.5-0.5B/`, `Qwen2.5-1.5B/` | no |
| `workspace/datasets/` | optional local copy of `openai/gsm8k` | no |
| `workspace/records/<dataset>/` | common records, fixed training order, `summary.json` | no |
| `workspace/runs/<config>/<arm>/seed<seed>/` | weights, logs, predictions, diagnostics | no |
| `results/<config>/<split>/` | report, tables, figure, compressed predictions | yes |

`/yuntao229/{CodeBases,Models,Datasets}` are searched before the workspace and never written to. Override any root
with `RC_CODEBASES`, `RC_MODELS` or `RC_DATASETS`, and move the whole workspace with `RC_WORKSPACE`.

### Single commands

```bash
source .venv/bin/activate
python train.py       --config configs/gsm_main.yaml --arm warmup   --seed 17
python train.py       --config configs/gsm_main.yaml --arm residual --seed 17
python evaluate.py    --config configs/gsm_main.yaml --arm residual --seed 17 --split test --suite core cross horizon controls cost
python diagnostics.py --config configs/gsm_main.yaml --arm residual --seed 17 --probe trace transition gradient
python analyze.py     --config configs/gsm_main.yaml --split test
```

The config file name is the experiment name. To change a setting, copy a config instead of editing it after a run.

### Do the slots matter?

If a trained model ignores its latent slots, no carry rule can change its answers, so check this before comparing arms.
`scripts/run_slot_check.sh CONFIG` trains Coconut and tests it with its own slots, another question's slots and no slots.
Two settings, applied to every arm, change the recipe. They depart from the main method, so report them in a separate table:

- `slot_input: token` rescales slot inputs to token-embedding size. By default a slot receives `N(s)` as is, which is
  400 to 750 times larger on Qwen2.5-0.5B.
- `lr_decay: none` holds the learning rate after the warm-up instead of decaying it to zero within each stage.

`scripts/run_stage1.sh` crosses the two on one latent stage. `slot_probe_every` logs slot use during training.
Result on validation, Coconut, seed 17, 131,072 rows. The last column is the extra loss per question when a model gets
another question's slots, and the rule fixed beforehand asked for at least 1 nat:

| Backbone | Slot input | Learning rate | EM % | Swapped slots cost (nats) |
|---|---|---|---|---|
| Qwen2.5-0.5B | norm | 2e-5, cosine | 48.4 | +0.02 |
| Qwen2.5-0.5B | token | 2e-5, cosine | 48.6 | −0.02 |
| Qwen2.5-0.5B | norm | 1e-4, constant | 25.4 | 0.00 |
| Qwen2.5-0.5B | token | 1e-4, constant | 28.0 | 0.00 |
| GPT-2 small | norm | 1e-4, constant | 23.2 | **+1.77** |

So no recipe is adopted for Qwen. This agrees with [published runs](https://arxiv.org/pdf/2610.06666) of the official Coconut code on
Qwen2.5-0.5B-Instruct: 28.2% on GSM8K, against 27.3% without any reasoning.

### C against R on GPT-2

`scripts/run_gpt2.sh` runs the same code on GPT-2 small, where the published Coconut does depend on its slots. It first checks
that one latent stage of our training produces slot use. Only then does it train C and R side by side (`configs/gpt2_main.yaml`,
all 385,620 rows, learning rate 1e-4), from the same warm-up and with the carry as the only difference. Validation, seed 17:

| | C | R | R − C |
|---|---|---|---|
| **EM %, six slots** | 23.2 | 21.8 | −1.4 [−4.8, 2.0] |
| EM %, no slots | 6.6 | 8.4 | |
| EM %, another question's slots | 2.0 | 1.2 | |
| EM %, slots 3 to 6 repeat slot 2 | 7.0 | 18.4 | |
| Points added by slots 3 to 6 | 16.2 | 3.4 | −12.8 [−17.2, −8.6] |
| Median RMS of the raw state, slot 1 to slot 6 | 25 to 24 | 18 to 119 | |

- Both models need their slots, so this comparison does test the rule. It shows no gain from R.
- They use the slots differently. C stores something new in slots 2, 4 and 6, one per hidden step. R does most of its work by slot 2.
- The likely reason is the shrinking step of [section 2](#2-what-the-raw-state-can-add). R's state only grows, so by slot 5 an update is
  a fifth of the state it is added to, and the last two inputs differ by 6° against 35° in C. Showing that this is the cause needs a
  retrained arm whose carry fades.
- **Limits.** One seed. The same 500 questions chose the epoch. There are 5 latent epochs, against 22 in the official config, and a published
  reproduction (`darpanaswal/coconut-gpt2-gsm`) scores 35.6% in this evaluator. After the first of the last two epochs R − C was
  −5.2 points [−8.4, −2.2], so a single end-of-training snapshot is noisy.

### Code map

| File | Role |
|---|---|
| `backbone.py` | Everything model-specific: raw state before the final norm, markers, cache forking, LoRA. Qwen2 and GPT-2 |
| `rollout.py` | Update functions, the latent loop, loss and greedy decoding. The only recurrence in the project |
| `data.py` | Preparation, serialization, masks, scoring |
| `train.py`, `evaluate.py`, `diagnostics.py`, `analyze.py` | Curriculum, predictions, mechanism probes, tables and figure |
| `checkpoints.py`, `config.py` | Model building and saving, paths and configs |
| `tests/test_checks.py` | The correctness checks |

## Method

With $N$ the backbone's own final RMSNorm and $B_\theta$ ending immediately before it,

$$x_t=N(s_t),\qquad (z_t,C_{t+1})=B_\theta(x_t,C_t),\qquad \Delta_t=z_t-x_t,\qquad s_{t+1}=b_t+\Delta_t .$$

$s_1$ is the raw output at `<bot>` in every arm. With $a_t=\lVert s_t\rVert/\lVert x_t\rVert$:

| `--arm` | Carry $b_t$ or read | Purpose |
|---|---|---|
| `coconut` (C) | $x_t$, so $s_{t+1}=z_t$ | Matched baseline |
| `residual` (R) | $s_t$ | The proposal |
| `magnitude` (M) | $a_t x_t$ | Length of $s_t$ only |
| `direction` (D) | $s_t/a_t$ | Direction of $s_t$ only |
| `residual_stopgrad` | $s_t$ with its gradient stopped | Backward path only |
| `fixed_magnitude` | $\bar a_t x_t$, medians from training rows | Is per-example length needed? |
| `residual_first_short` | $s_1/a_1$ at $t=1$, then $s_t$ | Does the first raw norm dominate? |
| `pause` | $x_t$ is one learned embedding | Extra positions and curriculum only |
| `agclr` | gated memory on $N(z_t)$ | Closest published method |
| `direct` | no slots, same curriculum | Hao et al.'s "w/o thought" |
| `warmup` | explicit CoT | Shared starting point and CoT reference |

Wang et al.'s Eq. 3 is an inference-only rule on the C checkpoint (`--suite refine`), without their contrastive search.

## Design review

Read before writing the code: `Qwen2Model.forward` in transformers 4.51.3 (the pinned version), the official
`coconut.py`, `dataset.py` and `run.py`, Coconut §§3 and 5, and the papers cited below. Statements marked
*derived* follow from the equations. Nothing in this section is a measurement.

### 1. Where the inputs enter

`Qwen2Model.forward` sets `hidden_states = inputs_embeds` and passes it straight to `layers[0]`. That block saves it
as the residual and applies `input_layernorm` before attention. RoPE acts on queries and keys inside `Qwen2Attention`, so
$x_t$ really is the first block's input. After the last layer the model calls `self.norm`, and only that normalized
result is exposed: `hidden_states[-1]` is $N(z)$, while `hidden_states[-2]` is the *input* of the last block. Neither is $z$.
`Backbone.run` therefore reads $z$ with a scoped pre-hook on `model.norm`.

| Mistake | Effect |
|---|---|
| $s_{t+1}=s_t+z_t$ | Counts $x_t$ twice, because $z_t=x_t+\Delta_t$ already |
| $\Delta_t=N(z_t)-x_t$ | A different experiment |
| Taking $s$ from `hidden_states[-1]`, then applying $N$ | Second normalization, and the gain enters as $\gamma\odot\gamma$ |
| Porting to GPT-2 unchanged | `wpe` is added inside the model, so $z-x$ contains a position vector that R would accumulate. `GPT2Backbone` subtracts it: $\Delta_t=z_t-x_t-p_t$ |

### 2. What the raw state can add

For $N(s)=\gamma\odot s/\sqrt{\operatorname{mean}(s^2)+\epsilon}$ with nonzero gains, $x_t$ fixes the direction of $s_t$. With $\epsilon=0$ the
only thing lost is the scalar $r_t=\operatorname{RMS}(s_t)$. With $\epsilon>0$ even that is recoverable in exact arithmetic, but the
dependence is of relative order $\epsilon/r_t^2$, far below BF16 or FP32 resolution at ordinary scales. That is poor numerical
sensitivity, not lost information.

The premise that Coconut overwrites its state is weaker than it sounds. Unrolling both rules for $\epsilon=0$ gives (*derived*)

$$\text{C: } s_{t+1}=\tfrac{1}{r_t}\,\gamma\odot s_t+\Delta_t,\qquad\qquad \text{R: } s_{t+1}=s_t+\Delta_t .$$

**Both are residual recurrences.** C retains the old state with per-coordinate factor $\gamma_i/r_t$, and R retains it with factor 1. Three
consequences follow:

- **Step size.** M is exactly C with step $1/a_t$: $x_{t+1}=N(x_t+\Delta_t/a_t)$ for any gain. With unit gain this is R itself. A large first raw norm
  shrinks every later step, and in the limit R replays $x_1$. The replay control is therefore R's natural null.
- **Gain.** With $\Delta=0$, C maps $x$ to $\gamma\odot x$ up to scale, so repeated slots drift toward the largest-gain coordinates while R stays
  fixed. This is the only source of a direction difference, and D isolates it.
- **Overlap with a known method.** With unit gain, Wang et al.'s $\alpha x_t+(1-\alpha)N(z_t)$ points along $x_t+\eta\Delta_t$ for some $\eta\in[0,1]$. R
  points along $x_t+\Delta_t/r_t$, so an inference-only blend covers the same directions whenever $r_t\ge1$.

### 3. Gradients and access to the last slot

At fixed incoming cache, with $P_t=J_N(s_t)$ and $D_t=\partial\Delta_t/\partial x_t$, the raw-state Jacobians are $A^C_t=(I+D_t)P_t$ and
$A^R_t=I+D_tP_t$. They differ by $I-P_t$. Earlier slots receive gradient along three routes: the explicit carry, the update through
$D_tP_t$, and the keys and values that every later position reads,

$$g^s_t=A_t^\top g^s_{t+1}+\Big(\frac{\partial C_{t+1}}{\partial s_t}\Big)^{\!\top} g^C_{t+1}.$$

`<eot>` and the answer read slot $t$ only through its per-layer KV. The state $z_K$ after the last slot has no consumer, so the recursion
starts from $g^s_{K+1}=0$ and **every gradient first enters through KV** (*derived*). Each slot also has its own direct KV route to the
answer. With six slots and at most five transitions, the identity path is a supplement and not the only way back. The brief's
skip-stopped arm tests whether it matters. Cached training stays differentiable because `DynamicCache` concatenates tensors. The second
check compares this with full-prefix recomputation.

### 4. Prior work, and what would rule out each explanation

| Work | Read and write locations | Difference from R |
|---|---|---|
| [Coconut](https://arxiv.org/html/2412.06769v4) §3 | Feeds $N(z_t)$ back, and notes that the normalization keeps magnitudes in check | R removes that rescaling from the carry only |
| [AGCLR](https://arxiv.org/pdf/2606.07720) §3.1 | Second stream with learned forget, read and write gates and a LayerNorm at each write | **Closest method.** Persistent memory across Coconut slots, gated and normalized. GPT-2, one seed: 31.4 to 34.0 on GSM8K |
| [Wang et al.](https://arxiv.org/html/2506.08552v2) Eq. 3 | Fixed blend of consecutive normalized inputs at inference | No raw state and no training |
| [The Temporal Residual](https://jackcai.me/writing/temporal-residual.pdf) §2.1, App. E | A second stream read and written at every sublayer, normalized once per token | Its "no normalisation" variant already tests an unnormalized carry: equal validation loss at two passes, then +.065 at eight. That is a warning for longer horizons here, although its passes are parallel fixed-point iterations |
| [STARS](https://arxiv.org/html/2605.26733v1) | Depth loops at a fixed position, with Jacobian spectral regularization | Loop iterations add no positions or KV. Structural comparison only |
| [SIM-CoT](https://github.com/InternLM/SIM-CoT) | Auxiliary decoder supervises each latent step | Extra supervision. Needed only for claims about stability at larger trained budgets |
| [Aswal et al.](https://aclanthology.org/2026.emnlp-main.83.pdf) Table 1 | Removes latent thoughts at test time | Coconut falls from 35.7 to 7.7 on arithmetic but stays at 98 on graphs. ProsQA alone cannot show that a carry matters |

Numbers in this table are the authors' and are not comparable with results from this repository. Two web searches found no published ungated
raw-state carry inside Coconut. That is not evidence of novelty, and AGCLR's title asks nearly the same question.

| Explanation for R > C | Outcome that would rule it out |
|---|---|
| Effective step size | Retrained M stays at C's level while R does not |
| Per-example length memory | A retrained fixed schedule matches M |
| Carried direction, through the gain | Retrained D stays at C's level and M matches R |
| Gradient through the skip | The retrained skip-stopped arm matches R |
| Useful latent trajectory at all | Replayed or swapped inputs, or pause, score the same as the intact rollout |

**Expectation before any run.** R adds one scalar and removes a repeated gain, so a large effect would be surprising. Power is limited too: if
about 15% of the 1,319 questions change correctness between paired models (an assumption), the standard error of one seed's difference is about 1.1
points. Effects under two points will probably be inconclusive even with three seeds.

## Choices the brief left open

- **Markers.** Three tokens are added. Qwen2.5 already pads its embedding table to 151,936 rows, so nothing is resized and tying is preserved.
  New rows are the mean embedding plus noise at the table's per-coordinate standard deviation, from a fixed seed. The official code copies the `<<` row,
  which with tied weights would make the markers tie with a real CoT token at the start.
- **Precision.** Weights are FP32 with BF16 autocast. The residual stream, $N$, and the external sum therefore stay in FP32.
- **Padding.** Prompts are left-padded so that `<bot>` is the last column of every row. Position IDs count real tokens only.
- **Loss.** Summed over an effective batch and divided by its supervised tokens, so accumulation does not change the objective.
- **Data.** Training rows whose question also appears in validation or test are dropped and counted. The seed-2026 order is fixed, and a subset
  of size $n$ is its first $n$ rows, so the pilot rows are contained in the main rows. For original GSM8K, calculator annotations are removed.
- **Answer NLL.** Summed over tokens that contain answer text, with `### ` supplied. EOS is not included.
- **Optimizer.** Weight decay is 0.01, as in the official configs.
- **AGCLR.** The first gate sits on $N(s_1)$ from `<bot>`, with $c=0$. Gates have no bias and default initialization because the paper prints neither, and the
  two LayerNorms are separate. This adds $3d^2+4d$ parameters (2.41M at $d=896$). $N(z)$ carries Qwen's gain while the memory has unit scale, which the
  GPT-2 original did not face.
- **Pause.** It uses the same sequential loop as the other arms, so its measured latency is an upper bound. It could run in one parallel pass.
- **Disk.** Only the selected epoch's weights are kept. Predictions of every candidate epoch are saved as `val_epoch*.jsonl`.

## Reading the results

`analyze.py` writes `report.md` with the results table, contrasts, the training-rule by inference-rule table, horizons, controls, one-transition
interventions, gradient norms and the figure. The primary endpoint is R − C at six slots on the GSM8K test set. Everything else is exploratory.

- Claims about M, D, the fixed schedule or the skip gradient need the **retrained** arms, not the fixed-weight interventions.
- An interval covering zero is inconclusive. It does not show equivalence.
- Budgets above six slots are extrapolation unless the model was trained with `configs/gsm_k12.yaml`.
- The verdict (efficacy, simplest supported mechanism, strongest counterevidence, next experiment) is left to be written from the numbers.
