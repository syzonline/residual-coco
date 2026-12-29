# Residual Coconut

Does carrying the raw, unnormalized state from one latent slot to the next improve Coconut? This repository trains matched models that differ only in
what crosses the boundary between consecutive latent slots, and runs the interventions needed to explain any difference. "Residual Coconut" is a working
name, not a priority claim.

**Not on GSM8K. It does when one vector is all that is left of a text or a dialogue. On dialogues a learned gate does better still.** All answers come from GPT-2 small:

- **Study 3: online state tracking** (finished, [summary](results/recall/online_memory/SUMMARY.md)). One vector follows a whole dialogue and nothing is read again. In joint goal
  accuracy Residual Coconut leads Coconut by 3.1 points [2.3, 3.8] on MultiWOZ 2.4 and by 1.1 [0.8, 1.3] on SGD, over three seeds, and it also leads a one-vector RMT on both. But a
  learned gate between the old and the new vector is better on both, by 0.8 points [0.1, 1.5] and 2.0 [1.7, 2.2], and a fixed average of the two is better on SGD. Residual Coconut
  keeps old values better than Coconut and is worse on values that change. Specification:
  [03-Residual-Coconut-Online-Memory.md](03-Residual-Coconut-Online-Memory.md). Design and predictions:
  [results/recall/online_memory/DESIGN.md](results/recall/online_memory/DESIGN.md).
- **Study 2: restricted recall** (finished, [summary](results/recall/SUMMARY.md)). A text is reduced to one vector before the question arrives. After six slots
  Residual Coconut then answers 15.0 points more of the questions about random facts than Coconut [14.7, 15.3] and 6.1 points more of those about a SQuAD
  sentence [5.4, 6.9], over three seeds. If five different facts change on the way, it still leads by 15.9 points [15.1, 16.6]. But if the same fact
  changes five times, its last value is right less often than with Coconut: −34.4 points [−35.3, −33.5], and still −12.6 [−13.3, −11.9]
  after training with many such cases. While the text can still be read there is no gain, and in a single vector no arm gets better with more slots.
  Specification: [02-Residual-Coconut-Restricted-Recall.md](02-Residual-Coconut-Restricted-Recall.md). Design, predictions and every change of the recipe:
  [results/recall/DESIGN.md](results/recall/DESIGN.md).
- **Study 1: step decay on GSM8K** (finished, [summary](results/SUMMARY.md)). The first transition uses the full residual update, later ones fade back to plain Coconut.
  This does not improve Coconut: −0.7 points [−1.9, 0.4] on the test set over three seeds. The full residual is 1.7 points worse [−2.9, −0.4]. It does not
  help with older slots hidden either, when the state is the only link between slots: −0.9 points [−2.3, 0.4], two seeds.
- **Earlier study: Coconut against Residual Coconut** (finished). No gain on GPT-2 (one seed, −1.4 points [−4.8, 2.0]) and no test of the rule on
  Qwen2.5-0.5B, whose models ignore their latent slots. Its results are no longer in the checkout and stay in git: `git show 965f453:results/SUMMARY.md`.

## Study 3: online state tracking

| Config | Task | Arms (`--access state --arm`) |
|---|---|---|
| `recall_multiwoz24` | MultiWOZ 2.4, all 30 fields after every user turn | `coconut`, `residual`, `online_rmt`, `gated_blend`, `fixed_blend` |
| `recall_sgd` | Schema-Guided Dialogue, all tracked slots of every service in a user turn | the same |
| `recall_series_online` | `recall_series` of study 2, scored on new documents | `online_rmt`, `gated_blend`, `fixed_blend`. C and R come from `recall_series` |

```bash
bash scripts/setup_env.sh && source .venv/bin/activate
bash scripts/prepare_models.sh gpt2
bash scripts/run_online.sh prepare                                   # downloads both releases at pinned commits, about 50 MB
python -m pytest -q tests                                            # CPU only
GPUS=0 SEEDS="17 29 43" bash scripts/run_recall.sh start             # only if study 2 was not run: the warm-up of the Series ...
GPUS=0 SEEDS="17 29 43" STUDIES=series bash scripts/run_recall.sh confirm   # ... and its C and R
GPUS=0 SEEDS="17" bash scripts/run_online.sh train                   # 13 runs, validation only
bash scripts/run_online.sh check                                     # alignment, leakage, writes, scorers, selection, blends, paired events
GPUS=0 SEEDS="29 43" bash scripts/run_online.sh train
GPUS=0 SEEDS="17 29 43" bash scripts/run_online.sh test              # stops unless the epoch of every run is chosen
bash scripts/run_online.sh report                                    # tables from saved predictions, no GPU
python scripts/explore_online.py                                     # numbers looked at after the test, from the trained models
```

`GPUS=0,0,0` trains three runs side by side on one 48 GB card. A dialogue run needs up to 14 GB.

## Study 2: restricted recall

A document is written into a memory, optional events update it, and only then the question arrives. The access condition decides what the reader gets:

| `--access` | Reader gets | Arms (`--arm`) |
|---|---|---|
| `state` | one vector, 768 numbers | `coconut`, `residual`, `residual_step_decay`, `residual_first`, `identity` |
| `slot_kv` | keys and values of the K slots in every layer | the same rules, `pause`, `gist` |
| `vectors` | K final hidden vectors of learned write tokens (RMT) | `rmt` |
| `full` | everything, as in the original Coconut | the same rules, `pause`, `direct`, `question_only` |

| Config | Task |
|---|---|
| `recall_static` | N random key-value records, one is asked for |
| `recall_edits` | one record is overwritten between two slots, another one has to survive |
| `recall_series` | one, two, three or five records are overwritten one after another, another one has to survive |
| `recall_series_again` | `recall_series`, trained with half of the documents changing one and the same record every time |
| `recall_short_squad`, `recall_short_squad_d2`, `recall_squad_paragraph` | SQuAD questions about one sentence, three sentences or a paragraph |
| `recall_static_k2`, `recall_static_k6` | `recall_static` trained with two or with six slots only |
| `recall_static_long` | `recall_static` with nine epochs instead of three |
| `recall_static_own` | `recall_static`, but C and R each get their own warm-up instead of the shared one |
| `recall_static_pretrained` | the pilot: `recall_static` without the shared warm-up |

```bash
bash scripts/setup_env.sh && source .venv/bin/activate
bash scripts/prepare_models.sh gpt2
bash scripts/run_recall.sh prepare-synthetic
python -m pytest -q tests                                            # CPU only
GPUS=0 SEEDS="17 29 43" bash scripts/run_recall.sh start             # the shared warm-up of the synthetic tasks, one run per seed
GPUS=0 SEEDS="17" bash scripts/run_recall.sh access                  # delayed recall, every arm and access condition
GPUS=0 SEEDS="17" bash scripts/run_recall.sh fixed                   # C and R on delayed recall: one slot budget in training, or nine epochs
GPUS=0 SEEDS="17" bash scripts/run_recall.sh own                     # C and R on delayed recall, each with its own warm-up
GPUS=0 SEEDS="17" bash scripts/run_recall.sh edits                   # timed edits
GPUS=0 SEEDS="17" bash scripts/run_recall.sh series                  # several changes in a row
GPUS=0 SEEDS="17" bash scripts/run_recall.sh series_again            # C and R on it, trained with more changes to the same record
bash scripts/run_recall.sh prepare-text                              # downloads SQuAD and the counterfactual pairs
GPUS=0 SEEDS="17" bash scripts/run_recall.sh text
GPUS=0 SEEDS="17 29 43" bash scripts/run_recall.sh confirm           # the core arms at every seed, then the test set
GPUS=0 SEEDS="17 29 43" STUDIES="series series_again" bash scripts/run_recall.sh confirm   # the same for several changes in a row
GPUS=0 SEEDS="17" STUDIES="static_k2 static_k6 static_long static_own" bash scripts/run_recall.sh test   # other finished runs on the test set
GPUS=0 SEEDS="17 29 43" bash scripts/run_recall.sh parts             # delayed recall: what a slot passes on and what it adds
GPUS=0 SEEDS="17 29 43" bash scripts/run_recall.sh removal           # several changes: how does an update replace a value?
SEEDS="17" bash scripts/run_recall.sh costs                          # time and memory of single documents, on an idle GPU
bash scripts/run_recall.sh report                                    # tables and figures from saved predictions, no GPU
python scripts/check_recall.py --study static --split test --seed 17 # recompute saved answers with a second implementation
```

- One run is `python -m recall.train --config … --access … --arm … --seed …`, then `python -m recall.evaluate` with the same options and `--split val`,
  `test` or `cost`. Weights and predictions go to `workspace/runs/recall/<config>/<access>/<arm>/seed<seed>/`, reports to `results/recall/<config>/<split>/`.
- The access condition is part of the path, and a run is reused only if its settings match the config.
- Precision follows the GPU: BF16 autocast where the hardware has it, FP32 elsewhere. Train all arms of one study and seed on the same kind of GPU.
- Optional: `python -m recall.export_gradmem` writes the recall task for the official GradMem runner. Its docstring has the launch command.

## Study 1: step decay

$$s_{t+1}=(1-\alpha_t)\,z_t+\alpha_t\,(s_t+\Delta_t)$$

| `--arm` | $\alpha_t$ after slot $t$ | At six slots |
|---|---|---|
| `coconut` (C) | 0 | 0, 0, 0, 0, 0 |
| `residual` (R) | 1 | 1, 1, 1, 1, 1 |
| `residual_first` (First) | 1 at $t=1$, then 0 | 1, 0, 0, 0, 0 |
| `residual_step_decay` (StepDecay, the main method) | $\gamma^{t-1}$, $\gamma=0.5$ | 1, 0.5, 0.25, 0.125, 0.0625 |
| `pause`, `direct` | controls: one learned vector in every slot, and no slots at all | |

The coefficient depends on the slot index alone and is the same in training and inference. Primary endpoint: StepDecay − C, exact match on the GSM8K test
set at six slots, three seeds. Specification: [01-Residual-Coconut-Step-Decay.md](01-Residual-Coconut-Step-Decay.md). Hypotheses, and what would weaken them:
[DESIGN.md](results/gpt2_step_decay/DESIGN.md).

```bash
bash scripts/setup_env.sh && source .venv/bin/activate
bash scripts/prepare_models.sh gpt2
bash scripts/prepare_data.sh gsm_aug
python -m pytest -q tests                                            # CPU only, in a temporary workspace
GPUS=0 SEEDS="17" bash scripts/run_step_decay.sh pilot               # six arms, validation only
GPUS=0 SEEDS="17 29 43" bash scripts/run_step_decay.sh confirm       # every seed, then the test set
GPUS=0 SEEDS="17 29 43" bash scripts/run_step_decay.sh native2       # C and R trained with two slots throughout
GPUS=0 SEEDS="17 29" bash scripts/run_step_decay.sh state            # C and R trained with older slots hidden, see below
bash scripts/run_step_decay.sh report                                # tables and figures from saved rows, no training
```

- `GPUS=0,0,0,0` runs four jobs side by side on one 48 GB card, which trains 1.6 times as fast as two.
- Rerun the same command after an interruption. Finished runs, predictions and probes are skipped, and a run resumes after its last finished stage.
- A finished run is reused only if its settings match the config. After changing a setting, copy the config under a new name.
- Reports go to `results/<config>/<split>/report.md`, for `gpt2_step_decay`, `gpt2_step_decay_native2` and `gpt2_state_only`. The main study also draws
  `results/root_cause.png`. `results/SUMMARY.md` is written by hand from these tables.
- `state` asks whether the carry helps when it is the only memory. With `visible_slots: newest`, a slot attends to the question and itself, and the answer
  to the question and the last slot. Predictions: [DESIGN.md](results/gpt2_state_only/DESIGN.md).

### Two servers

The work is split by study and seed, never by arm, so that the two models of every comparison are trained on the same GPU.

| Server | GPU | Runs | Stores |
|---|---|---|---|
| 1 | RTX 4090, 48 GB | `confirm`: the 18 main runs, four side by side, BF16. Then the four `state` runs | every finished run |
| 2 | Tesla V100S, 32 GB | `native2`: three pairs, FP32 | every finished run and all extra checkpoints |

```bash
export RC_KEEP_CHECKPOINTS=1     # both servers: keep the weights after stages 1 to 3 and of the epoch not selected, in <run>/extra/

# Server 1. The MPS daemon is optional and lets the kernels of the four runs overlap (16% faster).
export CUDA_MPS_PIPE_DIRECTORY=/tmp/rc_mps/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/rc_mps/log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY && nvidia-cuda-mps-control -d
GPUS=0,0,0,0 bash scripts/run_step_decay.sh confirm && GPUS=0,0,0,0 bash scripts/run_step_decay.sh state

# Server 1, in a second terminal: share finished runs both ways and move the extra checkpoints to server 2.
export RSYNC_RSH="ssh -i /root/.ssh/residual_coco_sync -p <port of server 2>"
EVERY=300 STORE=root@<server 2>:workspace/runs bash scripts/share_runs.sh gpt2_warmup gpt2_step_decay gpt2_step_decay_native2 gpt2_state_only

# Server 2, once the warm-ups have arrived. It uses the same two MPS lines, which make it 19% faster.
GPUS=0,0 bash scripts/run_step_decay.sh native2
```

On server 2 the sharing key may only run `rsync` inside the project folder (`restrict,command="/usr/bin/rrsync <project folder>"` in `authorized_keys`).

The weights and run folders of the finished studies were deleted from both servers on 2026-12-27. Their raw rows, without weights, are in
`workspace/archive/finished-studies-2026-12-27.tar.xz` on both. To rebuild a report, unpack the archive inside `workspace/` and run
`bash scripts/prepare_data.sh gsm_aug` first.

## Server setup

Python 3.10 to 3.12, a CUDA GPU, `git` and `wget`. GPUs older than Ampere have no BF16 hardware and need `precision: fp32`. The scripts use every visible GPU, one run each, unless `GPUS` says otherwise.

- **CUDA build.** The default is `torch==2.6.0` for CUDA 12.4. Override with `TORCH_SPEC` and `TORCH_INDEX`, or set `SKIP_VENV=1` to use an environment you
  have already activated. Volta GPUs such as the V100 need a CUDA 12.6 build, for example `TORCH_SPEC=torch==2.12.1+cu126
  TORCH_INDEX=https://download.pytorch.org/whl/cu126`.
- **No direct Hugging Face access.** Set `HF_ENDPOINT` to a mirror, or copy the model folders in by hand.
- **Disk.** A finished GPT-2 run keeps 0.5 GB of FP32 weights and needs up to three times that while it trains. On Qwen2.5-0.5B it is 2 GB.

| Path | Content | In git |
|---|---|---|
| `workspace/codebases/` | clone of `facebookresearch/coconut` | no |
| `workspace/models/` | `gpt2/`, `Qwen2.5-0.5B/` | no |
| `workspace/records/gsm_aug/`, `records/recall/` | common records, fixed training order, `summary.json` | no |
| `workspace/runs/<config>/<arm>/seed<seed>/` | weights, logs, predictions, diagnostics | no |
| `results/<config>/<split>/` | reports, tables, figures, compressed predictions | yes |

`/yuntao229/{CodeBases,Models,Datasets}` are searched before the workspace and never written to. Override any root with `RC_CODEBASES`, `RC_MODELS` or
`RC_DATASETS`, and move the whole workspace with `RC_WORKSPACE`. A recall run in training also keeps a state for resuming, 1.5 GB for GPT-2 and twice that
while it is saved. `RC_SCRATCH=<folder>` puts it on another disk. The scripts read such settings from `workspace/env.sh` if that file exists.

## Earlier study

Its scripts and configs still run as they did. Its results, and follow-ups that never ran (ProsQA, original GSM8K, Qwen2.5-1.5B, LoRA, 12 trained slots),
were removed and remain in git at `965f453`. `git archive 965f453 results | tar x -C <folder>` writes a copy of the old results there.

| Script | What it ran | Configs |
|---|---|---|
| `run_pilot.sh` | 4,096-row pilot | `gsm_pilot` |
| `run_main.sh` | Seven latent arms on Qwen2.5-0.5B, three seeds | `gsm_main` |
| `run_slot_check.sh`, `run_stage1.sh` | Search for a recipe that makes Qwen use its slots | `gsm_full`, `stage1_*` |
| `run_gpt2.sh` | C against R on GPT-2, one seed | `gpt2_warmup`, `gpt2_stage1`, `gpt2_main` |

```bash
python train.py       --config configs/gsm_main.yaml --arm residual --seed 17
python evaluate.py    --config configs/gsm_main.yaml --arm residual --seed 17 --split test --suite core cross horizon controls cost
python diagnostics.py --config configs/gsm_main.yaml --arm residual --seed 17 --probe trace transition gradient
python analyze.py     --config configs/gsm_main.yaml --split test
```

Two recipe settings came out of the search and apply to every arm of a config: `slot_input: token` rescales slot inputs to token-embedding size, and
`lr_decay: none` holds the learning rate after its warm-up.

## Code map

| File | Role |
|---|---|
| `backbone.py` | Everything model-specific: raw state before the final norm, markers, cache forking. Qwen2 and GPT-2 |
| `rollout.py` | Update functions, the latent loop, loss and greedy decoding. The only recurrence in the project |
| `data.py` | Preparation, serialization, masks, scoring |
| `train.py`, `evaluate.py`, `diagnostics.py` | Curriculum, predictions, mechanism probes |
| `recall/` | Studies 2 and 3: `data.py`, `text.py` and `dialogue.py` (tasks), `model.py` (write and read paths), `warmup.py`, `train.py`, `evaluate.py`, `parts.py` and `removal.py` (interventions), `analyze.py` and `online_report.py` (reports) |
| `third_party/` | The official DSTC8 scorer, unchanged |
| `analyze_step_decay.py`, `analyze.py` | Reports of study 1 and the earlier study |
| `checkpoints.py`, `config.py` | Model building and saving, run compatibility, paths and configs |
| `tests/` | Correctness checks and one tiny run from training to the report |

## Method

With $N$ the backbone's own final RMSNorm and $B_\theta$ ending immediately before it,

$$x_t=N(s_t),\qquad (z_t,C_{t+1})=B_\theta(x_t,C_t),\qquad \Delta_t=z_t-x_t,\qquad s_{t+1}=b_t+\Delta_t .$$

$s_1$ is the raw output at `<bot>` in every arm. With $a_t=\lVert s_t\rVert/\lVert x_t\rVert$:

| `--arm` | Carry $b_t$ or read | Purpose |
|---|---|---|
| `coconut` (C) | $x_t$, so $s_{t+1}=z_t$ | Matched baseline |
| `residual` (R) | $s_t$ | The earlier proposal |
| `residual_first`, `residual_step_decay` | $(1-\alpha_t)(x_t+p_t)+\alpha_t s_t$ | Study 1, see above |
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

## Design review of the earlier study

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
  of size $n$ is its first $n$ rows, so the pilot rows are contained in the main rows.
- **Answer NLL.** Summed over tokens that contain answer text, with `### ` supplied. EOS is not included.
- **Optimizer.** Weight decay is 0.01, as in the official configs.
- **AGCLR.** The first gate sits on $N(s_1)$ from `<bot>`, with $c=0$. Gates have no bias and default initialization because the paper prints neither, and the
  two LayerNorms are separate. This adds $3d^2+4d$ parameters (2.41M at $d=896$). $N(z)$ carries Qwen's gain while the memory has unit scale, which the
  GPT-2 original did not face.
- **Pause.** It uses the same sequential loop as the other arms, so its measured latency is an upper bound. It could run in one parallel pass.
- **Disk.** Only the selected epoch's weights are kept. Predictions of every candidate epoch are saved as `val_epoch*.jsonl`.

## Reading the earlier results

`analyze.py` writes `report.md` with the results table, contrasts, the training-rule by inference-rule table, horizons, controls, one-transition
interventions, gradient norms and the figure. The primary endpoint is R − C at six slots on the GSM8K test set. Everything else is exploratory.

- Claims about M, D, the fixed schedule or the skip gradient need the **retrained** arms, not the fixed-weight interventions.
- An interval covering zero is inconclusive. It does not show equivalence.
- Budgets above six slots are extrapolation.
