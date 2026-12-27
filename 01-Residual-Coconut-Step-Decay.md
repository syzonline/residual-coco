# Residual Coconut 01 | Decay the residual across latent steps

**Standalone implementation brief for a coding agent**  
**Repository** [syzonline/residual-coco](https://github.com/syzonline/residual-coco) · **Reference revision** [965f453](https://github.com/syzonline/residual-coco/tree/965f453d017ae6e7c5e6fe09364a3b3dfce8ecb1)  
**Primary experiment** GPT-2 small · augmented GSM8K · six latent slots · fixed geometric decay

## 1. Assignment

Act as the research engineer responsible for this experiment. Inspect the actual checkout, review the hypothesis briefly, implement the complete training and evaluation path, prepare the data and model, run the matched comparisons that fit the assigned hardware, and report the results. Continue from review into implementation without waiting for a routine design decision. A well-supported negative result is valuable.

**Research question.** Can a strong carry from slot 1 to slot 2 preserve the early answer advantage of Residual Coconut (R), while weaker later carries recover the additional useful computation seen in Coconut (C)?

**Scope boundary.** The coefficient is a deterministic function of the within-example transition index alone. Use exactly the same function in training and inference. Reset its index at the start of every example. Exclude any dependence on training progress, epoch, curriculum stage, optimizer update, sample content, state norm, learned gate, answer confidence, or remaining budget. Retain the existing supervision curriculum and ordinary learning-rate warm-up. This project is independent of any memory-task migration.

### Start from a clean working copy

If needed, create a dedicated clone with the following commands. If already in the intended clone, work there and preserve any user changes.

```bash
git clone https://github.com/syzonline/residual-coco.git residual-coco-step-decay
cd residual-coco-step-decay
git switch -c experiment/step-decay
git rev-parse HEAD
git status --short
```

The reference SHA identifies the implementation reviewed for this brief. Record the actual base SHA. If main has advanced, reconcile the differences before editing and retain compatible work. Read local agent instructions, `README.md`, `results/SUMMARY.md`, `configs/gpt2_main.yaml` and its inherited configs. Consult `Residual-Coconut-Claude-Opus.md` for earlier design history. This brief defines the new study.

**Keep the project easy to navigate.** Add a short README entry for this experiment. Keep the original results, training code and previously used config names reproducible at their existing paths. Exclude unrelated arms and old reports from the new runner. Store new outputs separately. Reorganize regenerated files from your own runs if helpful. Preserve existing records, data, model weights and shared cluster assets. Avoid bulk deletion, checkpoint pruning, broad renames, another copy of the backbone, or an unrelated refactor. Work locally unless asked to publish.

## 2. Evidence to explain

Inspect the [recorded results](https://github.com/syzonline/residual-coco/blob/965f453d017ae6e7c5e6fe09364a3b3dfce8ecb1/results/SUMMARY.md) and the CSVs in `results/tables/`. The following are historical validation measurements for one GPT-2 seed, 17, on 500 questions, after training to finish with six slots.

| Measurement | C | R |
|---|---:|---:|
| Greedy EM after 2 slots | 10.0% | 18.6% |
| Greedy EM after 4 slots | 19.8% | 21.0% |
| Greedy EM after 6 slots | 23.2% | 21.8% |
| EM with the input to slot 2 repeated at slots 3–6 | 7.0% | 18.4% |
| Loss increase from replacing slot 4 after stage 3, nats per question | 1.276 | 0.080 |

The original six-slot accuracy gap is inconclusive. The same validation set was used to choose an epoch. A two-slot early readout changes the end-marker position and was outside the final training objective. On Qwen2.5-0.5B, the original study found little evidence of useful slot dependence. Start on GPT-2, where replacing the slots did change predictions.

For a compact data check, reproduce the following from `questions_gpt2_val.csv` using the columns `C 2 slots correct`, `R 2 slots correct`, `C correct` and `R correct`. Among 387 examples wrong for both at two slots, C corrected 42 and R corrected 28 by six slots. Among 30 examples correct for both, C retained 27 and R retained 28. These are historical checks, never acceptance thresholds for new models.

Write a brief design note explaining two competing accounts. Earlier residuals might expose useful partial results sooner. Alternatively, R might simply move more of the answer computation into earlier positions, with little opportunity or ability to correct it later. State what result would weaken each account.

## 3. Implement the exact recurrence

Use the existing native final normalization $N$. At `<bot>` take the raw pre-final-normalization output as $s_1$. For consumed latent position $t$, starting at 1,

$$
x_t=N(s_t),\qquad (z_t,C_{t+1})=B_\theta(x_t,C_t),\qquad
\Delta_t=z_t-x_t-p_t .
$$

$C_t$ is the causal KV history, $z_t$ is captured immediately before the final normalization, and $p_t$ is the vector supplied by `backbone.added` for this position. GPT-2 adds a learned position embedding to the input. Qwen's wrapper returns zero. In the repository's `advance` method the consumed position is `st.pos - 1`, per example.

Use the interpolation between the two existing updates

$$
s_{t+1}=(1-\alpha_t)z_t+\alpha_t(s_t+\Delta_t)
       =z_t+\alpha_t(s_t-x_t-p_t).
$$

Read $x_{t+1}=N(s_{t+1})$ once, when consuming the next slot. Keep the addition in FP32 with gradients through both paths. Preserve all historical KV, dropout settings, causal masks and the answer interface. The final consumed slot contributes its KV to answer generation. A rollout with $K$ slots uses exactly $\max(K-1,0)$ state transitions.

| Arm ID | $\alpha_t$ | Coefficients at $K=6$ | Role |
|---|---|---|---|
| `coconut` | $0$ | 0, 0, 0, 0, 0 | Original C |
| `residual` | $1$ | 1, 1, 1, 1, 1 | Original R |
| `residual_first` | $\mathbf{1}[t=1]$ | 1, 0, 0, 0, 0 | Only the first transition uses R |
| `residual_step_decay` | $\gamma^{t-1}$ | 1, 0.5, 0.25, 0.125, 0.0625 | Main method, $\gamma=0.5$ |

Keep `residual_first_short` unchanged. That legacy arm shortens the initial carry and then uses R. The new `residual_first` does the opposite with respect to when full R is active. Keep the legacy `refine` input mixture and `fixed_magnitude` lookup separate.

A minimal numerical reference is given here. Use the production code's existing endpoint paths where practical.

```python
def step_alpha(kind, t, gamma=0.5):
    if kind == "residual_first":
        return float(t == 1)
    if kind == "residual_step_decay":
        return 1.0 if t == 1 else gamma ** (t - 1)
    raise ValueError(kind)

def interpolate(s, x, z, added, alpha):
    s, x, z = s.float(), x.float(), z.float()
    if alpha == 0.0:
        return z
    if alpha == 1.0:
        return s + (z - x - added)
    return z + alpha * (s - x - added)
```

Allow $0\leq\gamma\leq1$. At $\gamma=0$ the geometric rule equals `residual_first`. At $\gamma=1$ it equals R. C is a separate control. The expression $\alpha_t s_t+\Delta_t$ would remove the Coconut carry at zero. Interpolating $s_t$ and $x_t$ without accounting for $p_t$ would change the GPT-2 endpoint.

**Key prediction.** Given identical weights and examples, R, First and StepDecay have exactly the same first two input vectors. They can first diverge at slot 3. A difference at two slots after separate six-slot training can arise from learned weights. This distinction is central to interpreting the experiment.

## 4. Integrate with the repository

Use a single recurrence for training, generation, replay and diagnostics. Prefer a small patch to the shared code over a second trainer.

| Existing surface | Required change |
|---|---|
| `rollout.py` | Extend `Rule` and `RULES` with the two arm IDs and a scalar decay field. Keep the index rule pure. Thread it through `LatentReasoner.advance` and `next_state` with the actual position embedding. Preserve existing arm behavior and the positional argument order of legacy callers. |
| `checkpoints.py` and `config.py` | Resolve `step_decay_gamma` in `rule_for`. Store the resolved arm and coefficient with the run. A fresh config stem isolates each study. Detect incompatible completed runs before accepting the existing `best.pt` shortcut. |
| `train.py` | Share the same warm-up, data order and stage resets across arms. Log the actual transition coefficients once per stage. Keep the original validation selection rule. Capture `hold_2` and `swap_4` loss on validation after stage 3 using that stage's remaining-text mask, before the trainer removes its checkpoint. Skip inapplicable controls for shorter budgets. |
| `evaluate.py` | Extend `CROSS` or add a study-specific cross suite. Score the four trained rules under each of C, R, First and StepDecay at fixed weights on validation. Preserve the existing `core`, `horizon`, `controls`, `per_slot` and `cost` semantics. |
| `diagnostics.py` | Update `slot_metrics` and `trace` to report the actual interpolated carry. Support a one-transition fork from a common prefix. The existing gradient probe compares R and its stopped twin regardless of the arm. Keep that label explicit if running it. |
| `analyze.py` | Register the new arms in `ORDER` and `NAMES` and remove C/R-only assumptions from the study's tables, plots and contrasts. A small study-specific analysis module may reuse `Runs` and paired statistics. Keep old reports reproducible. |
| `scripts/` and `tests/` | Add a dedicated runner and focused tests. Reuse `scripts/common.sh`, `scripts/pool.py` and the tiny model fixtures where they fit. The historical `scripts/run_gpt2.sh` hardcodes seed 17 and two arms. |

The existing `results/build_tables.py` reconstructs the historical study. Keep its snapshot intact. Place new reports in `results/<new_config_stem>/<split>/` and experiment artifacts under `RC_WORKSPACE`. Do not let a new analysis command silently select the historical R minus C row as its primary result.

### Config and launch contract

Create `configs/gpt2_step_decay.yaml`. Start with the following overrides. Keep the new settings functional and visible in each resolved run.

```yaml
inherit: gpt2_main.yaml
seeds: [17, 29, 43]
step_decay_gamma: 0.5
horizons: [0, 1, 2, 4, 6, 8, 12]
```

Use augmented GSM8K with the repository's 385,620 / 500 / 1,319 train, validation and test rows. Use GPT-2 small, full fine-tuning, FP32 weights and BF16 autocast on supported GPUs, dropout off, normalized reads, effective batch 64, initial microbatch 32, AdamW at $10^{-4}$ after 5% warm-up, weight decay 0.01 and gradient clipping at 1.0. Reset AdamW at stage changes. Preserve per-token loss weighting under accumulation.

| Stage | Explicit leading steps removed | Slots | Epochs |
|---|---|---:|---:|
| Shared CoT warm-up | None | 0 | 2 |
| 1 | 1 | 2 | 1 |
| 2 | 2 | 4 | 1 |
| 3 | 3 | 6 | 1 |
| 4 | All | 6 | 2 |

Reuse a matching `gpt2_warmup` checkpoint for each seed when available. Trained weights live outside Git. If weights are absent, train the shared warm-up once per seed before the independent arms. With identical initialization, order and numerics, the first stage is also common to R, First and StepDecay. It is safe to share this stage only when its weights and run settings match and the next stage starts with a fresh optimizer. Independent training is the default.

Provide an executable `scripts/run_step_decay.sh` with these targets. The commands below describe the interface to deliver. Run them from the repository root. Reuse a working environment when available.

```bash
bash scripts/setup_env.sh
source .venv/bin/activate
bash scripts/prepare_models.sh gpt2
bash scripts/prepare_data.sh gsm_aug
python -m pytest -q tests
GPUS=0 SEEDS="17" bash scripts/run_step_decay.sh pilot
GPUS=0 SEEDS="17 29 43" bash scripts/run_step_decay.sh confirm
GPUS=0 SEEDS="17 29 43" bash scripts/run_step_decay.sh native2
bash scripts/run_step_decay.sh report
```

- **Pilot** runs seed 17 on the main recipe, validation only. Train C, R, First and StepDecay, a learned `pause` arm with the same number of slots, and the repository's separately trained `direct` arm with zero slots. The warm-up is a CoT reference. A no-slot evaluation of a trained latent model is a different control.
- **Confirm** reuses matching runs, finishes the same matrix at seeds 17, 29 and 43, then scores the locked models on test. Select by last-stage validation EM, then lower answer NLL, then earlier epoch. Use the same batching in paired evaluations. Never choose a rule, coefficient or checkpoint using test results.
- **Native2** uses a separate config with the same removal schedule, rows, epochs and update counts, and slot counts `[2, 2, 2, 2]`. Train C and R. First and StepDecay are analytically identical to R throughout this recipe. Report this as a matched native two-slot comparison, separate from truncating a six-slot model.
- **Report** rebuilds tables and figures from saved rows without training. Report completed cells and list pending ones. Keep partial runs out of complete paired comparisons.

Use the existing `RC_MODELS`, `RC_DATASETS`, `RC_CODEBASES` and `RC_WORKSPACE` conventions. Support one GPU by default. Avoid submitting the same device twice unless measured space allows concurrent jobs. Resume after interruptions. If the available time is short, finish a matched seed before launching extra conditions. Do not replace the primary full-data experiment with a smaller pilot without labeling both.

## 5. Measure efficacy and distinguish explanations

### A. Predeclare the comparison

The primary endpoint is the paired test difference in greedy numeric exact match at $K=6$ for `residual_step_decay` with $\gamma=0.5$ versus `coconut`. Report StepDecay versus R, First versus C and R, and StepDecay versus First as prespecified secondary comparisons. Compare against trained Pause and Direct separately. Keep the existing GSM8K parser, 32-token answer limit and 256-token CoT limit. Count malformed or truncated predictions as wrong.

Report EM, answer-only NLL, malformed rate, generated length and per-seed results. Match by `source_id`, example ID and seed. Average per-example contrasts across matched seeds, then cluster-bootstrap source questions 10,000 times for a 95% interval conditional on these fits. Give seed-wise differences and dispersion separately. Include discordant counts. Missing cells should be visible. Reserve additional $\gamma$ values, such as 0.25 and 0.75, for separately named validation ablations.

### B. Test whether the later slots help

For each trained latent arm, save greedy predictions at every configured horizon and keep the end marker unchanged relative to the chosen horizon. Label $K>6$ as extrapolation for the main study. Predeclare the following paired quantities, with EM in percentage points.

$$
G_{\rm late}={\rm EM}_6-{\rm EM}_2,\qquad
H_2={\rm EM}_6-{\rm EM}_{6,\mathrm{hold2}} .
$$

For `hold_2` keep six positions and repeat the intact $x_2$ at positions 3 through 6. A large $G_{\rm late}$ alone can arise from a worse two-slot model. Always print both endpoints and $H_2$. Report counts for wrong→right, right→wrong, both right and both wrong, plus conditional correction and reversal rates with denominators. For an arm-to-arm comparison, also evaluate the shared subset wrong for both at two slots and the shared subset correct for both. Mark conditioning on model outputs as descriptive.

Treat the 0–1, 2, 3 and 4+ reference-step groups as exploratory. Do not assign causal meaning to the number of written arithmetic lines.

### C. Separate replacement from genuine recomputation

1. **Fixed inputs.** Run the repository's `swap`, `replay`, `swap_t` and `hold_t` controls with paired question IDs and the intact input vectors elsewhere. These probe dependence on the supplied trajectory. Include `swap_2`, `swap_4` and `swap_6` prominently.
2. **Live continuation.** On a fixed, seed-independent validation subset, fork the same post-consumption state at $t=1,3,5$ for $K=6$. Replace just that transition's coefficient by 0, 1 or its native value. Keep the prompt, position, KV, weights and remaining slot count fixed. Recompute every later slot with the model's own rule. Verify that the native branch reproduces the intact rollout. Measure paired changes in answer NLL, EM and next input direction. Use only boundaries with $t<K$. Never splice a saved later suffix into this intervention.
3. **Training versus inference.** Show the fixed-weight cross-rule matrix on validation apart from matched retraining. A rule swap can induce a distribution shift. Do not infer a training benefit from that matrix alone.

### D. Verify the proposed mechanism

For each actual transition define the effective carry $b_t=(1-\alpha_t)(x_t+p_t)+\alpha_t s_t$, so $s_{t+1}=b_t+\Delta_t$. With a small denominator floor, report

$$
r_t=\frac{\|\Delta_t\|}{\|b_t\|},\qquad
q_t=\frac{\|\Delta_t-\hat b_t(\hat b_t^\top\Delta_t)\|}{\|b_t\|},
\qquad \hat b_t=b_t/\|b_t\|.
$$

On a fixed validation sample of 256 examples record medians and quartiles for $\alpha_t$, RMS of $s_t,b_t,\Delta_t$, $r_t,q_t$, cosine of update and carry, and angle between successive normalized reads. Name the new carry convention explicitly. Some legacy diagnostics use $x_t$ alone for C. Recompute all comparison arms consistently. Omit undefined last-transition values. Keep activation hooks and probes outside latency measurements. Report actual training time, peak memory, and synchronized inference latency at batch sizes 1 and 32 when feasible.

## 6. Small acceptance suite

Extend the existing tiny-model tests. Use FP32 with dropout off. Prefer a few decisive tests over a large test framework.

1. **Algebra and indexing.** On nonzero position embeddings compare hand-written updates for all four arms. Confirm $\gamma=0,1$ endpoints, the five expected coefficients at six slots, and that no extra transition is used. Verify C, R, First and StepDecay agree at $K=0,1$ with identical weights. For R, First and StepDecay also verify the two-slot logits and a representative gradient. Show a case where the third input differs.
2. **Real cache and gradient path.** On a padded tiny GPT-2 batch compare cached versus independently recomputed full-prefix logits, masked loss and an early parameter gradient. Use the independent formula for the reference. Check the no-added-position backbone too. Verify the zero and one endpoints reuse the original numerical paths.
3. **End to end.** Exercise a tiny train/save/reload/evaluate/report cycle, plus one live branch. Check that a resumed run reads the intended coefficient, `core` equals the matched horizon under identical batching, and the comparison table includes every requested arm. Run existing tests too.

## 7. Deliver the evidence

Return the working code and configs in the checkout, exact runnable commands, a short design review, and a compact `results/<study>/<split>/report.md`. Include a per-example prediction file with IDs, seeds, rule, trained and evaluated budgets, intervention, donor where relevant, gold, prediction, status, EM and NLL. Include paired tables, a horizon curve and a figure relating read angle and relative update to useful late corrections. Separate archived baselines from new runs.

End with four answers.

1. Does the main arm improve six-slot test EM against C at the same training budget?
2. Does it keep R's early readout quality while improving absolute late performance and correction counts?
3. Is any benefit already achieved by First, Direct or Pause? Does a rule change at fixed weights explain it?
4. What evidence contradicts the proposed mechanism? Larger angles or stronger slot sensitivity alone do not establish useful reasoning.

If only CPU or partial assets are available, still deliver the implementation, local numerical checks and exact pending commands. List measured results, estimates and unrun work separately. Keep the code compact. Avoid extra model abstractions, custom hashing, redundant smoke tests and unrelated infrastructure.

**Background reading.** [Original Coconut, training and controls](https://arxiv.org/html/2412.06769v4) · [Official implementation](https://github.com/facebookresearch/coconut) · [InfiLoop, historical weighting ablations](https://arxiv.org/abs/2610.11570). The coefficient in this brief interpolates the existing C and R transitions. InfiLoop uses a distinct attention mechanism.
