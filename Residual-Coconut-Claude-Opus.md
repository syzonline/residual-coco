# Residual Coconut | Implementation and research brief for Claude Opus

Act as the lead research engineer and a skeptical coauthor. Work in the current repository. Implement the method, prepare the data and models, run the experiments that fit the available allocation, and report what the evidence supports. Start with a short technical review and continue directly into implementation. A well-explained negative result is a successful outcome.

**Primary question.** At six latent positions, does carrying the unnormalized state across positions improve greedy GSM8K answer accuracy over a matched Coconut model? If so, can a change in the effective update size, the direction of the carried state, or the gradient path explain the result?

**Scope.** Keep Coconut's sequence growth, causal attention, pretrained backbone, latent budget, supervision and answer interface. Change only what crosses the boundary between consecutive latent inputs. Use “Residual Coconut” as a working name. Treat all design choices below as proposed experiments unless explicitly attributed to a source.

## 1. Review the premise before training

Read the local backbone forward pass, the [Coconut paper, §§3 and 5](https://arxiv.org/html/2412.06769v4), the [official wrapper](https://github.com/facebookresearch/coconut/blob/main/coconut.py) and the [dataset code](https://github.com/facebookresearch/coconut/blob/main/dataset.py). Write a short **Design review** in the project README. Answer these questions using equations and actual module names.

1. Where exactly do the first decoder block and final normalization receive their inputs? What would accidentally introduce a second copy of the old state, an extra normalization, or a positional term?
2. What information can the proposed state retain beyond the normalized input? Which differences arise solely from the learned RMSNorm gain or the magnitude of the initial state?
3. Which gradients reach earlier steps through the carry, the Transformer update, and historical keys and values? How does the answer actually access the final latent slot?
4. What is already covered by the prior work in §5? Identify one outcome that would rule out each proposed explanation. Check for closer implementations if available. Avoid any priority claim based on a paper title or abstract.

Fix implementation errors at their source. If the hypothesis is weak, explain why and run the smallest decisive comparison. Preserve the requested recurrence as a separately reported condition even if a modified version seems more promising.

## 2. Define the intervention precisely

Use a decoder with pre-normalized blocks, RoPE and a final RMSNorm. At latent input position $t$, let $C_t$ contain only the earlier positions' per-layer KV. Let $B_\theta$ end **immediately before** the backbone's final norm $N$.

$$
x_t=N(s_t),\qquad (z_t,C_{t+1})=B_\theta(x_t,C_t),\qquad
\Delta_t=z_t-x_t .
$$

Here $x_t$ is the vector actually entering the first block. The net update $\Delta_t$ already contains all attention and MLP additions. Use the same trained $N$ with its native gain and epsilon. No extra projection, scale, gate, auxiliary loss or normalization belongs in the main method.

| Method | Raw state for the next slot | Next latent input |
|---|---|---|
| Coconut | $s_{t+1}=z_t=x_t+\Delta_t$ | $N(z_t)$ |
| Residual Coconut | $s_{t+1}=s_t+\Delta_t=z_t+(s_t-x_t)$ | $N(s_{t+1})$ |

The raw-state notation for Coconut is an exact reparameterization. In the new method the model reads a normalized vector and adds the net update to the raw state. Adding $z_t$ directly would count $x_t$ twice. Subtracting $x_t$ from the **post-norm** output would define another experiment.

### Align the first and last slots

Use the raw output at the final valid prompt marker `<bot>` as $s_1$. Its ordinary normalized output is $x_1$ for both methods. This initialization is a design choice. It makes the first slot identical and lets the initial prompt magnitude affect later updates.

```python
# Conceptual interface. The returned history includes the consumed position.
def rollout(prompt, K, method, targets_or_generation_settings):
    s, history = prefill_through_bot(prompt)  # one raw vector per row, before final norm
    s = s.float()
    for t in range(1, K + 1):
        x = backbone_final_norm_native(s)     # exactly once, in the backbone's input dtype
        z, history = run_one_position_before_final_norm(x, history)
        if t < K:
            if method == "coconut":
                s = z.float()
            elif method == "residual_coconut":
                s = s + (z.float() - x.float())
    return continue_from_eot(history, targets_or_generation_settings)
```

- Count $K$ **consumed latent inputs** and $K-1$ used transitions for $K\ge1$. At $K=0$ go directly from the prompt marker to the end marker. At $K=1$ there is no effect from the proposed recurrence for identical weights.
- Process the last slot so its KV is visible. Then feed the ordinary end marker and decode through the normal LM head. The answer reads the latent prefix through attention. Never substitute a newly computed $s_{K+1}$ for the end marker or inject a shortcut into the logits.
- Advance position IDs once per consumed slot. Keep the same attention mask, padding semantics and cache updates in every arm. Index the correct prompt endpoint per row. Reset state per example. Share the rollout between training and generation.
- Capture the input to the final norm in the installed model. A scoped pre-hook or small local wrapper is sufficient. Reuse the native normalized output where appropriate. In common Hugging Face implementations the last exposed hidden state is already normalized and the penultimate one can precede the last block. Inspect the [Qwen2 implementation](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen2/modeling_qwen2.py) and the actual installed version.
- Use FP32 for the external sum and subtraction, with identical backbone precision in both arms. Keep the whole training graph through latent inputs and KV. If cached training severs gradients, use differentiable prefix recomputation as the reference and fix the cache path. Never silently truncate backpropagation to fit memory.

## 3. Establish what the equations predict

**Compare the same coordinates.** With fixed incoming $C_t$, define $P_t=J_N(s_t)$ and $D_t=\partial\Delta_t/\partial x_t$. In the raw coordinates above, derive

$$
A_t^{C}=(I+D_t)P_t,\qquad
A_t^{R}=I+D_tP_t,\qquad
A_t^{R}-A_t^{C}=I-P_t .
$$

The last equality compares the two update rules at the **same** state, context and weights. In Coconut's normalized input coordinates the Jacobian is $J_N(z_t)(I+D_t)$. Keep these coordinate systems separate. With a differentiable cache the backward recursion also includes $(\partial C_{t+1}/\partial s_t)^\top g^C_{t+1}$ in addition to $A_t^\top g^s_{t+1}$ and any local loss. A direct identity term guarantees neither a large total gradient nor a useful change in the answer.

**Check the simpler explanation first.** With unit gain, zero epsilon, $N(s)=s/r$ and $r=\operatorname{RMS}(s)>0$, the proposed forward update is exactly

$$
x_{t+1}=N(x_t+\Delta_t/r_t).
$$

In this limit the only extra degree of freedom beyond $x_t$ is one scalar per example. A growing $r_t$ can shrink angular motion despite nonzero updates. With the native $N(s)=\gamma\odot s/\sqrt{\operatorname{mean}(s^2)+\epsilon}$, a nonuniform gain can change direction and epsilon breaks exact scale invariance. Measure both effects. With nonzero gains and positive epsilon, RMSNorm can even be injective in exact arithmetic. Distinguish poor numerical sensitivity from lost information. A change in effective step size alone cannot demonstrate semantic memory.

## 4. Prepare a tractable, matched experiment

Use existing project code, cached weights and local datasets first. If present, use `/yuntao229/CodeBases`, `/yuntao229/Models` and `/yuntao229/Datasets` as roots. Otherwise use configurable paths relative to the workspace. Create simple preparation commands for missing public assets. Record the actual source, split sizes, tuning mode and software versions.

### Backbones

- **Primary** — [Qwen2.5-0.5B base](https://huggingface.co/Qwen/Qwen2.5-0.5B). Use the base tokenizer with plain text. Check whether the special markers already exist. Add distinct single-token markers as needed, resize once, and initialize new rows identically across methods. Preserve tied weights. The latent placeholder embedding is overwritten in continuous arms.
- **Replication** — [Qwen2.5-1.5B base](https://huggingface.co/Qwen/Qwen2.5-1.5B) for the main pair and the strongest explanatory control. This tests size transfer within one family. GPT-2 is useful for reproducing the original paper but adds position embeddings and uses affine LayerNorm. A GPT-2 port needs its own update definition.
- Prefer full fine-tuning for the small model when feasible. Otherwise use the same LoRA setup for the entire matched block, starting with rank 32, alpha 64, zero adapter dropout on attention and MLP projections. Ensure new marker rows receive training signal. Record trainable parameters and whether the final gain is frozen. The proposed carry itself adds zero learned parameters.

### Datasets and scoring

| Dataset | Preparation | Purpose and score |
|---|---|---|
| GSM8K with Coconut augmentation | Use `bash preprocessing/gsm_icot.bash` from [the official repository](https://github.com/facebookresearch/coconut). The paper lists 385,620 training, 500 validation and 1,319 test examples. | Primary. Greedy generation, numeric exact match on the final answer. |
| ProsQA | Reuse `data/prosqa_*.json` from the same release. Expected counts are 17,886 / 300 / 500. | Secondary. Exact match on the answer entity. Report results by shortest-path length when graph metadata permits. |
| Original GSM8K | If augmentation is unavailable, use [openai/gsm8k, main](https://huggingface.co/datasets/openai/gsm8k). Reserve 500 questions from train with a fixed seed, split solution lines before `####` into steps, and retain the official test. | Separate lower-data protocol. Label it explicitly and compare every arm on the same split. |

Use a common record with `id, question, steps, answer, split` and a source-question ID when available. Keep variants of one source question together when making any new split. Check for exact question overlap across splits and report material issues. Sample training subsets once with seed 2026 and reuse their row IDs across all arms and training seeds. Preserve the full validation and test sets. Report actual counts and any exclusions.

Serialize the question, `<bot>`, $K$ slots, `<eot>`, remaining reasoning lines, `### `, answer and EOS. Mask padding, question, both markers and placeholders. Supervise the retained suffix and answer including its delimiter and EOS with standard shifted causal loss. At test time supply only the question and the fixed latent prefix through `<eot>`. Never derive $K$ from a test rationale. Parse only generated text after the final answer delimiter. Normalize whitespace, numeric thousands separators and equivalent decimal forms. Preserve signs. Count malformed or truncated answers as failures and report their rate. Use 32 new tokens for answer-only decoding and up to 256 for explicit CoT. Score all examples.

### Common training recipe

These are practical starting budgets for Qwen. Label them as an adaptation of Hao et al. §5.1. For a paper replication, use the original backbone, data, epochs and settings in a separate run.

| Phase | Explicit prefix removed | Latent inputs | Starting epochs |
|---|---:|---:|---:|
| Shared CoT warm-up | 0 steps | 0 | 2 |
| GSM stages 1, 2, 3 | First 1, 2, 3 steps respectively | 2, 4, 6 | 1 per stage |
| GSM final | All remaining rationale text | 6 | 2 |
| ProsQA alternative after warm-up | First $j$ steps for $j=1,\ldots,6$ | $j$ | 1 per stage, then 2 answer-only epochs at 6 |

Use the fixed stage budget even for short solutions. Train a separate warm-up per dataset and seed. Branch all matched latent arms from the same warm-up checkpoint for that seed. Reset optimizer state at stage boundaries for every arm. Start with AdamW, effective batch 64, peak LR $2\times10^{-5}$ for full tuning or $10^{-4}$ for LoRA, 5% warm-up per stage, cosine decay, gradient clipping at 1.0 and BF16 when supported. Adjust microbatch and accumulation together. Keep examples, order, optimizer updates, trainable backbone parameters, decoding, tuning budget and evaluation cadence paired.

For each latent arm, select among final answer-only epochs by validation EM at its trained budget (normally $K=6$), breaking ties by lower validation answer NLL and then earlier epoch. Use the same checkpoint for every inference intervention and horizon. Fix the recipe before inspecting test results.

## 5. Compare against the closest methods

Use the same backbone and data for empirical comparisons. Separate reimplementations, inference interventions and literature context in the report. Never use another paper's scores as if they were obtained in this experiment.

| Priority | Condition | Implementation and comparison |
|---|---|---|
| Core | Coconut and Residual Coconut | Train both from the same warm-up. This pair defines the primary comparison. |
| Core | Pause as thought | Follow the identical curriculum with $K$ copies of one learned pause embedding. This controls for extra positions and curriculum. Use the same parameter initialization policy. |
| Core | [AGCLR, §3.1](https://arxiv.org/pdf/2606.07720) | Train a matched gated memory baseline. Start $c=0$ per example. For each candidate normalized output $h$ that will fill a latent slot (start with the prompt marker output in this adaptation), compute $g=\sigma(W_g\operatorname{LN}(h))$ for $g\in\{f,r,w\}$. Feed $u=(1-f)\odot h+r\odot c$, then write $c\leftarrow\operatorname{LN}(c+w\odot u)$. Document the first gate location, learned parameters and any adaptation. |
| Core, inference only | [Wang et al., Eq. 3](https://arxiv.org/html/2506.08552v2) | Apply residual embedding refinement to a trained Coconut checkpoint, keeping $x_1$ fixed and using $x_{t+1}=\alpha x_t+(1-\alpha)N(z_t)$. Choose $\alpha$ from 0, 0.25, 0.5, 0.75 on validation. Label this component separately from their full contrastive search. |
| Reference | Explicit CoT and direct answer | Evaluate the warm-up with visible reasoning. Train a direct-answer reference without latent slots when budget permits. Show visible tokens and cost. Removing slots at test time is a different intervention. |
| Extension | [SIM-CoT](https://github.com/InternLM/SIM-CoT) | If claiming improved stability at higher trained budgets, include auxiliary step supervision as a strong alternative. Report the extra supervision and training cost separately. |

**Address prior art explicitly.** [The Temporal Residual](https://jackcai.me/writing/temporal-residual.pdf) writes a second stream at each sublayer and studies removal of cross-token normalization. That ablation already tests unnormalized carry in a different architecture. Here the full backbone reads $N(s_t)$ once at the input and contributes one net update per latent transition. Compare read/write locations, training regime and failure modes. [STARS](https://arxiv.org/html/2605.26733v1) studies fixed-position depth recurrence and Jacobian regularization. Its loop iterations and the parallel training passes of The Temporal Residual are different from appended Coconut positions. Keep these as structural comparisons unless a genuinely matched experiment is available.

## 6. Use ablations that distinguish causes

**Start with four evaluations from two trained models.** For each of the C and R checkpoints, evaluate both the C rule and the R rule across the full latent span. Report a two-by-two table of training rule versus inference rule. The diagonal measures matched performance. Switching from C to R within a row tests the immediate effect at fixed weights. A gain restricted to the R-trained model suggests adaptation or distribution mismatch. This comparison alone cannot isolate gradient effects.

### A. Separate scale and direction

Write the raw recurrence as $s_{t+1}=b_t+\Delta_t$. For each nonzero row compute $a_t=\lVert s_t\rVert_2/\lVert x_t\rVert_2$ in FP32. Use a tiny denominator floor only for degenerate rows and report if it matters. Keep the ratio differentiable in training.

| Arm | Carry $b_t$ | Length from | Direction from |
|---|---|---|---|
| C — Coconut | $x_t$ | $x_t$ | $x_t$ |
| M — restore magnitude | $a_t x_t$ | $s_t$ | $x_t$ |
| D — restore direction | $s_t/a_t$ | $x_t$ | $s_t$ |
| R — full proposal | $s_t$ | $s_t$ | $s_t$ |

First intervene once at transition 3 of a six-slot rollout. Start each branch from identical $s_3,x_3,z_3$ and the same history through slot 3. Reuse no mutable cache across branches. Change only $b_3$, then resume the checkpoint's normal rule. Repeat on both C and R checkpoints, on a fixed validation subset. Measure the immediate change in $x_4$, answer log probability and EM. Then train M and D alongside C and R at the same budget to test adaptation. A trained contrast combines forward and backward differences. Report $R-M$, $R-D$, and the interaction $R-M-D+C$ in percentage points.

If M explains the effect, estimate a stepwise median $\bar a_t$ from training examples only. Replace $a_t$ by this fixed schedule in M. Compare on the same checkpoint, then retrain the schedule control before claiming that sample-specific memory is required. If the first raw norm dominates, change only the first carry to $s_1/a_1$ **after** computing the common $x_1$ and $\Delta_1$. Keep subsequent updates unchanged.

### B. Isolate the backward path

At identical R weights, compare the ordinary update with `s_next = s.detach() + (z.float() - x.float())` in FP32. Compute `x = N(s)` and `z = B(x, C)` from the live graph. Stop gradients only along the explicit skip. The forward logits must agree before the optimizer step. The local raw-state Jacobian changes from $I+D_tP_t$ to $D_tP_t$. Label this a surrogate-gradient experiment.

On 128 fixed validation examples, use teacher-forced gold answer NLL per example. Measure the gradient norm at $s_1$ and across the consumed slots with intact KV. Separately compute local vector–Jacobian products with fixed incoming history on a small subset. Use the same upstream vector for each pair. The ordinary and skip-stopped VJPs should differ by that vector. This checks implementation. **A training benefit requires a separately trained skip-stopped arm** with matched seeds and updates. Never infer improvement from the local identity alone.

### C. Test whether the model uses the trajectory

- Evaluate trained C and R at $K\in\{0,1,2,4,6,8,12\}$ with the same markers, answer interface and checkpoint. $K=6$ is primary. The other budgets test sensitivity to inference length. Explicitly label $K>6$ as extrapolation. A drop can arise from the shifted end-marker position or training mismatch.
- At $K=6$, replay $x_1$ in all six slots while computing fresh position-specific KV. Also replace the input trajectory with one from a different question of similar length using a fixed derangement, keeping the recipient prompt and recomputing every recipient KV. These preserve positions. Compare against the intact rollout and the trained pause baseline. Deletion alone changes position and context length. [Aswal et al., Table 1](https://aclanthology.org/2026.emnlp-main.83.pdf) motivate checking reliance separately on arithmetic and graph problems.
- To test whether **more trained steps** help, retrain the C/R pair with $c=4$ instead of 2 on the same three GSM replacement stages and a final $K=12$. Report the extra compute. Only make a training-budget scaling claim after this comparison.

## 7. Measure behavior and decide what the evidence supports

**Primary endpoint.** Mean paired difference in GSM8K exact match, R minus C, at six slots. Use paired training seeds 17, 29 and 43. Report per-seed scores, the mean and seed SD, win/loss counts on the same questions, and a 95% paired bootstrap interval. For 10,000 resamples draw question IDs with replacement, retaining the complete vector of methods and seeds per question, and average the paired differences across seeds. Group related variants by source ID. This interval covers question sampling conditional on the fitted models. Show seed variability separately. Keep exploratory comparisons labeled.

**Mechanism.** On the fixed validation subset, save per-step medians and interquartile ranges of $\operatorname{RMS}(s_t)$, $a_t$, $\cos(s_t,x_t)$, $\lVert\Delta_t\rVert$, angular change between consecutive reads and

$$
q_t=\frac{\lVert\Delta_t-u_t(u_t^\top\Delta_t)\rVert_2}{\lVert b_t\rVert_2},
\qquad u_t=b_t/\lVert b_t\rVert_2 .
$$

This is the relative orthogonal update in the carry coordinates. Also measure actual readout motion because the native gain can change angles. Pair the traces with gold answer NLL after terminating at each selected budget. Score the answer tokens with the same delimiter supplied for every NLL measurement. Never supply gold text during greedy evaluation. Inspect correct-to-wrong and wrong-to-correct flips between 6 and 12 slots. Small motion alone cannot establish reasoning failure.

**Cost.** At identical hardware, batch size, precision and decoding settings measure end-to-end latency after warm-up with synchronized timing, peak allocated memory, processed positions, generated tokens, parameter counts and training GPU-hours. Include prefill and answer decoding. Equal slot counts need not yield equal wall time.

| Observation | Interpretation to report |
|---|---|
| R improves over C and M tracks R | Scale is sufficient within the measured resolution. Check the fixed schedule before claiming adaptive memory. |
| D tracks R while M fails | Investigate the coordinate change caused by the learned gain. |
| R improves and the matched skip-stopped training run loses the benefit | Evidence that optimization through the direct skip contributes. Check seed consistency. |
| State norms rise, relative motion shrinks and longer runs lose accuracy | Test dilution by the carry magnitude using the scale intervention. Correlation alone is insufficient. |
| Position-preserving replacements barely affect answers | The task offers weak evidence that the latent trajectory is necessary. Report this even when EM is high. |
| The paired interval spans useful gains and losses | Report an inconclusive estimate. Do not claim equivalence from a nonsignificant difference. |

## 8. Execute in order and keep the code small

**Minimum useful study.** Complete the paired C/R runs, the four inference combinations, the position-preserving controls, the one-transition interventions and the gradient comparison first. These reuse two trained models per seed. Prioritize these over expanding the benchmark list. Reserve claims about trained alternatives for actual retraining.

1. **Pilot.** Use a fixed 4,096-example GSM training subset, one seed and the full validation split. Run the shared warm-up, C and R through the answer-only stage. Inspect real examples, learning curves, validity of answer formatting, gradients and runtime. Use the pilot to fix the protocol. Keep the test split closed.
2. **Main comparison.** Use a fixed 32,768-example subset of augmented GSM training data, or all available train rows in the original-only fallback. Run C/R with three paired seeds first. Run pause, AGCLR, M, D and the backward ablation in that order with the same schedule. Evaluate the inference-only controls from existing checkpoints. Extend each comparison used for a firm claim to three paired seeds. Reuse the same warm-up for each seed within a budget.
3. **Replication.** Run the pair on ProsQA and on the larger model for GSM. Prioritize the strongest explanatory control, then full augmented data or the separately trained 12-slot condition according to the claim. Keep different data budgets in separate tables. A null ProsQA result alone should not terminate the arithmetic study.
4. **Resource limits.** Estimate run time from actual pilot throughput. On a time-limited cluster checkpoint at stage boundaries and resume from the last completed state. If a run cannot fit, finish the highest-priority paired comparison available and provide exact commands for pending runs. With no accelerator, complete the code, preparation and small numerical checks, and clearly mark GPU results pending.

Use the repository's existing structure. For a new project put model-specific extraction in `backbone.py`, the shared latent loop and pure update functions in `rollout.py`, and preparation, collation and masking in `data.py`. Keep `train.py`, `evaluate.py` and `analyze.py` thin. Training and inference must import the same recurrence. Avoid one trainer per variant. Prefer readable tensor operations, explicit shapes, a short shared config and ordinary local metric files. Keep diagnostic hooks out of timed runs. Skip custom hashing, integrity manifests, redundant input validators, defensive wrappers, security scaffolding, generic plugin frameworks and repetitive smoke runs.

**Keep three focused correctness checks.** Use a tiny deterministic model in FP32 with dropout disabled.

1. Compare C against plain normalized feedback and check C/R equality at $K=0,1$ for identical weights. At $K=2$, verify the first changed input against the hand-written update.
2. For one padded batch at $K=3$, compare cached versus full-prefix logits and a representative early gradient for each main arm. Check that loss masks and first-answer alignment agree.
3. On a tiny nonlinear update, compare the two raw Jacobians with autodiff. Check the ideal RMS scalar identity and the native-gain crossover lengths. Fold the skip-stopped VJP check into this test.

**Return a runnable research package.** Include the short design review, exact preparation/training/evaluation commands, shared configs, per-example predictions with IDs and seeds, one results table with uncertainty and cost, one ablation table, and a figure relating state scale, relative update and answer quality to latent budget. End with a concise verdict on efficacy, the simplest supported mechanism, the strongest counterevidence and the next decisive experiment. Clearly distinguish measurements, derivations and unrun plans. Never fabricate results.
