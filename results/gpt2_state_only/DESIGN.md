# Older slots hidden: design note

Written on 2026-12-27, before any run of this study. When it was written, the main study had results for seed 17 on validation only.

**Question.** Does the residual carry help when it is the only memory between slots?

## Why

The step-decay study suggests that the carry duplicates something the model already has. Every slot stays readable through attention, so later slots
and the answer can look back at earlier results without any carry. The evidence so far comes from trained models with one route removed (seed 17,
256 validation questions). Restricting the answer to the last slot costs the arms 10 to 13 points. On all 500 questions, removing the carry costs 1 to 3.
Those models never trained with such cuts, so the sizes are rough. Training without the attention route tests the explanation directly.

## What changes

C and R of `gpt2_step_decay`, with one setting changed: `visible_slots: newest`.

- Slot $t$ attends to the question and to itself. The answer, and the reasoning steps a stage still writes out, attend to the question and the last slot.
- Earlier results can therefore reach later positions only through the state: $s_{t+1}=z_t$ in C, $s_{t+1}=s_t+\Delta_t$ in R.
- Starting weights, rows and their order, curriculum, updates, optimizer, precision (BF16) and GPU (RTX 4090, four runs side by side) are those of the main
  study. Seeds 17 and 29.

C is not without memory here. $z_t=x_t+p_t+\Delta_t$, so its layers can copy their input into the next state. R does this by construction and with full weight.

## Predictions

| R − C with older slots hidden | Reading |
|---|---|
| Clearly above zero, and above R − C with all slots visible | The carry works as a memory when nothing else does. The explanation holds, and it names the condition under which a residual state helps |
| Near zero | One state vector carries enough without the residual. Attention is then not the reason why the carry adds nothing |
| Below zero | The growing sum itself does harm. It is the first explanation to look at for the main study as well |

If C and R both lose nothing against their versions with visible slots, the link between slots is not what limits these models.

## Endpoint

- **Primary:** R − C, exact match on the 1,319 test questions at six slots, seeds 17 and 29.
- **Secondary:** the same difference minus R − C of the main study at the same seeds.
- Epochs are chosen on validation as before. The test set is scored after all four runs have finished.
- **Precision.** With two seeds the 95% interval of the primary difference is about ±1.5 points if the seeds err on different questions, and ±2.1 if they err on
  the same ones. Two seeds say little about the spread between training runs.
- Built-in check: replacing the input of slots 1 to 5 by another question's must change nothing, because no later position can see them.
