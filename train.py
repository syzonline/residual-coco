"""Train one arm for one seed.

    python train.py --config configs/gsm_main.yaml --arm warmup --seed 17
    python train.py --config configs/gsm_main.yaml --arm residual --seed 17

Every arm other than `warmup` starts from the warm-up of the same seed. Completed stages are saved, so
running the same command again resumes after the last one. Outputs go to runs/<config>/<arm>/seed<seed>/.
"""

import argparse
import json
import math
import time
from dataclasses import asdict

import torch

from checkpoints import DEVICE, autocast, build_model, check_same_training, describe, load_weights, rule_for, save_weights
from config import arm_stages, is_pruned, load_config, run_dir, write_rows
from data import collate, encode, epoch_order, load_records, supervised_tokens
from diagnostics import slot_use
from evaluate import applies, run_condition, summarize
from rollout import RULES


def lr_factor(step, total, warmup_frac, decay):
    """Linear warm-up, then cosine decay to zero or, with decay "none", the peak rate."""
    warm = max(1, round(total * warmup_frac))
    if step < warm:
        return (step + 1) / warm
    if decay == "none":
        return 1.0
    return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def batches(items, cfg, stage, tok, marker_ids, order):
    """Yield effective batches as (micro-batches, supervised-token count)."""
    for start in range(0, len(order), cfg["batch_size"]):
        chunk = [items[i] for i in order[start : start + cfg["batch_size"]]]
        micro = [
            collate(chunk[m : m + cfg["micro_batch"]], stage["remove"], marker_ids, tok.pad_token_id, DEVICE)
            for m in range(0, len(chunk), cfg["micro_batch"])
        ]
        yield micro, supervised_tokens(chunk, stage["remove"])


@torch.no_grad()
def stage_loss(model, items, cfg, stage, rule, tok, marker_ids):
    """Validation loss per supervised token in the serialization of the current stage."""
    total, count = 0.0, 0
    for start in range(0, len(items), cfg["eval_batch"]):
        chunk = items[start : start + cfg["eval_batch"]]
        batch = collate(chunk, stage["remove"], marker_ids, tok.pad_token_id, DEVICE)
        with autocast(cfg):
            total += model(batch, stage["latents"], rule).item()
        count += supervised_tokens(chunk, stage["remove"])
    return total / count


def slot_reading(model, tok, items, cfg, rule, stage):
    """Mean loss per question of the stage's text with intact, swapped, random and no slot inputs."""
    model.eval()
    rows = slot_use(model, tok, items, cfg, rule, stage)
    model.train()
    return {name: round(sum(r[name] for r in rows) / len(rows), 4) for name in rows[0]}


def write_examples(path, items, cfg, stage, tok, marker_ids, n=3):
    """Decoded training examples of a stage, with the supervised text marked."""
    with open(path, "a") as f:
        for item in items[:n]:
            b = collate([item], stage["remove"], marker_ids, tok.pad_token_id)
            keep = b["loss_mask"][0].bool()
            f.write(
                f"--- stage {stage}\nprompt    {tok.decode(b['prompt_ids'][0])!r}\n"
                f"slots     {stage['latents']}\nmasked    {tok.decode(b['suffix_ids'][0][~keep])!r}\n"
                f"supervised {tok.decode(b['suffix_ids'][0][keep])!r}\n"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--arm", required=True, choices=list(RULES))
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    cfg, arm, seed = load_config(args.config), args.arm, args.seed
    out = run_dir(cfg, arm, seed)
    check_same_training(cfg, arm, seed)
    if (out / "best.pt").exists() or is_pruned(out):
        print(f"{out} is complete")
        return
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True

    model, tok = build_model(cfg, arm, seed)
    marker_ids = model.backbone.marker_ids.tolist()
    params = [p for p in model.parameters() if p.requires_grad]
    rule, stages = rule_for(cfg, arm, seed), arm_stages(cfg, arm)

    progress_file = out / "progress.json"
    progress = json.loads(progress_file.read_text()) if progress_file.exists() else []
    if progress:
        print(f"resuming after stage {len(progress)} of {len(stages)}")
        if len(progress) < len(stages):
            load_weights(model, out / f"stage{len(progress)}.pt")
    elif arm != "warmup":
        load_weights(model, run_dir(cfg, "warmup", seed) / "best.pt")
    facts = {"arm": arm, "seed": seed, "rule": asdict(rule), "transition_alphas": rule.alphas(stages[-1]["latents"])}
    (out / "run.json").write_text(json.dumps(facts | describe(cfg, model), indent=2))

    train_items = encode(load_records(cfg["dataset"], "train", cfg["train_subset"]), tok)
    val_records = load_records(cfg["dataset"], "val")
    val_items = encode(val_records, tok)
    log = open(out / "log.jsonl", "a", buffering=1)

    for index in range(len(progress), len(stages)):
        stage, final = stages[index], index == len(stages) - 1
        number = 0 if arm == "warmup" else index + 1  # data-order key, shared by all arms
        write_examples(out / "examples.txt", train_items, cfg, stage, tok, marker_ids)
        coefficients = {"stage": index + 1, "slots": stage["latents"], "transition_alphas": rule.alphas(stage["latents"])}
        log.write(json.dumps(coefficients) + "\n")
        updates_per_epoch = math.ceil(len(train_items) / cfg["batch_size"])
        total_updates = updates_per_epoch * stage["epochs"]
        optimizer = torch.optim.AdamW(  # reset at every stage boundary
            params, lr=cfg["lr"][cfg["tuning"]], weight_decay=cfg["weight_decay"], fused=DEVICE == "cuda"
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: lr_factor(step, total_updates, cfg["warmup_frac"], cfg["lr_decay"])
        )
        if DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()
        train_seconds, update, epochs = 0.0, 0, []

        for epoch in range(stage["epochs"]):
            model.train()
            order = epoch_order(len(train_items), seed, number, epoch)
            began = time.time()
            for micro, tokens in batches(train_items, cfg, stage, tok, marker_ids, order):
                batch_loss = 0.0
                for batch in micro:
                    with autocast(cfg):
                        loss = model(batch, stage["latents"], rule) / tokens
                    loss.backward()
                    batch_loss += loss.detach()
                grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                update += 1
                if update % 20 == 0 or update == total_updates:
                    entry = {"stage": index + 1, "epoch": epoch + 1, "update": update, "of": total_updates}
                    entry |= {"loss": float(batch_loss), "grad_norm": float(grad_norm)}
                    log.write(json.dumps(entry | {"seconds": round(train_seconds + time.time() - began, 1)}) + "\n")
                if cfg["slot_probe_every"] and stage["latents"] and update % cfg["slot_probe_every"] == 0:
                    paused = time.time()
                    reading = slot_reading(model, tok, val_items[:128], cfg, rule, stage)
                    log.write(json.dumps({"stage": index + 1, "update": update, "slot_use": reading}) + "\n")
                    began += time.time() - paused  # not training time
            train_seconds += time.time() - began

            model.eval()
            result = {"stage": index + 1, "epoch": epoch + 1}
            result["val_loss"] = stage_loss(model, val_items, cfg, stage, rule, tok, marker_ids)
            if final and arm != "warmup":
                rows = run_condition(model, tok, val_records, val_items, cfg, rule, stage["latents"])
                write_rows(out / f"val_epoch{epoch + 1}.jsonl", rows, arm=arm, seed=seed, split="val")
                result |= summarize(rows)
                save_weights(model, out / f"epoch{epoch + 1}.pt")
            epochs.append(result)
            log.write(json.dumps(result) + "\n")
            print(json.dumps(result), flush=True)

        progress.append(
            {**stage, "examples": len(train_items), "updates": total_updates, "train_seconds": train_seconds}
            | {"peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else None}
            | {"epoch_results": epochs}
        )
        controls = [c for c in ("hold_2", "swap_4") if applies(c, stage["latents"])]
        if not final and controls:  # on the text this stage keeps, before its weights are replaced
            rows = slot_use(model, tok, val_items, cfg, rule, stage, controls)
            rows = [{"id": r["id"], "source_id": r["source_id"], **row} for r, row in zip(val_records, rows)]
            write_rows(out / f"stage{index + 1}_slots.jsonl", rows, arm=arm, seed=seed, split="val")
        if not final:
            save_weights(model, out / f"stage{index + 1}.pt")
        elif arm == "warmup":  # fixed length, no selection
            save_weights(model, out / "best.pt")
        progress_file.write_text(json.dumps(progress, indent=2))
        (out / f"stage{index}.pt").unlink(missing_ok=True)  # only needed to resume this stage

    if arm == "warmup":
        return
    # Validation EM, then lower answer NLL, then the earlier epoch.
    best = max(progress[-1]["epoch_results"], key=lambda r: (r["em"], -r["nll"], -r["epoch"]))
    (out / "selection.json").write_text(json.dumps(best, indent=2))
    (out / f"epoch{best['epoch']}.pt").rename(out / "best.pt")
    for leftover in out.glob("epoch*.pt"):
        leftover.unlink()


if __name__ == "__main__":
    main()
