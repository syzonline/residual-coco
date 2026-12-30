"""The checks that the online study asks for before any test score. They use the released files, the prepared records and the trained models.

    python scripts/check_online.py --seed 17        # writes checks.json to results/recall/online_memory/, or checks_<seed>.json. About two minutes on a GPU
    python scripts/check_online.py --seed 17 --epochs 6    # the models of the longer training, in results/recall/online_memory/six_epochs/

alignment   A second parser, which shares no code with recall/dialogue.py, finds the same utterances and states in both releases, and the tokens of the
            writer decode to exactly "User: U_1" and "System: S_(t-1) / User: U_t".
leakage     Replacing everything after user turn t, from the reply S_t on, and all labels leaves the memories up to turn t the same bit for bit.
writes      The writer handles one row per user turn, also where a turn has two services.
scorers     The saved validation scores are those of the official DSTC8 program (SGD) and of a second implementation (MultiWOZ).
selection   The saved validation answers have exactly the scores and counts that chose the epoch, so scoring a run repeats what its training saw. The loss
            may differ by 1e-7: the GPU adds the token losses of an answer in no fixed order, which now and then moves the last saved digit of a row.
blends      With all weight on the new vector, both blends give the memories of Coconut bit for bit, with the weights of the trained Coconut.
references  The two references of the longer training get exactly the last exchange, or everything said so far, and write every user turn on its own.
pairs       The two conditions of the Series share document, incoming values, last event, questions and answers, and no document is in another split.
"""

import argparse
import json
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backbone import load_tokenizer
from checkpoints import DEVICE, autocast
from config import find_asset, find_model
from recall import data, runs
from recall.dialogue import DIALOGUES, MULTIWOZ, SGD, dialogue_episodes, load_fields, stream_batch
from recall.evaluate import stream_score
from recall.model import REFERENCES, Method
from recall.online_report import LENGTHS, config_of, report_folder

ARMS = ("coconut", "residual", "online_rmt", "gated_blend", "fixed_blend")
runs_of = lambda epochs: ARMS if epochs == 3 else ARMS + REFERENCES  # what was trained on the dialogues
one_line = lambda text: " ".join(text.split())


# ------------------------------------------------------------------------------------------ a second parser of the releases


def released(task):
    """{split: {dialogue: [(user index, S_(t-1) or None, U_t, {(service, slot): set of accepted values})]}}, straight from the files."""
    out = {split: {} for split in ("train", "val", "test")}
    if task == SGD:
        root = find_asset("datasets", "sgd/train/schema.json").parent.parent
        for split, name in (("train", "train"), ("val", "dev"), ("test", "test")):
            for path in (root / name).glob("dialogues_*.json"):
                for dialogue in json.loads(path.read_text()):
                    before, turns = None, []
                    for i, turn in enumerate(dialogue["turns"]):
                        if turn["speaker"] == "SYSTEM":
                            before = turn["utterance"]
                            continue
                        state = {(f["service"], slot): set(values) for f in turn["frames"] for slot, values in f["state"]["slot_values"].items()}
                        turns.append((i, before, turn["utterance"], state, sorted(f["service"] for f in turn["frames"])))
                    out[split][dialogue["dialogue_id"]] = turns
        return out
    root, domains = find_asset("datasets", f"{MULTIWOZ}/data.json").parent, ("attraction", "hotel", "restaurant", "taxi", "train")
    held = {line.strip(): split for split in ("val", "test") for line in open(root / f"{split}ListFile.json") if line.strip()}
    for name, dialogue in json.loads((root / "data.json").read_text()).items():
        turns, log = [], dialogue["log"]
        for i, turn in enumerate(log):
            if i % 2:  # a system turn, whose metadata holds the state after the user turn before it
                state = {}
                for domain in domains:  # whatever the annotation holds, so a slot that the 30 fields miss would show up
                    for part, slots in turn["metadata"].get(domain, {}).items():
                        for slot, value in slots.items():
                            found = {one_line(v).lower() for v in (value if isinstance(value, str) else "").replace("<", "|").replace(">", "|").split("|")} - {"", "none", "not mentioned"}
                            if slot != "booked" and found:
                                state[MULTIWOZ, f"{domain}-{'book ' * (part == 'book')}{slot}"] = found
                turns.append((i - 1, log[i - 2]["text"] if i > 1 else None, log[i - 1]["text"], state, [MULTIWOZ]))
        out[held.get(name, "train")][name] = turns
    return out


def alignment(task, tok):
    theirs, fields, report = released(task), load_fields(task), {}
    for split, dialogues in theirs.items():
        rows = data.load_rows(task, split)
        assert {row["id"] for row in rows} == dialogues.keys() and len(rows) == len(dialogues)
        for row in rows:
            assert len(row["turns"]) == len(dialogues[row["id"]]), row["id"]
            for turn, (i, before, user, state, services) in zip(row["turns"], dialogues[row["id"]]):
                assert (turn["index"], turn["system"], turn["user"]) == (i, before and one_line(before), one_line(user)), row["id"]
                assert {(s, f): set(v) for s, frame in turn["frames"].items() for f, v in frame.items()} == state and sorted(turn["frames"]) == services, (row["id"], i)
        report[split] = {"dialogues": len(rows), "user_turns": sum(len(row["turns"]) for row in rows)}
    for row, group in zip(rows := data.load_rows(task, "val"), dialogue_episodes(tok, task, rows, fields)):
        said = [f"User: {one_line(user)}" if before is None else f"System: {one_line(before)}\nUser: {one_line(user)}" for _, before, user, *_ in theirs["val"][row["id"]]]
        for t, episode in enumerate(group):
            assert [episode.document, *(episode.events[i] for i in range(1, t + 1))] == [group[-1].document, *(group[-1].events[i] for i in range(1, t + 1))] and len(episode.events) == t
        assert [tok.decode(ids) for ids in (group[-1].document, *group[-1].events.values())] == said, row["id"]
    return report


# ------------------------------------------------------------------------------------------------------------ trained models


@torch.no_grad()
def memories(model, tok, method, groups, cfg, rows_seen=None):
    write, _ = stream_batch(groups, model.backbone.marker_ids.tolist(), tok.pad_token_id, DEVICE)
    if rows_seen is not None:
        run = type(model.backbone).run
        model.backbone.run = lambda inputs, *rest: rows_seen.append(len(inputs)) or run(model.backbone, inputs, *rest)
    with autocast(cfg):
        out = model.write_turns(method, **write).vectors[:, 0]
    model.backbone.__dict__.pop("run", None)
    return out, write["turns"]


def replaced_after(rows, t):
    """Every dialogue with texts of other turns from the reply to user turn t on, and without any label."""
    other = [turn for row in reversed(rows) for turn in row["turns"]]
    return [row | {"turns": [turn | {"frames": dict.fromkeys(turn["frames"], {})} | ({} if i < t else {k: other[(7 * j + i) % len(other)][k] or "?" for k in ("system", "user")})
                             for i, turn in enumerate(row["turns"])]} for j, row in enumerate(rows)]


def model_checks(task, seed, epochs, tok, t=4, dialogues=64):
    cfg, fields, report = runs.load(config_of(task, epochs), seed), load_fields(task), {}
    rows = sorted(data.load_rows(task, "val"), key=lambda row: -max(len(turn["frames"]) for turn in row["turns"]))[:dialogues]  # those with two services at once first
    groups, changed = (dialogue_episodes(tok, task, r, fields) for r in (rows, replaced_after(rows, t)))
    turns = sum(len(row["turns"]) for row in rows)
    for arm in ARMS:
        model, _, method = runs.load_trained(cfg, "state", arm, seed)
        first, lengths = memories(model, tok, method, groups, cfg, seen := [])
        second, _ = memories(model, tok, method, changed, cfg)
        early = sum(sum(k > i for k in lengths) for i in range(t))
        assert sum(seen) == turns == len(first), (sum(seen), turns)
        assert torch.equal(first[:early], second[:early]) and not torch.equal(first[early:], second[early:])
        report[arm] = {"rows_written": sum(seen), "memories_up_to_the_change": early, "same_bits": True}
        if arm == "coconut":
            fixed, gated = replace(Method("fixed_blend", "state"), mix=1.0), Method("gated_blend", "state")
            model.gate = torch.nn.Linear(2 * first.shape[1], first.shape[1]).to(DEVICE)
            torch.nn.init.zeros_(model.gate.weight)
            torch.nn.init.zeros_(model.gate.bias)
            half, same = (memories(model, tok, method, groups, cfg)[0] for method in (Method("fixed_blend", "state"), gated))
            assert torch.equal(half, same) and not torch.equal(half, first)  # an untrained gate is the fixed blend
            model.gate.bias.data.fill_(100)
            assert all(torch.equal(memories(model, tok, method, groups, cfg)[0], first) for method in (fixed, gated))
    return {"user_turns": turns, "frames": sum(len(turn["frames"]) for row in rows for turn in row["turns"]), "turns_with_two_services": sum(len(turn["frames"]) > 1 for row in rows for turn in row["turns"]),
            "changed_after_turn": t, "arms": report}


def reference_checks(task, seed, epochs, tok, gold):
    """The writer's text at every user turn against the second parser, and one row of the writer for each of these turns."""
    cfg, fields, rows = runs.load(config_of(task, epochs), seed), load_fields(task), data.load_rows(task, "val")
    said = {name: [f"User: {one_line(user)}" if before is None else f"System: {one_line(before)}\nUser: {one_line(user)}" for _, before, user, *_ in turns] for name, turns in gold.items()}
    expected = {"last_exchange": lambda texts, t: texts[t], "whole_dialogue": lambda texts, t: "\n".join(texts[: t + 1])}
    out = {}
    for arm in REFERENCES:
        prefixes = [(e, expected[arm](said[row["id"]], t)) for row, group in zip(rows, dialogue_episodes(tok, task, rows, fields, arm)) for t, e in enumerate(group)]
        assert all(tok.decode(e.document) == text and not e.events for e, text in prefixes), (task, arm)
        assert max(len(e.document) for e, _ in prefixes) < 1024
        model, _, method = runs.load_trained(cfg, "state", arm, seed)
        first, _ = memories(model, tok, method, [[e] for e, _ in prefixes[:64]], cfg, seen := [])
        assert seen == [64] and len(first) == 64
        out[arm] = {"texts_compared": len(prefixes), "longest_text_in_tokens": max(len(e.document) for e, _ in prefixes)}
    return out


def multiwoz_scores(seed, epochs, gold):
    """Joint goal accuracy from the saved answers and the released annotation: all 30 values at once, as a set of pairs."""
    out = {}
    for arm in runs_of(epochs):
        saved = data.read_rows(runs.folder(runs.load(config_of(MULTIWOZ, epochs)), "state", arm, seed) / "eval" / "val.jsonl")
        right = []
        for row in saved:
            state = next(state for i, _, _, state, _ in gold[row["dialogue"]] if i == row["turn"])
            right.append(row["predicted"].keys() == {slot for _, slot in state} and all(value in state[MULTIWOZ, slot] for slot, value in row["predicted"].items()))
            assert right[-1] == bool(row["joint"]), row
        out[arm] = sum(right) / len(right)
    return out


def scored_again(task, seed, epochs):
    out = {}
    for arm in runs_of(epochs):
        run = runs.folder(runs.load(config_of(task, epochs)), "state", arm, seed)
        chosen, counts = json.loads((run / "selection.json").read_text())["selected"], json.loads((run / "eval" / "val_counts.json").read_text())
        found = stream_score(data.read_rows(run / "eval" / "val.jsonl"), counts)
        loss = found["nll"] - chosen["nll"]
        assert all(found[k] == chosen[k] for k in found if k != "nll") and abs(loss) < 1e-7, f"{task} {arm}: chosen with {chosen}, saved answers give {found}"
        out[arm] = {k: chosen[k] for k in ("epoch", "score", "nll")} | {"loss_of_saved_answers_differs_by": loss}
    return out


def series_pairs():
    pools, rows = data.load_pools(), data.load_rows("series", "fresh")
    others = {data.signature(r) for task in data.TASKS for split in data.SPLITS for r in data.load_rows(task, split)}
    assert not others & {data.signature(r) for r in rows} and len({data.signature(r) for r in rows}) == len(rows)
    for r in rows:
        one, five = (data.series_episode(pools, r, 5, again=again, asked=[r["a"], r["changed"][-1]]) for again in (False, True))
        assert one.document == five.document and one.events[5] == five.events[5] and [e[3] for e in one.events.values()] == [e[3] for e in five.events.values()]
        assert [(q.tokens, q.answer) for q in one.queries] == [(q.tokens, q.answer) for q in five.queries]
        assert len({e[1] for e in one.events.values()}) == 5 and len({e[1] for e in five.events.values()}) == 1
    first = Counter((r["load"], r["turns"][0]) for r in rows)
    return {"documents": len(rows), "documents_of_other_splits": len(others), "documents_per_load_and_first_change": sorted(set(first.values()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, choices=LENGTHS, default=3)
    args = parser.parse_args()
    seed, epochs, tok, report = args.seed, args.epochs, load_tokenizer(find_model("gpt2")), {}
    with ThreadPoolExecutor(len(runs_of(epochs))) as pool:  # the official program in processes of its own
        official = {arm: pool.submit(subprocess.run, [sys.executable, ROOT / "scripts/check_sgd_scorer.py", "--split", "val", "--arm", arm, "--seed", str(seed), "--epochs", str(epochs)],
                                     capture_output=True, text=True) for arm in runs_of(epochs)}
        report["alignment"] = {task: alignment(task, tok) for task in DIALOGUES}
        report["leakage_and_writes_and_blends"] = {task: model_checks(task, seed, epochs, tok) for task in DIALOGUES}
        if epochs != 3:
            report["references"] = {task: reference_checks(task, seed, epochs, tok, released(task)["val"]) for task in DIALOGUES}
        report["scorers"] = {"multiwoz24_second_implementation": multiwoz_scores(seed, epochs, released(MULTIWOZ)["val"])}
        for arm, done in ((arm, job.result()) for arm, job in official.items()):
            assert done.returncode == 0, done.stderr[-2000:]
            report["scorers"][f"sgd_official_{arm}"] = json.loads(done.stdout)
    report["selection"] = {task: scored_again(task, seed, epochs) for task in DIALOGUES}
    report["pairs"] = series_pairs()
    out = report_folder(epochs) / f"checks{'' if seed == 17 else f'_{seed}'}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"seed": seed} | ({"epochs": epochs} if epochs != 3 else {}) | {"all_passed": True} | report, indent=2) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
