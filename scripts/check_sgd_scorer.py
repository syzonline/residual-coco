"""Score SGD predictions with the official DSTC8 program and compare the result with ours.

    python scripts/check_sgd_scorer.py --split val --made-up                    # invented answers, before any model is trained
    python scripts/check_sgd_scorer.py --split val --arm residual --seed 17     # saved answers of a finished run, with --epochs 6 of the longer training

Writes the answers in the official submission format to a temporary folder and calls main() of third_party/schema_guided_dst/evaluate.py, which reads
the released dialogue and schema files itself. That program needs TensorFlow 1 for flags, file reading and logging only, so a few lines stand in for it.
Stops with an error if any frame or any of the three joint goal accuracies differs from ours.
"""

import argparse
import glob
import json
import random
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "third_party")]  # the official program imports its metrics as schema_guided_dst.metrics
from config import find_asset
from recall.data import load_rows, read_rows
from recall.dialogue import RELEASE, SGD, load_fields, score_frame
from recall.online_report import LENGTHS, config_of
from recall.runs import folder, load


def official():
    """The official module, with a stand-in for the parts of TensorFlow 1 that it uses."""
    flags = SimpleNamespace()
    define = lambda name, default, *_, **__: setattr(flags, name, default)
    files = SimpleNamespace(GFile=open, Glob=glob.glob)
    tf = ModuleType("tensorflow.compat.v1")
    tf.flags = SimpleNamespace(FLAGS=flags, DEFINE_string=define, DEFINE_boolean=define, DEFINE_enum=define)
    tf.gfile, tf.io = files, SimpleNamespace(gfile=files)
    tf.logging = SimpleNamespace(INFO=0, set_verbosity=lambda *_: None, info=lambda *_: None)
    sys.modules |= {"tensorflow": ModuleType("tensorflow"), "tensorflow.compat": ModuleType("tensorflow.compat"), "tensorflow.compat.v1": tf}
    sys.modules["tensorflow"].compat, sys.modules["tensorflow.compat"].v1 = sys.modules["tensorflow.compat"], tf
    from schema_guided_dst import evaluate
    return evaluate


def invented(rows, fields, seed=17):
    """{(dialogue, turn, service): answers} with every kind of mistake: missing, extra, misspelled, other case, another alias, another value."""
    rng, out = random.Random(seed), {}
    values = sorted({v for row in rows for turn in row["turns"] for state in turn["frames"].values() for found in state.values() for v in found})
    for row in rows:
        for turn in row["turns"]:
            for service, state in turn["frames"].items():
                answers, careful = {}, rng.random() < 0.5
                for field in fields[service]["questions"]:
                    luck, value = rng.random() + 0.3 * careful, rng.choice(state.get(field, [None]))
                    if value is None:
                        value = rng.choice(values) if luck < 0.03 else None
                    elif luck < 0.25:
                        i = rng.randrange(len(value))
                        value = rng.choice([None, value.upper(), value[:i] + value[i + 1 :] or None, value + " " + rng.choice(values), rng.choice(values)])
                    if value:
                        answers[field] = value
                out[row["id"], turn["index"], service] = answers
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", required=True, choices=["val", "test"])
    parser.add_argument("--made-up", action="store_true")
    parser.add_argument("--arm")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int, choices=LENGTHS, default=3)
    parser.add_argument("--dialogues", type=int, help="only the first ones")
    args = parser.parse_args()
    fields, rows = load_fields(SGD), load_rows(SGD, args.split, args.dialogues)
    if args.made_up:
        answers, saved = invented(rows, fields[args.split]), {}
    else:
        kept = {row["id"] for row in rows}
        found = [r for r in read_rows(folder(load(config_of(SGD, args.epochs)), "state", args.arm, args.seed) / "eval" / f"{args.split}.jsonl") if r["dialogue"] in kept]
        answers, saved = ({(r["dialogue"], r["turn"], r["service"]): r[key] for r in found} for key in ("predicted", "joint"))
    ours = {(row["id"], turn["index"], service): score_frame(SGD, fields[args.split][service], gold, answers[row["id"], turn["index"], service])[0]
            for row in rows for turn in row["turns"] for service, gold in turn["frames"].items()}
    assert ours.keys() == answers.keys() and all(abs(ours[key] - joint) < 1e-5 for key, joint in saved.items()), "the saved scores are not those of the saved answers"

    program, release = official(), find_asset("datasets", "sgd/train/schema.json").parent.parent
    with tempfile.TemporaryDirectory() as out:
        submission = []
        for path in sorted((release / RELEASE[args.split]).glob("dialogues_*.json")):
            for dialogue in json.loads(path.read_text()):
                if dialogue["dialogue_id"] in {row["id"] for row in rows}:
                    turns = [{"speaker": turn["speaker"], "utterance": turn["utterance"], "frames": [
                        {"service": f["service"], "state": {"active_intent": "NONE", "requested_slots": [], "slot_values": {
                            field: [value] for field, value in answers[dialogue["dialogue_id"], i, f["service"]].items()}}} for f in turn["frames"]] if turn["speaker"] == "USER" else []}
                             for i, turn in enumerate(dialogue["turns"])]
                    submission.append({"dialogue_id": dialogue["dialogue_id"], "services": dialogue["services"], "turns": turns})
        (Path(out) / "answers").mkdir()
        (Path(out) / "answers" / "dialogues_001.json").write_text(json.dumps(submission))
        flags = program.FLAGS
        flags.prediction_dir, flags.dstc8_data_dir, flags.eval_set, flags.output_metric_file = f"{out}/answers", str(release), RELEASE[args.split], f"{out}/metrics.json"
        assert flags.use_fuzzy_match is True and flags.joint_acc_across_turn is False  # the challenge's own setting
        program.main([])
        theirs = json.loads(Path(f"{out}/metrics.json").read_text())
        frames = {(d["dialogue_id"], i, f["service"]): f["metrics"]["joint_goal_accuracy"]
                  for d in json.loads((Path(out) / "answers" / program.PER_FRAME_OUTPUT_FILENAME).read_text()).values() for i, t in enumerate(d["turns"]) for f in t["frames"]}
    assert frames.keys() == ours.keys()
    worst = max(abs(frames[key] - ours[key]) for key in ours)
    seen = np.array([service in fields["train"] for *_, service in ours])
    values, report = np.array(list(ours.values())), {"split": args.split, "dialogues": len(rows), "frames": len(ours), "largest_difference_of_a_frame": worst}
    for name, chosen in ((program.ALL_SERVICES, seen | True), (program.SEEN_SERVICES, seen), (program.UNSEEN_SERVICES, ~seen)):
        report[name] = {"frames": int(chosen.sum()), "ours": float(values[chosen].mean()) if chosen.any() else None, "official": theirs.get(name, {}).get("joint_goal_accuracy")}
    report["frames_with_partial_credit"] = int(((values > 0) & (values < 1)).sum())
    print(json.dumps(report, indent=2))
    same = all(v["ours"] == v["official"] or abs(v["ours"] - v["official"]) < 1e-9 for k, v in report.items() if k.startswith("#"))
    sys.exit(0 if same and worst < 1e-9 else "OUR SCORES DIFFER FROM THE OFFICIAL ONES")


if __name__ == "__main__":
    main()
