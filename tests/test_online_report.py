"""The report of the online study: hand-scored answers of tiny dialogues and documents, whole-dialogue intervals, and the decision rule."""

import csv
import json
import lzma
import sys

import numpy as np
import pytest

from recall import analyze, data, dialogue, online_report, runs
from recall.dialogue import MULTIWOZ, SGD
from recall.online_report import C, LAST, R, WHOLE, Benchmark, Dialogues, Edits, numbers, pick
from test_checks import gpt2  # noqa: F401, a fixture
from test_online import FIELDS, SERVICES, talks
from test_recall import POOLS, small  # noqa: F401, a fixture

FRAMES = [(d["id"], t["index"], s) for d in talks("test") for t in d["turns"] for s in t["frames"]]
GOLD = {(d["id"], t["index"], s): {f: v[0] for f, v in state.items()} for d in talks("test") for t in d["turns"] for s, state in t["frames"].items()}


@pytest.fixture
def study(small, monkeypatch, tmp_path):  # noqa: F811
    """Configs, records and the folders of runs in tmp_path. Returns a function that saves the answers of one dialogue run."""
    _, config = small
    (tmp_path / "configs").symlink_to(tmp_path)
    for name, value in (("ROOT", tmp_path), ("RESULTS", tmp_path / "results"), ("SERIES_LOADS", (6,))):
        monkeypatch.setattr(online_report, name, value)
    monkeypatch.setattr(analyze, "DRAWS", 300)
    analyze.resampled.cache_clear()
    for name in (MULTIWOZ, SGD, "series", "series_online", f"{MULTIWOZ}_6ep", f"{SGD}_6ep", "series_6ep"):
        path = config(name, "series" if "series" in name else name.removesuffix("_6ep"), "[6]", "[]", "[6]")
        path.write_text(path.read_text().replace("seeds: [17]", "seeds: [17, 29]"))
    data.write_rows(data.FOLDER / SGD / "test.jsonl", talks("test"))
    (data.FOLDER / SGD / "fields.json").write_text(json.dumps(FIELDS | {"train": {"Go_1": SERVICES["Go_1"]}}))
    turns = [{"index": 2 * i, "system": None, "user": "", "frames": {MULTIWOZ: state}} for i, state in enumerate(({"hotel-area": ["east"]}, {"hotel-area": ["east"], "taxi-leaveAt": ["9:00"]}))]
    data.write_rows(data.FOLDER / MULTIWOZ / "test.jsonl", [{"id": "m", "split": "test", "turns": turns}])
    (data.FOLDER / MULTIWOZ / "fields.json").write_text(json.dumps(dialogue.multiwoz_fields(None)))

    def save(task, arm, seed, answers, length=""):
        rows, fields = data.load_rows(task, "test"), dialogue.load_fields(task)["test"]
        out = runs.folder({"name": f"recall_{task}{length}"}, "state", arm, seed)
        saved = [{"dialogue": row["id"], "turn": turn["index"], "service": s, "predicted": (found := answers(row["id"], turn["index"], s, {f: v[0] for f, v in gold.items()})),
                  "joint": round(dialogue.score_frame(task, fields[s], gold, found)[0], 6)} for row in rows for turn in row["turns"] for s, gold in turn["frames"].items()]
        data.write_rows(out / "eval" / "test.jsonl", saved)
        finish(out)
        (out / "eval" / "test_counts.json").write_text(json.dumps({"writes": 8, "later_write_tokens": 100, "later_writes": 5, "questions": 18, "cut_answers": 1, "malformed_answers": 0}))

    yield save
    analyze.resampled.cache_clear()


def finish(out):
    """What training leaves behind."""
    (out / "run.json").write_text(json.dumps({"config": {"precision": "fp32"}, "commit": "0123456789", "blend_gate_parameters": 0}))
    epochs = [{"epoch": 1, "score": 0.25, "nll": 1.0}, {"epoch": 2, "score": 0.5, "nll": 0.5}]
    (out / "selection.json").write_text(json.dumps({"epochs": epochs, "selected": epochs[1], "updates": 2, "train_seconds": 3600, "peak_memory_gb": None}))


def without(state, *fields, **more):
    return {f: v for f, v in state.items() if f not in fields} | more


def residual_17(d, t, s, gold):  # misses one new value and returns an old one
    return without(gold, "open") if (d, t) == ("a", 2) else gold | {"at": "5"} if (d, t) == ("a", 6) else gold


def coconut(d, t, s, gold):  # forgets the first value of a frame that it had before
    return without(gold, "city", "to") if (d, t, s) in {("a", 2, "Eat_1"), ("a", 4, "Eat_1"), ("c", 4, "Go_1")} else gold


def save_sgd(save):
    save(SGD, R, 17, residual_17)
    save(SGD, R, 29, lambda d, t, s, gold: gold)
    save(SGD, C, 17, coconut)
    save(SGD, C, 29, lambda d, t, s, gold: coconut(d, t, s, gold) | ({"to": "Rome"} if d == "b" else {}))


def test_scores_of_every_subset_by_hand(study):
    save_sgd(study)
    assert len(FRAMES) == 9 and FRAMES[4] == ("a", 6, "Go_1") and GOLD[FRAMES[4]] == {"to": "Rome", "at": "6"}
    scores, differences = numbers(Benchmark(SGD, "test"))

    def seeds(rows, subset, score, key, arm):
        row = pick(rows, subset=subset, score=score, **{key: arm})
        assert row["mean"] == pytest.approx((row["seed 17"] + row["seed 29"]) / 2)
        return (row["units"], row["dialogues"]), [round(row["seed 17"], 1), round(row["seed 29"], 1)]

    of = lambda subset, score, arm: seeds(scores, subset, score, "arm", arm)
    assert of("all user frames", "JGA", "R") == ((9, 3), [77.8, 100.0]) and of("all user frames", "JGA", "C") == ((9, 3), [66.7, 55.6])
    assert of("seen services", "JGA", "C") == ((6, 3), [83.3, 66.7]) and of("unseen services", "JGA", "C") == ((3, 1), [33.3, 33.3])  # only Go_1 is in training
    assert of("qualifying", "JGA", "R") == ((2, 2), [50.0, 100.0]) and of("qualifying", "JGA", "C") == ((2, 2), [0.0, 0.0])
    assert of("qualifying", "kept fields", "R")[1] == [100.0, 100.0] and of("qualifying", "kept fields", "C")[1] == [0.0, 0.0]
    assert of("qualifying", "new fields", "R")[1] == [50.0, 100.0] and of("qualifying", "new fields", "C")[1] == [100.0, 100.0]
    assert of("a value changes", "changed fields", "R") == ((1, 1), [0.0, 100.0]) and of("a value changes", "changed fields", "C")[1] == [100.0, 100.0]
    assert of("all user frames", "filled fields", "C") == ((7, 2), [round(100 * 5.5 / 7, 1)] * 2)  # half of three frames is missing
    assert of("all user frames", "empty fields", "C") == ((4, 3), [100.0, 87.5])  # one of two in one of the four frames that have any
    assert of("user turn 1", "JGA", "C") == ((3, 3), [100.0, 66.7]) and of("user turn 4-6", "JGA", "R")[1] == [0.0, 100.0]
    assert of("value set 0 writes ago", "single filled fields", "R") == ((7, 2), [round(100 * 5 / 7, 1), 100.0])
    assert of("value set 1 writes ago", "single filled fields", "C") == ((4, 2), [50.0, 50.0])  # city and to are gone, open and to are there
    assert of("value set 2 writes ago", "single filled fields", "C") == ((1, 1), [0.0, 0.0])
    assert of("answers to changed fields", "an earlier value", "R") == ((1, 1), [100.0, 0.0]) and of("answers to changed fields", "the right value", "C")[1] == [100.0, 100.0]
    assert of("answers to new fields", "nothing", "R") == ((6, 2), [16.7, 0.0]) and of("answers to kept fields", "nothing", "C") == ((5, 2), [60.0, 60.0])
    assert of("answers to kept fields", "the right value", "C")[1] == [40.0, 40.0] and of("answers to kept fields", "something else", "R")[1] == [0.0, 0.0]
    gain = lambda subset, score: seeds(differences, subset, score, "R minus", "C")[1]
    assert gain("all user frames", "JGA") == [11.1, 44.4] and gain("qualifying", "kept fields") == [100.0, 100.0] and gain("a value changes", "changed fields") == [-100.0, 0.0]


def test_answers_are_sorted_by_spelling():
    sort = lambda answer: online_report.ANSWERS[online_report.sort_answer(answer, {"5 pm", "17:00"}, {"6 pm"})]
    assert [sort(a) for a in ("5  PM", "17:00", "6 pm", "5 p", None)] == ["the right value", "the right value", "an earlier value", "something else", "nothing"]


def test_whole_dialogues_are_resampled(monkeypatch):
    monkeypatch.setattr(analyze, "DRAWS", 200)
    analyze.resampled.cache_clear()
    rng = np.random.default_rng(3)
    dialogue_of, values, chosen = np.sort(rng.integers(0, 12, 80)), rng.random((80, 1)), rng.random(80) < 0.6
    draws = []
    for weights in analyze.resampled(12, 0):  # every dialogue as often as it was drawn, with all of its frames
        rows = [i for d, w in enumerate(weights) for _ in range(round(float(w) * 12)) for i in np.flatnonzero((dialogue_of == d) & chosen)]
        draws.append(values[rows].mean())
    group = Dialogues(dialogue_of, 12, chosen)
    assert group.interval(values)[:, 0] == pytest.approx(np.percentile(draws, [2.5, 97.5])) and group.mean(values)[0] == pytest.approx(values[chosen].mean())
    assert group.size() == {"units": int(chosen.sum()), "dialogues": len(set(dialogue_of[chosen]))}
    analyze.resampled.cache_clear()


def test_changed_answers_are_noticed(study):
    study(SGD, R, 17, lambda d, t, s, gold: gold)
    path = runs.folder({"name": "recall_sgd"}, "state", R, 17) / "eval" / "test.jsonl"
    rows = data.read_rows(path)
    rows[0]["predicted"] = {}
    data.write_rows(path, rows)
    with pytest.raises(AssertionError, match="not those of the saved answers"):
        Benchmark(SGD, "test")


def test_slot_accuracy_counts_all_thirty_fields(study):
    study(MULTIWOZ, R, 17, lambda d, t, s, gold: gold)
    study(MULTIWOZ, C, 17, lambda d, t, s, gold: {"hotel-area": "west", "train-day": "monday"} if t == 2 else gold)  # one wrong, one missing, one too many
    scores, differences = numbers(Benchmark(MULTIWOZ, "test"))
    got = {arm: pick(scores, subset="all user turns", score="slot accuracy", arm=arm)["mean"] for arm in ("R", "C")}
    assert got == {"R": pytest.approx(100), "C": pytest.approx(100 * (1 + 27 / 30) / 2)}
    assert pick(differences, subset="all user turns", score="slot accuracy", **{"R minus": "C"})["mean"] == pytest.approx(5)


def test_each_training_length_has_its_own_runs_and_report(study, monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["online_report", "--epochs", "6"])
    monkeypatch.setattr(data, "HELD_OUT", data.HELD_OUT | {"fresh": 5})
    data.prepare_fresh(POOLS)
    study(SGD, R, 17, lambda d, t, s, gold: {})
    with pytest.raises(SystemExit, match="No run of Residual Coconut"):  # the run of three epochs does not count
        online_report.main()
    study(SGD, R, 17, lambda d, t, s, gold: gold, "_6ep")
    study(SGD, LAST, 17, lambda d, t, s, gold: {}, "_6ep")
    online_report.main()
    out = tmp_path / "results" / "recall" / "online_memory"
    text = (out / "six_epochs" / "test" / "report.md").read_text()
    assert "test sets, 6 epochs" in text and "2 of 38 runs are scored" in text and "(../../DESIGN.md)" in text and not (out / "test").exists()
    assert [r["score"] for r in csv.DictReader((out / "six_epochs" / "test" / "curves.csv").open())] == ["25.0", "50.0"] * 2
    assert "| *Reference: last exchange only* | – | – | 22.2 [" in text and "+77.8 [" in text and "SGD Whole dialogue seed 17" in text  # two of nine frames are empty
    assert text.count("Reference:") == 2 and "The two references have no memory" in text  # in the first table, not in the one with the decision rule
    short, long = (Benchmark(SGD, "test", epochs) for epochs in online_report.LENGTHS)
    assert {arm for arm, _ in short.folders} == set(online_report.ARMS) and {arm for arm, _ in long.folders} == {*online_report.ARMS, LAST, WHOLE}
    folders = {epochs: Edits(epochs).folders for epochs in online_report.LENGTHS}
    assert {path.parts[-4] for path in folders[6].values()} == {"series_6ep"} and folders[3][C, 17].parts[-4] == "series" and folders[3]["online_rmt", 17].parts[-4] == "series_online"


def test_the_decision_rule():
    def rows(first, second, seeds=3):
        return [{"benchmark": name, "subset": f"all {unit}", "score": "JGA", "R minus": "C", "seeds": seeds, "mean": np.mean(v[:3]), "low": v[3], "high": v[4], **{f"seed {s}": x for s, x in zip((17, 29, 43), v)}}
                for name, unit, v in (("MultiWOZ 2.4", "user turns", first), ("SGD", "user frames", second))]

    result = lambda *found: online_report.verdicts(rows(*found))[0]
    gain, unsure, one_seed_behind, loss = (2, 3, 1, 0.5, 4), (2, 3, 1, -0.5, 4), (4, 5, -0.1, 0.5, 4), (-2, -3, -1, -4, -0.5)
    assert result(gain, gain)["result"] == "consistent advantage of R" and result(loss, loss)["result"] == "consistent disadvantage of R"
    for other in (unsure, one_seed_behind, loss):
        assert result(gain, other)["result"] == "no consistent advantage across the benchmarks"
    assert result(gain, loss)["MultiWOZ 2.4"].startswith("ahead") and result(gain, loss)["SGD"].startswith("behind")
    assert result(gain, gain, 2)["result"] == "fewer than three seeds" and online_report.verdicts(rows(gain, gain))[1]["result"] == "not all runs are finished"


def save_series(monkeypatch):
    monkeypatch.setattr(data, "HELD_OUT", data.HELD_OUT | {"fresh": 5})
    data.prepare_fresh(POOLS)
    rows = data.load_rows("series", "fresh")
    for arm in (C, R):
        right, again = np.full((5, 6), -1), np.zeros((5, 2), int)
        for i, r in enumerate(rows):
            right[i] = r["values"]
            right[i, r["changed"]] = r["new"]
            again[i] = r["values"][r["a"]], r["new"][4]
        if arm == R:
            right[0, rows[0]["a"]] = 0  # the only untouched fact of the first document
            right[1, rows[1]["changed"][4]] = 0  # the last of five changed facts of the second one
            again[2:, 1] = 0  # the last value of a fact that keeps changing, in three documents
        out = runs.folder({"name": "recall_series"}, "state", arm, 17) / "eval"
        out.mkdir(parents=True)
        finish(out.parent)
        np.savez(out / "fresh.npz", **{"distinct.pred": right, "repeated.pred": again})


def test_series_by_hand(study, monkeypatch):
    save_series(monkeypatch)
    scores, differences = numbers(Edits())
    got = lambda subset, score, arm="R": round(pick(scores, subset=subset, score=score, arm=arm)["mean"], 1)
    assert [got("five facts", s) for s in ("H, untouched facts", "E, changed facts", "H × E", "last event's fact", "fixed pair, both right")] == [80.0, 96.0, 76.0, 80.0, 60.0]
    assert [got("one fact, five times", s) for s in ("last event's fact", "fixed pair, both right")] == [40.0, 40.0]
    assert [got("one fact − five facts", s) for s in ("last event's fact", "fixed pair, both right")] == [-40.0, -20.0]
    assert got("five facts", "H × E", "C") == got("one fact, five times", "last event's fact", "C") == 100.0
    assert pick(differences, subset="one fact, five times", score="last event's fact", **{"R minus": "C"})["mean"] == pytest.approx(-60)


def test_the_whole_report_names_what_did_not_run(study, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, "argv", ["online_report"])
    monkeypatch.setattr(data, "HELD_OUT", data.HELD_OUT | {"fresh": 5})
    data.prepare_fresh(POOLS)
    with pytest.raises(SystemExit, match="No run of Residual Coconut"):
        online_report.main()
    save_sgd(study)
    study(MULTIWOZ, R, 17, lambda d, t, s, gold: gold)
    save_series(monkeypatch)
    online_report.main()
    out = tmp_path / "results" / "recall" / "online_memory" / "test"
    text = (out / "report.md").read_text()
    assert "7 of 30 runs are scored" in text and "MultiWOZ 2.4 C seed 17" in text and "Series Fixed blend seed 29" in text
    assert "| **Residual Coconut (R)** | 100.0 [100.0, 100.0]<br>100.0 | – | 88.9 [" in text and "+27.8 [" in text and "<br>+11.1 / +44.4 |" in text
    assert "| SGD | changed, 1 | an earlier value | 50.0 | 0.0 |" in text and "| MultiWOZ 2.4 | kept, 1 | the right value | 100.0 |" in text
    assert "nan" not in text and "not all runs are finished" in text and (out / "figure.png").stat().st_size > 10000
    listed = list(csv.DictReader((out / "runs.csv").open()))
    assert len(listed) == 30 and sum(r["status"] == "not run" for r in listed) == 23 and {r["validation score by epoch"] for r in listed} == {"", "25.0 / 50.0"}
    saved = [json.loads(line) for line in lzma.open(out / "predictions_sgd.jsonl.xz", "rt")]
    assert [(r["dialogue"], r["turn"], r["service"]) for r in saved] == FRAMES and saved[4]["R/17"] == [0.0, {"to": "Rome", "at": "5"}]
    assert len([*lzma.open(out / "predictions_series.jsonl.xz")]) == 5
