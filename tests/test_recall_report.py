"""Reports of the restricted-recall study: hand-scored cases, and one full cycle from training to report.md on tiny data."""

import csv
import json
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from config import write_rows
from recall import analyze, data, evaluate, runs, train
from test_checks import gpt2  # noqa: F401, a fixture
from test_recall import small  # noqa: F401, a fixture


@pytest.fixture
def reports(monkeypatch, tmp_path):
    """analyze reads its configs from tmp_path and writes to tmp_path/results. Returns a reader of one table."""
    (tmp_path / "configs").symlink_to(tmp_path)
    monkeypatch.setattr(analyze, "ROOT", tmp_path)
    monkeypatch.setattr(runs, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(analyze, "DRAWS", 200)
    analyze.resampled.cache_clear()

    def build(name, split="val"):
        monkeypatch.setattr(sys, "argv", ["analyze", "--study", name, "--split", split])
        analyze.main()
        folder = tmp_path / "results" / "recall" / name / split
        assert (folder / "report.md").exists() and (folder / "figure.png").stat().st_size > 10000 and (folder / "predictions.csv.gz").exists()
        return lambda table: list(csv.DictReader((folder / f"{table}.csv").open()))

    yield build
    analyze.resampled.cache_clear()


def arms(path, text):
    path.write_text(path.read_text().replace("  state: [residual]\n", text).replace("seeds: [17]", "seeds: [17, 29]"))
    return path


def rewrite(folder, change):
    arrays = dict(np.load(folder / "eval" / "val.npz"))
    change(arrays)
    np.savez_compressed(folder / "eval" / "val.npz", **arrays)


def only(rows, **wanted):
    found = [r for r in rows if all(r[k] == v for k, v in wanted.items())]
    assert len(found) == 1, (wanted, len(found))
    return found[0]


def test_start_table_tells_shared_and_own_warm_ups_apart(monkeypatch, tmp_path):
    monkeypatch.setattr(runs, "RUNS", tmp_path)
    scores = {rule: {"1": {"1": 1.0, "2": 0.5, "4": 0.25 * i}} for i, rule in enumerate(("coconut", "residual"))}
    for arm in (None, "coconut", "residual"):
        folder = runs.start_folder(17, arm)
        folder.mkdir(parents=True)
        (folder / "carry.json").write_text(json.dumps(scores))
    study = SimpleNamespace(cfg={"seeds": [17, 29], "primary_loads": [2, 4], "start": {"keys": 2}}, split="val", cells=[("state", "residual")])
    row = lambda rule, value: {"rule": rule, "seed": 17, "K=1": value}
    assert analyze.start_rows(study) == {"start": [row("C", 25.0), row("R", 37.5)]}
    study.cfg["start"]["own"] = True
    assert analyze.start_rows(study) == {"own_start": [row("R", 37.5)]}
    study.split = "test"
    assert analyze.start_rows(study) == {"own_start": []}


def test_means_weigh_loads_equally_and_pairs_stay_together():
    loads = np.array([2] * 2 + [4] * 4)
    group = analyze.Loads(loads, [2, 4])
    first, second = np.array([[1, 1], [1, 0], [1, 1], [0, 0], [0, 0], [0, 0]], float), np.zeros((6, 2))
    found = analyze.difference(group, first, second)
    assert found["difference"] == pytest.approx(100 * ((1 + 0.25) / 2 + (0.5 + 0.25) / 2) / 2)
    assert found["per seed"] == "+62.5 / +37.5" and found["seed SD"] == pytest.approx(np.std([62.5, 37.5], ddof=1))
    assert (found["documents where first is better"], found["second is better"], found["documents"]) == (3, 0, 6)
    assert found["low"] < found["difference"] < found["high"]
    same = analyze.difference(group, first, first)
    assert same["difference"] == same["low"] == same["high"] == 0
    tie = analyze.difference(group, np.full((6, 2), 0.1 + 0.2), np.full((6, 2), 0.3))  # 0.30000000000000004 against 0.3
    assert (tie["documents where first is better"], tie["second is better"]) == (0, 0)

    articles = analyze.Articles(["a", "a", "a", "b"])  # questions weigh the same, and an article is drawn as a whole
    score = np.array([[1.0], [1], [1], [0]])
    found = analyze.summary(articles, score)
    assert found["mean"] == 75 and (found["low"], found["high"]) == (0, 100)


def test_static_report(small, reports):  # noqa: F811
    run, config = small
    path = arms(config("static", "static"), "  state: [coconut, residual, identity]\n  full: [direct, coconut]\n")
    for access, arm in (("state", "coconut"), ("state", "residual"), ("state", "identity"), ("full", "direct"), ("full", "coconut")):
        run(train, path, access, arm)
        run(evaluate, path, access, arm, "--split", "val")
    rows, cfg = data.load_rows("static", "val"), runs.load(path)
    gold = np.array([[r["values"][i] for i in r["queries"]] + [-2] * (4 - len(r["queries"])) for r in rows])
    loads = np.array([r["load"] for r in rows])

    def perfect(arrays):
        arrays["uncued.pred"] = np.repeat(np.where(gold == -2, -1, gold)[..., None], 5, 2)
        arrays["shared.pred"] = np.repeat(gold[:, :1, None], 4, 2)

    def one_slot_only(arrays):  # right with one slot, and afterwards only for the first of the four facts of a long document
        perfect(arrays)
        arrays["uncued.pred"][loads == 4, 1:, 1:] = 0
        arrays["shared.pred"][:, :, 1:] = 0

    folders = {arm: runs.folder(cfg, "state", arm, 17) for arm in ("coconut", "residual")}
    rewrite(folders["residual"], perfect)
    rewrite(folders["coconut"], one_slot_only)
    for access, arm in (("state", "coconut"), ("state", "residual")):
        shutil.copytree(runs.folder(cfg, access, arm, 17), runs.folder(cfg, access, arm, 29))

    read = reports("static")
    recall = {(r["access"], r["arm"]): r for r in read("recall")}
    assert [recall["state", "C"][f"K={K}"] for K in (1, 2, 4, 6)] == ["100.0", "62.5", "62.5", "62.5"] and recall["state", "R"]["K=6"] == "100.0"
    assert recall["state", "C"]["seeds"] == "2" and recall["full", "Direct"]["seeds"] == "1" and recall["full", "Direct"]["K=1"] == ""
    six = only(read("contrasts"), access="state", difference="R − C", K="6")
    assert six["recall, points"] == "37.5" and six["per seed"] == "+37.5 / +37.5" and six["documents where first is better"] == "7" and six["documents"] == "14"
    change = only(read("contrasts"), access="state", difference="R − C", K="change from 1 to 6")
    assert change["recall, points"] == "37.5"
    four = only(read("by_load"), access="state", arm="C", N="4", K="6")
    assert four["recall"] == "25.0" and float(four["other value of the document"]) + float(four["not in the document"]) == pytest.approx(75)
    assert {r["access"] for r in read("readout")} == {"full"} and {r["run with the rule of"] for r in read("other_rules")} == {"C", "R", "StepDecay", "First"}
    mean_updates = {r["arm"]: [r["as trained, K=6"], r["mean updates, K=2"], r["mean updates, K=6"], r["mean updates − as trained, K=6"]] for r in read("shared_updates")}
    assert mean_updates == {"C": ["100.0", "0.0", "0.0", "-100.0 [-100.0, -100.0]"], "R": ["100.0", "100.0", "100.0", "+0.0 [0.0, 0.0]"]}
    states = {(r["access"], r["arm"], r["seed"]): r["status"] for r in read("runs")}
    assert states["state", "R", "29"] == "done" and ("state", "Identity", "29") not in states  # only the core arms are planned at every seed


def test_report_of_a_study_with_one_budget(small, reports):  # noqa: F811
    run, config = small
    path = arms(config("static_k6", "static", "[6]"), "  state: [coconut, residual]\n")
    for arm in ("coconut", "residual"):
        run(train, path, "state", arm)
        run(evaluate, path, "state", arm, "--split", "val")
    read = reports("static_k6")
    assert [r["K"] for r in read("contrasts")] == ["6"] and "K=12, not trained" in read("recall")[0]


def test_edit_report(small, reports):  # noqa: F811
    run, config = small
    path = arms(config("edits", "edits", "[6]", "[]", "[4]"), "  state: [coconut, residual]\n")
    for arm in ("coconut", "residual"):
        run(train, path, "state", arm)
        run(evaluate, path, "state", arm, "--split", "val")
    rows, cfg = data.load_rows("edits", "val"), runs.load(path)
    a, b, new = (np.array([r["values"][r["a"]] for r in rows]), np.array([r["values"][r["b"]] for r in rows]), np.array([r["new"] for r in rows]))
    third = np.array([next(v for i, v in enumerate(r["values"]) if i not in (r["a"], r["b"])) for r in rows])

    def answers(kept, edited):  # to "what is A" and "what is B" in the target world with the event before slot 3
        def change(arrays):
            arrays["worlds.pred"][:, 0, 1] = np.stack([kept, edited], 1)
            arrays["shared_event.pred"] = np.stack([kept, b], 1)  # without an update of its own the memory still holds the old value
            arrays["carry_rest.pred"] = np.stack([a, b], 1)
        return change

    mixed_a, mixed_b = a.copy(), new.copy()  # seven documents: 4 both right, then a mix-up, a stale value, and nonsense
    mixed_a[4], mixed_b[5], mixed_a[6], mixed_b[6] = new[4], b[5], third[6], 0
    rewrite(runs.folder(cfg, "state", "residual", 17), answers(mixed_a, mixed_b))
    rewrite(runs.folder(cfg, "state", "coconut", 17), answers(third, new))
    read = reports("edits")
    rates = only(read("by_step_and_load"), arm="R", N="mean", **{"event before slot": "3"})
    assert [round(float(rates[k]) * 7 / 100, 4) for k in ("keep", "update", "stale", "joint")] == [5, 5, 1, 4]
    errors = only(read("errors"), arm="R")
    counts = {k: round(float(v) * 7 / 100, 4) for k, v in errors.items() if k not in ("access", "arm")}
    assert counts == {"kept fact: right": 5, "kept fact: new value of the event": 1, "kept fact: other value of the document": 1, "kept fact: anything else": 0,
                      "edited fact: right": 5, "edited fact: old value": 1, "edited fact: value of another key": 0, "edited fact: anything else": 1}
    joint = only(read("contrasts"), difference="R − C", rate="joint")
    assert float(joint["points"]) == pytest.approx(400 / 7, abs=1e-4) and joint["documents where first is better"] == "4"
    assert float(only(read("contrasts"), difference="R − C", rate="update")["points"]) == pytest.approx(-200 / 7, abs=1e-4)
    forced = {(r["arm"], r["carry"]): r for r in read("forced")}
    assert set(forced) == {(arm, k) for arm in ("C", "R") for k in ("as trained", "0 at the event", "1 at the event", "1 at the four other steps")}
    assert [round(float(forced["R", "1 at the four other steps"][k]) * 7 / 100, 4) for k in ("keep", "stale")] == [7, 7]
    event = only(read("shared_updates"), arm="R", **{"mean update used": "at the event only"})
    assert [round(float(event[k]) * 7 / 100, 4) for k in ("keep", "update", "stale", "joint")] == [5, 0, 7, 0] and len(read("shared_updates")) == 2 * 3


def test_series_report(small, reports):  # noqa: F811
    run, config = small
    path = arms(config("series", "series", "[6]", "[]", "[6]"), "  state: [coconut, residual]\n")
    for arm in ("coconut", "residual"):
        run(train, path, "state", arm)
        run(evaluate, path, "state", arm, "--split", "val")
    rows, cfg = data.load_rows("series", "val"), runs.load(path)
    old = np.array([[r["values"][i] for i in (r["a"], *r["changed"])] for r in rows])
    new, first = np.array([[0, *r["new"]] for r in rows]), np.array([r["turns"][0] for r in rows])
    now = np.stack([[[new[i, t] if t in r["turns"][:n] else old[i, t] for t in range(6)] for n in (0, 1, 2, 3, 5)] for i, r in enumerate(rows)])
    again = np.stack([[[new[i, t] if t == max(r["turns"][:n]) else old[i, t] for t in range(6)] for n in (2, 3, 5)] for i, r in enumerate(rows)])

    def perfect(arrays):
        arrays["several.pred"], arrays["again.pred"], arrays["run_as_coconut.pred"] = now.copy(), again.copy(), now.copy()
        for t in range(1, 6):  # an update writes its own fact and nothing else
            arrays[f"shared_{t}.pred"] = np.where(np.arange(6) == t, old, now[:, 4])[:, None]

    def flawed(arrays):
        """Never changes anything after the second transition, forgets fact a of the first document, and mixes up two answers of the second."""
        late = np.arange(6) > 2
        arrays["several.pred"] = np.where(late, old[:, None], now)
        arrays["several.pred"][0, 1:, 0] = 0
        arrays["several.pred"][1, 4, 0], arrays["several.pred"][1, 1:, first[1]] = new[1, 3], old[1, 0]
        arrays["again.pred"] = again.copy()
        arrays["again.pred"][0, 2, 5], arrays["again.pred"][1, 2, 5], arrays["again.pred"][2, 2, 5] = old[0, 5], new[1, 2], 0  # original, second version, nonsense

    rewrite(runs.folder(cfg, "state", "residual", 17), perfect)
    rewrite(runs.folder(cfg, "state", "coconut", 17), flawed)
    read = reports("series")
    of7 = lambda text: round(float(str(text).split(" ")[0]) * 7 / 100, 1)  # documents, from a rate with one decimal
    assert first.tolist() == [1, 2, 3, 4, 5, 1, 2]
    five = only(read("changes"), arm="C", changes="5")
    assert [of7(five[k]) for k in ("kept", "changed", "old value", "both right")] == [5, 3, 3, 2]  # documents 0, 5, 6 changed; 0 and 1 not kept
    assert [of7(only(read("changes"), arm="R", changes=n)[k]) for n in ("1", "5") for k in ("kept", "changed", "both right", "all facts")] == [7] * 8
    assert only(read("changes"), arm="R", changes="0, not trained")["both right"] == ""
    # One change, six facts each: document 0 lost fact a, document 1 the changed one and documents 2 to 4 their late change.
    assert of7(only(read("changes"), arm="C", changes="1")["all facts"]) == round((5 * 5 + 2 * 6) / 6, 1)
    joint = only(read("contrasts"), difference="R − C", rate="both right", changes="5")
    assert float(joint["points"]) == pytest.approx(500 / 7, abs=1e-3) and joint["documents where first is better"] == "5"
    ones = only(read("contrasts"), difference="R − C", rate="both right", changes="1")
    assert float(only(read("contrasts"), difference="R − C", rate="both right", changes="from 1 to 5")["points"]) == pytest.approx(float(joint["points"]) - float(ones["points"]), abs=1e-3)
    late = {r["changed at transition"]: of7(r["right"]) for r in read("by_time") if r["arm"] == "C"}
    assert late == {"never": 5, "1": 7, "2": 6, "3": 0, "4": 0, "5": 0}
    assert float(only(read("time_contrasts"), difference="R − C", **{"changed at transition": "4"})["points"]) == 100
    third = only(read("again"), arm="C", changes="5")
    assert [of7(third[k]) for k in ("last value", "earlier value", "kept", "both right", "last value, earlier changes on other facts")] == [4, 2, 7, 4, 0]
    versions = only(read("again_values"), arm="C", changes="5")
    assert [of7(v) for v in list(versions.values())[4:]] == [4, 0, 0, 1, 0, 1, 1]  # the last one, then those before it, the document's, none of them
    assert only(read("again_values"), arm="R", changes="2")["2 before it"] == "" and float(only(read("again_values"), arm="R", changes="2")["last value"]) == 100
    wrong = {k: of7(v) for k, v in only(read("wrong_answers"), arm="C", changes="5").items() if ":" in k}
    assert wrong == {"untouched fact: right": 5, "untouched fact: value of another change": 1, "untouched fact: another value of the document": 0, "untouched fact: anything else": 1,
                     "changed fact: right": 3, "changed fact: its old value": 3, "changed fact: value of another change": 0, "changed fact: another value of the document": 1,
                     "changed fact: anything else": 0}
    one = [r for r in read("one_update") if r["arm"] == "R"]
    assert [r["mean update used"] for r in one] == ["nowhere, as trained"] + [f"at transition {t}" for t in range(1, 6)]
    assert [[float(r[k]) for k in ("its fact: new value", "its fact: old value", "other changed facts right", "untouched fact right")] for r in one] == [[100, 0, 100, 100]] + [[0, 100, 100, 100]] * 5
    assert only(read("other_rules"), arm="R", **{"run with the rule of": "C"})["both right, changes: 5"] == "100.0"
    assert {(r["changes"], r["arm"]) for r in read("document_part")} == {("5", "C"), ("5", "R"), ("1", "C"), ("1", "R")}


def test_two_trainings_are_compared_on_the_same_documents(small, reports, tmp_path):  # noqa: F811
    run, config = small
    rows, right = data.load_rows("series", "val"), {("series", "coconut"): 4, ("series", "residual"): 2, ("series_again", "coconut"): 5, ("series_again", "residual"): 6}
    old, new = np.array([[r["values"][i] for i in (r["a"], *r["changed"])] for r in rows]), np.array([r["new"][4] for r in rows])
    for name in ("series", "series_again"):
        path = arms(config(name, "series", "[6]", "[]", "[6]"), "  state: [coconut, residual]\n")
        path.write_text(path.read_text() + ("train_split: train_again\n" if name == "series_again" else ""))
        for arm in ("coconut", "residual"):
            run(train, path, "state", arm)
            run(evaluate, path, "state", arm, "--split", "val")

            def known(arrays):  # five changes to one fact: the first documents have the last value, the others the one in the document. Fact a is always right
                arrays["again.pred"][:, 2] = old
                arrays["again.pred"][:, 2, 5] = np.where(np.arange(7) < right[name, arm], new, old[:, 5])

            folder = runs.folder(runs.load(path), "state", arm, 17)
            rewrite(folder, known)
            before = np.stack([old[:, 5], np.array([r["new"][3] for r in rows])], 1)
            pred = np.stack([np.stack([new, new], 1)] * 2, 2)  # (documents, worlds, own update or that of the twin)
            if (name, arm) == ("series_again", "residual"):  # after five changes the value before the last one comes back in three documents
                pred[:3, 1, 1] = before[:3, 1]
            third = np.array([r["new"][2] for r in rows])
            changed = np.stack([new, new, np.where(np.arange(7) < 2, old[:, 5], 0), third], 1)
            untouched = np.where(np.arange(7)[:, None] < np.array([4, 3, 5, 7]), old[:, :1], 0)
            more = {"scaled": np.stack([changed, untouched], 2), "sizes": np.tile([1.0, 2, 3, 4, 5], (7, 1))} if arm == "residual" else {}
            np.savez_compressed(folder / "eval" / "removal_val.npz", pred=pred, last=new, previous=before, twin=0 * new, **more)
    read = reports("series_again")
    strength = {(r["training"], r["sum of the updates"]): r for r in read("strength")}
    assert len(strength) == 2 * 4 and strength["first", "as trained"]["size of updates 1 to 5, document part"] == "1.0 / 2.0 / 3.0 / 4.0 / 5.0"
    shares = lambda name: [round(float(strength["this one", name][k]) * 7 / 100, 3) for k in (*(f"value of change {t}" for t in range(1, 6)), "value in the document", "none of these")]
    assert shares("as trained") == shares("last update × 1.45") == [0, 0, 0, 0, 7, 0, 0]
    assert shares("third update × 2") == [0, 0, 7, 0, 0, 0, 0] and shares("last update × 0.69") == [0, 0, 0, 0, 0, 2, 5]
    assert [round(float(strength["this one", name]["untouched fact right"]) * 7 / 100, 3) for name in ("as trained", "last update × 1.45", "last update × 0.69", "third update × 2")] == [4, 3, 5, 7]
    late, saved = read("late"), {arm: np.load(runs.folder(runs.load(path), "state", arm, 17) / "eval" / "val.npz")["again.pred"] for arm in ("coconut", "residual")}
    for w, n in enumerate((2, 3, 5)):
        for t in range(1, 6):
            chosen = [i for i, r in enumerate(rows) if max(r["turns"][:n]) == t]
            line = [r for r in late if (r["changes"], r["last one at transition"], r["rate"]) == (str(n), str(t), "last value")]
            assert len(line) == bool(chosen)
            if chosen:
                c, r_ = (100 * np.mean([saved[arm][i, w, t] == rows[i]["new"][t - 1] for i in chosen]) for arm in ("coconut", "residual"))
                got = [float(line[0][k]) for k in ("C, this one", "R, this one", "points", "documents")]
                assert got == pytest.approx([c, r_, r_ - c, len(chosen)], abs=1e-3)
    removed = {(r["training"], r["arm"], r["changes of the fact"]): r for r in read("removal")}
    assert set(removed) == {(t, a, n) for t in ("first", "this one") for a in ("C", "R") for n in ("1", "5")}
    assert {k: round(float(r["the one before it comes back, points"]) * 7 / 100, 3) for k, r in removed.items() if float(r["the one before it comes back, points"])} == {("this one", "R", "5"): 3}
    assert removed["this one", "R", "5"]["own update: last value"].startswith("100.0") and removed["this one", "R", "5"]["update of the twin: last value"].startswith("57.1")
    found = {(r["arm"], r["rate"]): r for r in read("trainings") if (r["changes"], r["they hit"]) == ("5", "one fact")}
    sevenths = lambda r: [round(float(r[k]) * 7 / 100, 3) for k in ("first training", "this training", "points")]
    assert [sevenths(found[arm, rate]) for rate in ("last value", "both right") for arm in ("C", "R", "R − C")] == [[4, 5, 1], [2, 6, 4], [-2, 1, 3]] * 2
    assert [sevenths(found[arm, "kept"]) for arm in ("C", "R", "R − C")] == [[7, 7, 0], [7, 7, 0], [0, 0, 0]]
    out = tmp_path / "results" / "recall" / "series_again" / "val"
    listed = only(csv.DictReader((out / "runs.csv").open()), arm="R", seed="17")
    chosen = json.loads((runs.folder(runs.load(path), "state", "residual", 17) / "selection.json").read_text())["epochs"]
    assert listed["five changes to one fact, by epoch: last value"] == " / ".join(f"{100 * e['again'][1]:.1f}" for e in chosen)
    assert (out / "report.md").read_text().index("## This training against the first one") < (out / "report.md").read_text().index("## Rates by the number of changes")
    reports("series")
    assert not (out.parent.parent / "series" / "val" / "trainings.csv").exists()


def test_text_report(small, reports, tmp_path):  # noqa: F811
    _, config = small
    path = arms(config("short_squad", "short_squad"), "  state: [coconut, residual]\n  full: [direct]\n")
    rows = [{"id": str(i), "article": "ab"[i > 3], "document": f"d{i // 2}", "question": "q", "answer": f"a{i}", "answers": [f"a{i}"], "answer_tokens": 2 + 3 * (i % 2),
             "paragraph": 0, "place": 0} for i in range(6)]
    write_rows(tmp_path / "records" / "short_squad" / "test.jsonl", rows)
    right = {"coconut": [1, 0, 0, 0, 0, 0], "residual": [1, 1, 1, 0, 0, 0], "direct": [1] * 6}
    for (access, arm), slots in {("state", "coconut"): [1, 2, 4, 6], ("state", "residual"): [1, 2, 4, 6], ("full", "direct"): [6]}.items():
        out = runs.folder(runs.load(path), access, arm, 17) / "eval"
        more = {} if arm == "direct" else {"swapped_em": [0], "swapped_f1": [0.0]} | ({"as_residual_em": [1]} if arm == "coconut" else {})
        scored = lambda v: {"budgets": slots, "text": ["x"] * len(slots), "em": [v] * len(slots), "f1": [v / 2] * len(slots), "nll": [1.0] * len(slots)}
        write_rows(out / "test.jsonl", [{k: r[k] for k in ("id", "article", "answer_tokens")} | scored(v) | more for r, v in zip(rows, right[arm])])
        if access == "state":
            write_rows(out / "pairs.jsonl", [{"id": str(i), "article": "cd"[i], "budgets": slots, "old_under_edit": [i] * 4,
                                              "original": {"em": [1] * 4}, "edited": {"em": [1 - i] * 4}} for i in range(2)])
    read = reports("short_squad", "test")
    scores = {r["arm"]: r for r in read("scores")}
    assert float(scores["R"]["EM at K=6"]) == 50 and scores["Direct"]["EM at K=6"] == "100.0" and scores["Direct"]["EM at K=1"] == ""
    assert [float(scores["R"][k]) for k in ("EM, answers of 1-3 tokens", "EM, longer answers")] == pytest.approx([200 / 3, 100 / 3], abs=1e-4)
    assert (scores["C"]["EM, run with the rule of R"], scores["R"]["EM, run with the rule of R"], scores["R"]["EM with the memory of another document"]) == ("100.0", "", "0.0")
    found = only(read("contrasts"), access="state", difference="R − C", score="EM", K="6")
    assert float(found["points"]) == pytest.approx(100 / 3, abs=1e-4) and (found["questions where first is better"], found["questions"]) == ("2", "6")
    several = only(read("several_questions"), arm="R")
    assert (several["documents"], several["questions"]) == ("3", "6") and float(several["all questions of a document right"]) == pytest.approx(100 / 3, abs=1e-4)
    pairs = only(read("pairs"), arm="R")
    assert pairs["both right"].startswith("50.0") and pairs["original answer under edited evidence"].startswith("50.0")
    assert float(only(read("pair_contrasts"), difference="R − C", rate="both right")["points"]) == 0


def test_a_study_without_runs_writes_nothing(small, monkeypatch, tmp_path, capsys):  # noqa: F811
    _, config = small
    config("static", "static")
    (tmp_path / "configs").symlink_to(tmp_path)
    monkeypatch.setattr(analyze, "ROOT", tmp_path)
    monkeypatch.setattr(runs, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(sys, "argv", ["analyze", "--study", "static"])
    analyze.main()
    assert "no predictions yet" in capsys.readouterr().out and not (tmp_path / "results").exists()
