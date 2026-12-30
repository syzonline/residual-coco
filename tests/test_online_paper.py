"""The paper's tables take every number from the report files, and a star needs all seeds and an interval without zero."""

import csv
import re

import pytest

from recall import online_paper as paper
from recall.online_report import ARMS, C, GATED, LAST, LENGTHS, R, SHORT, TITLE, WHOLE

SEEDS = ("seed 17", "seed 29", "seed 43")


def row(mean, low, high, *seeds):
    return {"mean": mean, "low": low, "high": high, "units": 1234.0} | dict(zip(SEEDS, seeds))


MEANS = dict(zip((*ARMS, LAST, WHOLE), (50, 40, 30, 20, 10, 0, 80)))


class Stand_in:
    """Scores 50, 40, 30, ... in the order of the arms, and references below and above them. R minus an arm is the difference."""

    runs = [{"benchmark": TITLE[task], "arm": SHORT[arm], "seed": 17.0, "added parameters": 1180416.0 * (arm == GATED), "writer tokens per later write": 41.52, "hours": 1.25,
             "chosen epoch": 6.0} for task in (*paper.SETS, paper.SERIES) for arm in MEANS if task != paper.SERIES or arm in ARMS]

    def score(self, task, subset, score, arm):
        assert arm in ARMS or task != paper.SERIES
        mean = MEANS[arm]
        return row(mean, mean - 1, mean + 1, mean, mean, mean)

    def lead(self, task, subset, score, arm):
        mean = MEANS[R] - MEANS[arm]
        return row(mean, mean - 1, mean + 1, mean, mean, mean)


class Shorter(Stand_in):
    """The training with three epochs has no references."""

    def score(self, task, subset, score, arm):
        assert arm in ARMS
        return super().score(task, subset, score, arm)

    def lead(self, task, subset, score, arm):
        assert arm in ARMS
        return super().lead(task, subset, score, arm)


@pytest.mark.parametrize("found, star", [(row(2, 1, 3, 1, 2, 3), True), (row(-2, -3, -1, -1, -2, -3), True), (row(2, 1, 3, -1, 2, 5), False), (row(2, -1, 5, 1, 2, 3), False)])
def test_a_star_needs_all_seeds_and_an_interval_without_zero(found, star):
    assert ("$^*$" in paper.lead_cell(found)) == star


def test_a_prediction_holds_only_with_its_sign_at_every_seed():
    lead, unclear = row(2, 1, 3, 1, 2, 3), row(2, 1, 3, -1, 2, 5)
    assert [paper.outcome(lead, sign) for sign in (1, 0, -1)] == ["yes", "open", "no, the opposite"]
    assert (paper.outcome(unclear, 1), paper.outcome(unclear, -1)) == ("not clear", "no")
    assert [paper.outcome(lead, 1, before=row(mean, 0, 0)) for mean in (3, 1.5)] == ["yes", "yes, but not by less"]


def test_the_interval_over_seeds_is_the_t_interval():
    low, high = paper.over_seeds(row(0, 0, 0, 2.6587, 2.4145, 4.2051))
    assert (round(low, 3), round(high, 3)) == (0.681, 5.505)


def test_every_table_is_complete_and_the_best_score_of_a_row_is_bold():
    n = Stand_in()
    numbers = {3: Shorter(), 6: n}
    assert set(numbers) == set(LENGTHS)
    for text in (paper.main_table(numbers), paper.breakdown_table(n), paper.series_table(n), paper.secondary_table(n), paper.seeds_table(numbers), paper.answers_table(n), paper.predictions_table(numbers),
                 paper.cost_table(numbers)):
        columns = len(re.sub(r"@\{[^}]*\}", "", re.match(r"\\begin\{tabular\}\{((?:@\{[^}]*\}|\w)+)\}", text)[1]))
        lines = [line for line in text.splitlines() if line.endswith(r"\\")]
        for line in lines:
            merged = sum(int(k) - 1 for k in re.findall(r"\\multicolumn\{(\d+)\}", line))
            assert line.count("&") + 1 + merged == columns, line
        assert "None" not in text and len(lines) > 5
    assert r"& 0.0 & \textbf{50.0} & 40.0 & 30.0 & 20.0 & 10.0 & 80.0 & $+10.0$$^*$" in paper.breakdown_table(n)
    assert r"\textbf{50.0} & 40.0 & 30.0 & 20.0 & 10.0 & $+10.0$$^*$" in paper.series_table(n)
    assert [paper.share(n, task, arm) for task in paper.SETS for arm in (LAST, C, R, WHOLE)] == [0, 0.5, 0.625, 1] * 2
    assert paper.main_table(numbers).count(r"\textbf{50.0}") == 4  # R in both sets and both lengths


def test_numbers_are_read_from_the_report_and_unscored_runs_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "report_folder", lambda epochs=3: tmp_path)
    (tmp_path / "test").mkdir()

    def save(name, rows):
        with open(tmp_path / "test" / f"{name}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    key = {"benchmark": TITLE[paper.SETS[0]], "subset": "all user turns", "score": "JGA"}
    save("scores", [key | {"arm": SHORT[arm]} | row(mean, 1, 2, mean, mean, mean) for arm, mean in ((R, 37.8459), (C, 34.7531))])
    save("differences", [key | {"R minus": SHORT[C]} | row(3.0928, 2.3415, 3.8434, 2.6587, 2.4145, 4.2051)])
    save("runs", [{"arm": "R", "status": "scored", "hours": ""}])
    n = paper.Numbers(6)
    assert n.score(paper.SETS[0], "all user turns", "JGA", C)["mean"] == 34.7531 and "hours" not in n.runs[0]
    assert paper.lead_cell(n.lead(paper.SETS[0], "all user turns", "JGA", C)) == r"$+3.1$$^*$ {\footnotesize $[2.3, 3.8]$}"
    save("runs", [{"arm": "R", "status": "trained", "hours": 1}])
    with pytest.raises(SystemExit, match="1 runs with 6 epochs"):
        paper.Numbers(6)
