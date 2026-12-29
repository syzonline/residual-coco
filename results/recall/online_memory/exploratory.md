# Online state tracking with one vector: exploratory numbers

Built by `python scripts/explore_online.py` after the test scores were known. Nothing here was planned in [DESIGN.md](DESIGN.md), and nothing changes a score or a decision. [exploratory.json](exploratory.json) has the same numbers for single seeds, and those of the first two tables for the development sets.

## How much depends on single training runs

JGA on the test sets, one arm minus another, in points. Brackets after a value: 95% interval over whole dialogues for these trained models. *Over seeds*: 95% t interval that treats the three seeds as a sample of possible training runs. Three seeds make it wide.

| benchmark | difference | mean | seed 17 | seed 29 | seed 43 | over seeds |
|---|---|---|---|---|---|---|
| MultiWOZ 2.4 | R − C | +3.1 [2.3, 3.8] | +2.7 [1.5, 3.8] | +2.4 [1.2, 3.7] | +4.2 [3.1, 5.4] | [0.7, 5.5] |
| MultiWOZ 2.4 | R − RMT-1 | +3.7 [2.8, 4.5] | +3.2 [2.0, 4.3] | +3.2 [2.0, 4.4] | +4.6 [3.4, 5.9] | [1.6, 5.7] |
| MultiWOZ 2.4 | R − Gated blend | -0.8 [-1.5, -0.1] | -0.7 [-1.8, 0.5] | -0.9 [-2.1, 0.3] | -0.9 [-2.1, 0.3] | [-1.1, -0.5] |
| MultiWOZ 2.4 | R − Fixed blend | +1.7 [1.0, 2.4] | +1.4 [0.3, 2.5] | +2.9 [1.7, 4.0] | +0.9 [-0.3, 2.1] | [-0.9, 4.3] |
| MultiWOZ 2.4 | RMT-1 − C | -0.6 [-1.2, 0.1] | -0.5 [-1.5, 0.5] | -0.8 [-1.8, 0.3] | -0.4 [-1.5, 0.6] | [-1.0, -0.1] |
| MultiWOZ 2.4 | Gated blend − C | +3.9 [3.1, 4.7] | +3.4 [2.1, 4.6] | +3.3 [2.0, 4.6] | +5.1 [3.9, 6.3] | [1.4, 6.5] |
| MultiWOZ 2.4 | Fixed blend − C | +1.4 [0.7, 2.1] | +1.3 [0.1, 2.5] | -0.5 [-1.6, 0.7] | +3.3 [2.2, 4.5] | [-3.4, 6.1] |
| MultiWOZ 2.4 | Gated blend − Fixed blend | +2.5 [1.9, 3.2] | +2.1 [0.9, 3.3] | +3.8 [2.6, 4.9] | +1.8 [0.7, 2.9] | [-0.1, 5.2] |
| SGD | R − C | +1.1 [0.8, 1.3] | +0.1 [-0.3, 0.5] | +0.7 [0.3, 1.1] | +2.4 [2.0, 2.8] | [-1.9, 4.0] |
| SGD | R − RMT-1 | +1.6 [1.3, 1.9] | +0.8 [0.4, 1.2] | +1.8 [1.4, 2.2] | +2.1 [1.7, 2.5] | [-0.1, 3.3] |
| SGD | R − Gated blend | -2.0 [-2.2, -1.7] | -2.5 [-2.9, -2.1] | -1.5 [-1.9, -1.1] | -1.8 [-2.2, -1.4] | [-3.3, -0.7] |
| SGD | R − Fixed blend | -1.2 [-1.5, -1.0] | -1.7 [-2.1, -1.3] | -1.2 [-1.6, -0.8] | -0.9 [-1.2, -0.5] | [-2.3, -0.2] |
| SGD | RMT-1 − C | -0.5 [-0.7, -0.3] | -0.7 [-1.0, -0.3] | -1.1 [-1.5, -0.7] | +0.3 [-0.1, 0.6] | [-2.3, 1.3] |
| SGD | Gated blend − C | +3.0 [2.8, 3.3] | +2.7 [2.3, 3.1] | +2.2 [1.8, 2.6] | +4.2 [3.8, 4.6] | [0.4, 5.6] |
| SGD | Fixed blend − C | +2.3 [2.1, 2.6] | +1.8 [1.4, 2.2] | +1.9 [1.5, 2.3] | +3.3 [2.9, 3.6] | [0.3, 4.3] |
| SGD | Gated blend − Fixed blend | +0.7 [0.5, 1.0] | +0.9 [0.5, 1.2] | +0.3 [-0.0, 0.7] | +1.0 [0.6, 1.3] | [-0.1, 1.6] |

## New values by user turn

Test sets, percent right in the turn in which a field gets its first value. Every field counts once, scored as in the JGA of the benchmark.

| benchmark | user turn | fields | R | C | RMT-1 | Gated blend | Fixed blend | R − C | R − RMT-1 | R − Gated blend | R − Fixed blend |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MultiWOZ 2.4 | 1 | 1,476 | 90.1 | 89.2 | 89.7 | 90.7 | 89.2 | +0.9 [0.3, 1.6] | +0.4 [-0.2, 1.0] | -0.6 [-1.2, -0.0] | +0.9 [0.3, 1.5] |
| MultiWOZ 2.4 | 2-3 | 2,609 | 81.7 | 81.1 | 81.9 | 82.8 | 80.4 | +0.6 [-0.3, 1.5] | -0.2 [-1.1, 0.7] | -1.1 [-1.8, -0.3] | +1.4 [0.6, 2.2] |
| MultiWOZ 2.4 | 4-6 | 2,999 | 72.1 | 72.1 | 71.6 | 74.8 | 71.1 | -0.0 [-1.1, 1.0] | +0.5 [-0.7, 1.6] | -2.7 [-3.7, -1.7] | +1.0 [-0.0, 2.0] |
| MultiWOZ 2.4 | 7-10 | 959 | 54.1 | 59.0 | 58.5 | 60.1 | 56.8 | -4.9 [-7.2, -2.5] | -4.4 [-6.9, -2.0] | -6.0 [-8.3, -3.7] | -2.7 [-4.9, -0.5] |
| MultiWOZ 2.4 | 11+ | 35 | 48.6 | 52.4 | 43.8 | 50.5 | 46.7 | -3.8 [-19.2, 12.2] | +4.8 [-7.8, 18.5] | -1.9 [-16.2, 12.2] | +1.9 [-14.8, 19.2] |
| SGD | 1 | 3,909 | 68.7 | 69.8 | 70.3 | 69.7 | 72.1 | -1.1 [-1.7, -0.5] | -1.6 [-2.2, -1.0] | -1.0 [-1.6, -0.4] | -3.4 [-3.9, -2.8] |
| SGD | 2-3 | 9,363 | 70.2 | 72.3 | 72.7 | 73.9 | 74.3 | -2.1 [-2.5, -1.7] | -2.4 [-2.8, -2.0] | -3.7 [-4.1, -3.3] | -4.1 [-4.4, -3.7] |
| SGD | 4-6 | 9,482 | 66.3 | 68.0 | 68.0 | 70.2 | 70.4 | -1.6 [-2.1, -1.2] | -1.7 [-2.1, -1.2] | -3.9 [-4.3, -3.5] | -4.1 [-4.5, -3.6] |
| SGD | 7-10 | 6,974 | 62.1 | 64.5 | 64.5 | 66.4 | 67.0 | -2.4 [-3.0, -1.8] | -2.4 [-3.0, -1.8] | -4.3 [-4.9, -3.8] | -5.0 [-5.5, -4.4] |
| SGD | 11+ | 3,060 | 57.8 | 61.4 | 61.4 | 63.6 | 64.0 | -3.7 [-4.6, -2.7] | -3.6 [-4.6, -2.7] | -5.8 [-6.7, -5.0] | -6.2 [-7.0, -5.4] |

## Which share of the vector comes from the latest write

96 development dialogues with more than 7 user turns, the first 7 writes after the first turn, mean over the seeds, in percent. The vector that the reader gets is split into what was there before and what the transformer blocks added in this pass. Only what differs between dialogues counts.

| benchmark | arm | write 1 | write 2 | write 3 | write 4 | write 5 | write 6 | write 7 |
|---|---|---|---|---|---|---|---|---|
| MultiWOZ 2.4 | R | 46 | 38 | 31 | 24 | 20 | 16 | 12 |
| MultiWOZ 2.4 | C | 49 | 45 | 40 | 38 | 36 | 34 | 33 |
| MultiWOZ 2.4 | RMT-1 | 59 | 53 | 47 | 42 | 44 | 42 | 43 |
| MultiWOZ 2.4 | Gated blend | 44 | 27 | 21 | 16 | 14 | 10 | 8 |
| MultiWOZ 2.4 | Fixed blend | 40 | 34 | 28 | 23 | 23 | 21 | 20 |
| SGD | R | 75 | 61 | 52 | 43 | 49 | 29 | 26 |
| SGD | C | 87 | 79 | 64 | 61 | 61 | 59 | 60 |
| SGD | RMT-1 | 87 | 79 | 72 | 71 | 69 | 70 | 67 |
| SGD | Gated blend | 70 | 56 | 44 | 42 | 41 | 31 | 25 |
| SGD | Fixed blend | 72 | 63 | 52 | 52 | 49 | 47 | 46 |

What the gate keeps of the old vector, mean over its 768 coordinates, in percent. The fixed blend keeps 50 at every write and has 0.8 left after seven.

| benchmark | write 1 | write 2 | write 3 | write 4 | write 5 | write 6 | write 7 | left of a vector after these seven |
|---|---|---|---|---|---|---|---|---|
| MultiWOZ 2.4 | 53 | 61 | 67 | 71 | 74 | 78 | 83 | 15 |
| SGD | 44 | 61 | 67 | 71 | 72 | 76 | 80 | 9 |
