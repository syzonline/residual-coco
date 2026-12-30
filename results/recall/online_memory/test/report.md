# Online state tracking with one vector: test sets

Built by `python -m recall.online_report --split test` from saved predictions. 45 of 45 runs are scored. [DESIGN.md](../DESIGN.md) has the task, the arms and the predictions.

Both benchmarks are used as one-vector streaming adaptations: the model never sees the history again, so the scores cannot be compared with published ones. All numbers are percentages or percentage points. The first line of a cell is the mean over seeds with its 95% interval over whole dialogues (Series: documents within each load), the second line has the seeds 17 / 29 / 43. The intervals do not include the variation between seeds.

## Joint goal accuracy

MultiWOZ 2.4: share of all user turns with all 30 fields right. SGD: official score over all user frames (`#ALL_SERVICES`).

|  | MultiWOZ 2.4: JGA | MultiWOZ 2.4: R minus this arm | SGD: JGA | SGD: R minus this arm |
|---|---|---|---|---|
| **Residual Coconut (R)** | 37.8 [36.3, 39.4]<br>38.2 / 38.1 / 37.3 | – | 35.6 [34.9, 36.3]<br>35.1 / 35.8 / 36.1 | – |
| Coconut (C) | 34.8 [33.4, 36.2]<br>35.5 / 35.6 / 33.1 | +3.1 [2.3, 3.8]<br>+2.7 / +2.4 / +4.2 | 34.6 [33.9, 35.2]<br>35.0 / 35.1 / 33.7 | +1.1 [0.8, 1.3]<br>+0.1 / +0.7 / +2.4 |
| Online RMT-1 | 34.2 [32.8, 35.6]<br>35.0 / 34.9 / 32.7 | +3.7 [2.8, 4.5]<br>+3.2 / +3.2 / +4.6 | 34.1 [33.4, 34.7]<br>34.3 / 34.0 / 34.0 | +1.6 [1.3, 1.9]<br>+0.8 / +1.8 / +2.1 |
| Gated blend | 38.7 [37.1, 40.3]<br>38.8 / 38.9 / 38.2 | -0.8 [-1.5, -0.1]<br>-0.7 / -0.9 / -0.9 | 37.6 [36.9, 38.3]<br>37.6 / 37.3 / 37.9 | -2.0 [-2.2, -1.7]<br>-2.5 / -1.5 / -1.8 |
| Fixed blend | 36.1 [34.6, 37.6]<br>36.8 / 35.2 / 36.4 | +1.7 [1.0, 2.4]<br>+1.4 / +2.9 / +0.9 | 36.9 [36.2, 37.6]<br>36.8 / 37.0 / 36.9 | -1.2 [-1.5, -1.0]<br>-1.7 / -1.2 / -0.9 |

Decision rule of the brief: a consistent advantage needs a gain at every seed and an interval above zero on both benchmarks.

| R against | MultiWOZ 2.4 | SGD | result |
|---|---|---|---|
| Coconut (C) | ahead at every seed, interval above zero | ahead at every seed, interval above zero | consistent advantage of R |
| Online RMT-1 | ahead at every seed, interval above zero | ahead at every seed, interval above zero | consistent advantage of R |
| Gated blend | behind at every seed, interval below zero | behind at every seed, interval below zero | consistent disadvantage of R |
| Fixed blend | ahead at every seed, interval above zero | behind at every seed, interval below zero | no consistent advantage across the benchmarks |

## Dialogue breakdown

Qualifying: the turn keeps a filled field, fills one that never had a value, and changes nothing else. Kept, new and changed fields are averaged within a turn or frame first. Filled and empty fields are those with and without a value in the reference. The score of the filled fields on SGD is the official average goal accuracy, and slot accuracy counts all 30 fields of a MultiWOZ turn.

| benchmark | subset | score | units | dialogues | R | C | RMT-1 | Gated blend | Fixed blend |
|---|---|---|---|---|---|---|---|---|---|
| MultiWOZ 2.4 | all user turns | JGA | 7,372 | 1,000 | 37.8 [36.3, 39.4]<br>38.2 / 38.1 / 37.3 | 34.8 [33.4, 36.2]<br>35.5 / 35.6 / 33.1 | 34.2 [32.8, 35.6]<br>35.0 / 34.9 / 32.7 | 38.7 [37.1, 40.3]<br>38.8 / 38.9 / 38.2 | 36.1 [34.6, 37.6]<br>36.8 / 35.2 / 36.4 |
| MultiWOZ 2.4 | all user turns | filled fields | 7,262 | 1,000 | 81.8 [80.9, 82.6]<br>82.6 / 81.8 / 80.9 | 79.4 [78.6, 80.2]<br>81.2 / 79.7 / 77.3 | 79.6 [78.8, 80.5]<br>80.0 / 80.3 / 78.7 | 82.9 [82.1, 83.7]<br>83.4 / 82.8 / 82.6 | 80.6 [79.8, 81.4]<br>81.1 / 79.4 / 81.2 |
| MultiWOZ 2.4 | all user turns | empty fields | 7,372 | 1,000 | 99.0 [98.9, 99.1]<br>98.9 / 99.0 / 99.2 | 98.6 [98.5, 98.8]<br>98.1 / 98.7 / 99.1 | 98.4 [98.3, 98.5]<br>98.6 / 98.3 / 98.4 | 99.0 [98.9, 99.1]<br>99.0 / 99.1 / 99.0 | 98.9 [98.8, 99.0]<br>98.8 / 99.0 / 98.9 |
| MultiWOZ 2.4 | all user turns | slot accuracy | 7,372 | 1,000 | 95.2 [94.9, 95.4]<br>95.2 / 95.1 / 95.1 | 94.3 [94.0, 94.5]<br>94.3 / 94.3 / 94.2 | 94.1 [93.8, 94.3]<br>94.3 / 94.1 / 93.9 | 95.4 [95.2, 95.7]<br>95.5 / 95.5 / 95.3 | 94.8 [94.6, 95.0]<br>94.8 / 94.7 / 94.9 |
| MultiWOZ 2.4 | qualifying | JGA | 3,476 | 987 | 32.5 [30.7, 34.3]<br>33.6 / 32.5 / 31.3 | 29.6 [27.9, 31.2]<br>31.0 / 31.0 / 26.8 | 29.1 [27.4, 30.8]<br>29.6 / 30.4 / 27.2 | 33.4 [31.6, 35.3]<br>33.7 / 34.1 / 32.5 | 30.8 [29.0, 32.6]<br>31.2 / 29.7 / 31.5 |
| MultiWOZ 2.4 | qualifying | kept fields | 3,476 | 987 | 84.8 [83.9, 85.7]<br>85.6 / 85.0 / 83.9 | 82.5 [81.6, 83.4]<br>84.2 / 82.8 / 80.6 | 82.6 [81.8, 83.5]<br>83.1 / 83.6 / 81.3 | 85.3 [84.5, 86.2]<br>86.1 / 85.1 / 84.7 | 83.9 [83.0, 84.8]<br>83.8 / 83.5 / 84.3 |
| MultiWOZ 2.4 | qualifying | new fields | 3,476 | 987 | 70.7 [69.5, 71.9]<br>72.5 / 70.7 / 68.9 | 71.4 [70.2, 72.5]<br>74.1 / 73.5 / 66.5 | 71.7 [70.5, 72.8]<br>71.6 / 72.9 / 70.5 | 73.2 [72.1, 74.4]<br>73.2 / 73.1 / 73.4 | 69.9 [68.6, 71.0]<br>71.0 / 66.6 / 72.0 |
| MultiWOZ 2.4 | a value changes | changed fields | 439 | 324 | 57.4 [53.5, 61.5]<br>59.2 / 55.2 / 57.9 | 63.1 [59.3, 67.1]<br>64.1 / 63.3 / 62.0 | 62.4 [58.4, 66.4]<br>62.6 / 62.5 / 62.0 | 65.1 [61.2, 69.1]<br>64.0 / 65.1 / 66.3 | 61.0 [57.0, 65.1]<br>60.1 / 62.0 / 60.9 |
| SGD | all user frames | JGA | 46,116 | 4,201 | 35.6 [34.9, 36.3]<br>35.1 / 35.8 / 36.1 | 34.6 [33.9, 35.2]<br>35.0 / 35.1 / 33.7 | 34.1 [33.4, 34.7]<br>34.3 / 34.0 / 34.0 | 37.6 [36.9, 38.3]<br>37.6 / 37.3 / 37.9 | 36.9 [36.2, 37.6]<br>36.8 / 37.0 / 36.9 |
| SGD | seen services | JGA | 11,539 | 2,109 | 69.5 [68.2, 70.8]<br>68.2 / 70.4 / 70.0 | 66.7 [65.5, 68.0]<br>66.9 / 66.9 / 66.4 | 65.9 [64.6, 67.2]<br>66.5 / 65.3 / 65.8 | 70.3 [69.0, 71.6]<br>70.0 / 70.2 / 70.6 | 69.2 [67.9, 70.5]<br>68.6 / 69.8 / 69.3 |
| SGD | unseen services | JGA | 34,577 | 3,641 | 24.3 [23.7, 25.0]<br>24.0 / 24.2 / 24.8 | 23.8 [23.2, 24.4]<br>24.3 / 24.4 / 22.8 | 23.5 [22.9, 24.0]<br>23.5 / 23.5 / 23.4 | 26.7 [26.0, 27.4]<br>26.8 / 26.3 / 27.0 | 26.1 [25.4, 26.8]<br>26.1 / 26.0 / 26.2 |
| SGD | all user frames | filled fields | 42,497 | 4,189 | 68.0 [67.4, 68.5]<br>67.5 / 69.2 / 67.1 | 67.4 [66.8, 68.0]<br>67.6 / 68.0 / 66.7 | 67.4 [66.8, 67.9]<br>67.1 / 68.3 / 66.7 | 70.4 [69.8, 71.0]<br>69.7 / 71.0 / 70.4 | 70.1 [69.5, 70.6]<br>69.7 / 70.1 / 70.3 |
| SGD | all user frames | empty fields | 37,081 | 4,171 | 90.3 [89.9, 90.7]<br>90.1 / 88.7 / 92.1 | 88.8 [88.5, 89.2]<br>89.2 / 88.2 / 89.1 | 88.4 [88.0, 88.8]<br>88.5 / 87.6 / 89.0 | 89.7 [89.3, 90.1]<br>90.0 / 89.1 / 90.1 | 89.3 [88.9, 89.6]<br>89.2 / 89.1 / 89.5 |
| SGD | qualifying | JGA | 13,511 | 3,971 | 22.5 [21.8, 23.2]<br>22.4 / 22.4 / 22.7 | 21.7 [21.0, 22.4]<br>22.2 / 22.5 / 20.5 | 21.4 [20.7, 22.0]<br>21.4 / 21.7 / 21.0 | 25.1 [24.3, 25.9]<br>24.2 / 25.1 / 26.0 | 24.6 [23.8, 25.3]<br>24.4 / 24.4 / 24.9 |
| SGD | qualifying | kept fields | 13,511 | 3,971 | 67.2 [66.4, 67.9]<br>66.6 / 68.5 / 66.4 | 65.3 [64.5, 66.0]<br>65.7 / 65.6 / 64.5 | 65.4 [64.6, 66.1]<br>65.0 / 65.8 / 65.2 | 69.2 [68.4, 69.9]<br>68.8 / 69.5 / 69.2 | 68.4 [67.7, 69.2]<br>67.7 / 68.6 / 69.1 |
| SGD | qualifying | new fields | 13,511 | 3,971 | 61.5 [60.8, 62.2]<br>61.5 / 62.1 / 61.0 | 64.6 [63.9, 65.2]<br>64.5 / 65.1 / 64.1 | 65.0 [64.3, 65.7]<br>65.2 / 66.2 / 63.7 | 66.2 [65.5, 66.9]<br>64.6 / 67.5 / 66.5 | 66.0 [65.4, 66.7]<br>66.5 / 65.1 / 66.5 |
| SGD | a value changes | changed fields | 2,097 | 1,551 | 66.6 [65.0, 68.2]<br>65.1 / 68.2 / 66.5 | 69.6 [68.0, 71.2]<br>70.2 / 68.7 / 69.9 | 69.8 [68.2, 71.4]<br>68.6 / 71.2 / 69.7 | 70.7 [69.0, 72.3]<br>68.5 / 72.2 / 71.2 | 68.9 [67.3, 70.6]<br>69.0 / 68.6 / 69.2 |

| benchmark | subset | score | units | dialogues | R − C | R − RMT-1 | R − Gated blend | R − Fixed blend |
|---|---|---|---|---|---|---|---|---|
| MultiWOZ 2.4 | all user turns | JGA | 7,372 | 1,000 | +3.1 [2.3, 3.8]<br>+2.7 / +2.4 / +4.2 | +3.7 [2.8, 4.5]<br>+3.2 / +3.2 / +4.6 | -0.8 [-1.5, -0.1]<br>-0.7 / -0.9 / -0.9 | +1.7 [1.0, 2.4]<br>+1.4 / +2.9 / +0.9 |
| MultiWOZ 2.4 | all user turns | filled fields | 7,262 | 1,000 | +2.4 [2.0, 2.8]<br>+1.4 / +2.1 / +3.7 | +2.1 [1.7, 2.5]<br>+2.6 / +1.5 / +2.2 | -1.1 [-1.5, -0.8]<br>-0.8 / -1.0 / -1.6 | +1.2 [0.9, 1.5]<br>+1.4 / +2.4 / -0.3 |
| MultiWOZ 2.4 | all user turns | empty fields | 7,372 | 1,000 | +0.4 [0.3, 0.5]<br>+0.8 / +0.3 / +0.1 | +0.6 [0.5, 0.7]<br>+0.3 / +0.7 / +0.8 | -0.0 [-0.1, 0.1]<br>-0.1 / -0.1 / +0.2 | +0.1 [0.0, 0.2]<br>+0.1 / -0.0 / +0.3 |
| MultiWOZ 2.4 | all user turns | slot accuracy | 7,372 | 1,000 | +0.9 [0.8, 1.0]<br>+1.0 / +0.8 / +1.0 | +1.1 [1.0, 1.2]<br>+0.9 / +1.1 / +1.2 | -0.3 [-0.4, -0.2]<br>-0.3 / -0.4 / -0.2 | +0.4 [0.3, 0.4]<br>+0.4 / +0.5 / +0.2 |
| MultiWOZ 2.4 | qualifying | JGA | 3,476 | 987 | +2.9 [2.0, 3.9]<br>+2.6 / +1.6 / +4.6 | +3.4 [2.4, 4.4]<br>+4.0 / +2.2 / +4.1 | -0.9 [-1.8, -0.1]<br>-0.1 / -1.6 / -1.2 | +1.7 [0.8, 2.6]<br>+2.4 / +2.9 / -0.2 |
| MultiWOZ 2.4 | qualifying | kept fields | 3,476 | 987 | +2.3 [1.8, 2.8]<br>+1.4 / +2.2 / +3.2 | +2.2 [1.7, 2.7]<br>+2.5 / +1.4 / +2.6 | -0.5 [-0.9, -0.1]<br>-0.6 / -0.1 / -0.8 | +0.9 [0.5, 1.4]<br>+1.7 / +1.5 / -0.4 |
| MultiWOZ 2.4 | qualifying | new fields | 3,476 | 987 | -0.7 [-1.5, 0.2]<br>-1.7 / -2.8 / +2.4 | -1.0 [-1.9, -0.1]<br>+0.8 / -2.2 / -1.6 | -2.5 [-3.3, -1.7]<br>-0.7 / -2.4 / -4.5 | +0.8 [0.1, 1.6]<br>+1.5 / +4.1 / -3.1 |
| MultiWOZ 2.4 | a value changes | changed fields | 439 | 324 | -5.7 [-8.1, -3.2]<br>-4.9 / -8.1 / -4.1 | -4.9 [-7.8, -2.1]<br>-3.4 / -7.3 / -4.1 | -7.7 [-10.3, -5.1]<br>-4.8 / -9.9 / -8.4 | -3.6 [-5.9, -1.2]<br>-0.9 / -6.7 / -3.1 |
| SGD | all user frames | JGA | 46,116 | 4,201 | +1.1 [0.8, 1.3]<br>+0.1 / +0.7 / +2.4 | +1.6 [1.3, 1.9]<br>+0.8 / +1.8 / +2.1 | -2.0 [-2.2, -1.7]<br>-2.5 / -1.5 / -1.8 | -1.2 [-1.5, -1.0]<br>-1.7 / -1.2 / -0.9 |
| SGD | seen services | JGA | 11,539 | 2,109 | +2.8 [2.2, 3.4]<br>+1.3 / +3.5 / +3.6 | +3.6 [3.0, 4.3]<br>+1.6 / +5.1 / +4.2 | -0.8 [-1.3, -0.2]<br>-1.9 / +0.2 / -0.6 | +0.3 [-0.3, 0.9]<br>-0.5 / +0.6 / +0.7 |
| SGD | unseen services | JGA | 34,577 | 3,641 | +0.5 [0.2, 0.8]<br>-0.3 / -0.2 / +2.0 | +0.9 [0.6, 1.2]<br>+0.5 / +0.7 / +1.4 | -2.4 [-2.7, -2.1]<br>-2.8 / -2.1 / -2.2 | -1.8 [-2.0, -1.5]<br>-2.1 / -1.8 / -1.4 |
| SGD | all user frames | filled fields | 42,497 | 4,189 | +0.5 [0.3, 0.7]<br>-0.1 / +1.2 / +0.4 | +0.6 [0.4, 0.8]<br>+0.4 / +0.9 / +0.5 | -2.4 [-2.6, -2.2]<br>-2.2 / -1.8 / -3.3 | -2.1 [-2.3, -1.9]<br>-2.2 / -0.8 / -3.2 |
| SGD | all user frames | empty fields | 37,081 | 4,171 | +1.5 [1.2, 1.7]<br>+0.9 / +0.5 / +2.9 | +1.9 [1.7, 2.2]<br>+1.7 / +1.1 / +3.1 | +0.6 [0.3, 0.8]<br>+0.1 / -0.4 / +2.0 | +1.0 [0.8, 1.3]<br>+0.9 / -0.4 / +2.6 |
| SGD | qualifying | JGA | 13,511 | 3,971 | +0.8 [0.4, 1.2]<br>+0.2 / -0.1 / +2.2 | +1.1 [0.7, 1.5]<br>+1.0 / +0.7 / +1.7 | -2.6 [-3.0, -2.2]<br>-1.8 / -2.7 / -3.3 | -2.1 [-2.5, -1.7]<br>-2.0 / -2.0 / -2.2 |
| SGD | qualifying | kept fields | 13,511 | 3,971 | +1.9 [1.6, 2.2]<br>+0.9 / +3.0 / +1.9 | +1.8 [1.5, 2.1]<br>+1.6 / +2.7 / +1.1 | -2.0 [-2.3, -1.7]<br>-2.2 / -0.9 / -2.8 | -1.3 [-1.6, -1.0]<br>-1.1 / -0.0 / -2.7 |
| SGD | qualifying | new fields | 13,511 | 3,971 | -3.0 [-3.4, -2.7]<br>-3.0 / -3.0 / -3.1 | -3.5 [-3.8, -3.1]<br>-3.6 / -4.1 / -2.7 | -4.7 [-5.0, -4.4]<br>-3.1 / -5.4 / -5.5 | -4.5 [-4.8, -4.2]<br>-5.0 / -3.0 / -5.5 |
| SGD | a value changes | changed fields | 2,097 | 1,551 | -3.0 [-3.9, -2.1]<br>-5.1 / -0.5 / -3.4 | -3.2 [-4.1, -2.3]<br>-3.5 / -3.0 / -3.2 | -4.1 [-4.9, -3.2]<br>-3.4 / -4.0 / -4.7 | -2.3 [-3.2, -1.5]<br>-3.9 / -0.4 / -2.8 |

What a filled field got as an answer, in percent of all such fields. This table was added after the validation results of seed 17. An answer counts as right here if it is one of the accepted spellings, up to case and spaces, so there is no partial credit. An earlier value is one that the field had before in the same dialogue. The intervals are in the CSV files.

| benchmark | fields | answer | R | C | RMT-1 | Gated blend | Fixed blend |
|---|---|---|---|---|---|---|---|
| MultiWOZ 2.4 | kept, 33,764 | the right value | 79.3 | 74.9 | 75.0 | 80.5 | 77.5 |
| MultiWOZ 2.4 | kept, 33,764 | an earlier value | 0.9 | 0.7 | 0.7 | 0.7 | 0.8 |
| MultiWOZ 2.4 | kept, 33,764 | nothing | 10.4 | 11.7 | 9.9 | 9.5 | 11.3 |
| MultiWOZ 2.4 | kept, 33,764 | something else | 9.4 | 12.8 | 14.4 | 9.3 | 10.5 |
| MultiWOZ 2.4 | new, 8,078 | the right value | 76.3 | 76.5 | 76.6 | 78.4 | 75.6 |
| MultiWOZ 2.4 | new, 8,078 | nothing | 16.1 | 15.1 | 13.9 | 14.1 | 17.0 |
| MultiWOZ 2.4 | new, 8,078 | something else | 7.7 | 8.4 | 9.5 | 7.5 | 7.4 |
| MultiWOZ 2.4 | changed, 459 | the right value | 56.8 | 62.3 | 61.5 | 64.4 | 60.2 |
| MultiWOZ 2.4 | changed, 459 | an earlier value | 27.9 | 21.8 | 21.5 | 19.8 | 23.8 |
| MultiWOZ 2.4 | changed, 459 | nothing | 3.7 | 3.2 | 3.1 | 4.2 | 3.9 |
| MultiWOZ 2.4 | changed, 459 | something else | 11.6 | 12.7 | 13.9 | 11.5 | 12.1 |
| SGD | kept, 113,817 | the right value | 59.5 | 56.3 | 56.1 | 61.7 | 60.5 |
| SGD | kept, 113,817 | an earlier value | 0.5 | 0.3 | 0.3 | 0.4 | 0.3 |
| SGD | kept, 113,817 | nothing | 18.0 | 17.3 | 16.9 | 15.9 | 17.1 |
| SGD | kept, 113,817 | something else | 22.1 | 26.2 | 26.7 | 22.0 | 22.1 |
| SGD | new, 32,788 | the right value | 59.7 | 61.2 | 61.0 | 63.6 | 63.7 |
| SGD | new, 32,788 | nothing | 23.4 | 21.1 | 20.5 | 20.6 | 19.6 |
| SGD | new, 32,788 | something else | 17.0 | 17.7 | 18.5 | 15.8 | 16.7 |
| SGD | changed, 2,471 | the right value | 53.7 | 58.2 | 58.1 | 60.0 | 57.6 |
| SGD | changed, 2,471 | an earlier value | 11.0 | 8.2 | 7.6 | 7.8 | 8.9 |
| SGD | changed, 2,471 | nothing | 11.9 | 11.9 | 12.0 | 11.7 | 10.4 |
| SGD | changed, 2,471 | something else | 23.5 | 21.7 | 22.2 | 20.6 | 23.1 |

![Filled fields by the age of their value, and the lead of R in joint goal accuracy by user turn](figure.png)

## Series: five edits to different facts or to one

6,000 new documents with 6, 8 or 16 facts. H × E is the chance that a random untouched and a random changed fact are both right, a different number from the sampled-pair score of the earlier study. The fixed pair is one untouched fact and the fact of the last event, which brings the same value in both conditions.

| benchmark | subset | score | units | R | C | RMT-1 | Gated blend | Fixed blend |
|---|---|---|---|---|---|---|---|---|
| Series | five facts | H × E | 6,000 | 37.3 [36.9, 37.7]<br>35.4 / 38.6 / 38.0 | 21.4 [21.0, 21.7]<br>20.6 / 22.3 / 21.2 | 25.1 [24.7, 25.5]<br>24.2 / 25.7 / 25.5 | 35.8 [35.4, 36.2]<br>33.2 / 37.8 / 36.4 | 33.0 [32.6, 33.4]<br>32.5 / 33.4 / 33.1 |
| Series | five facts | H, untouched facts | 6,000 | 56.0 [55.6, 56.5]<br>55.2 / 57.3 / 55.6 | 36.2 [35.7, 36.7]<br>34.6 / 36.8 / 37.3 | 39.3 [38.8, 39.8]<br>39.0 / 39.6 / 39.2 | 53.2 [52.7, 53.6]<br>51.5 / 51.5 / 56.5 | 51.4 [50.9, 51.9]<br>49.2 / 51.6 / 53.4 |
| Series | five facts | E, changed facts | 6,000 | 62.9 [62.6, 63.2]<br>60.4 / 63.7 / 64.5 | 56.9 [56.6, 57.2]<br>57.7 / 59.0 / 54.0 | 61.3 [61.0, 61.6]<br>59.2 / 63.0 / 61.8 | 63.8 [63.5, 64.1]<br>60.7 / 70.6 / 60.1 | 61.3 [61.0, 61.6]<br>62.9 / 62.5 / 58.5 |
| Series | five facts | last event's fact | 6,000 | 71.8 [71.1, 72.4]<br>70.1 / 70.5 / 74.7 | 75.3 [74.7, 75.9]<br>75.7 / 79.2 / 71.1 | 79.1 [78.5, 79.7]<br>75.2 / 81.0 / 81.2 | 76.2 [75.7, 76.8]<br>72.9 / 81.7 / 74.2 | 73.2 [72.6, 73.8]<br>76.8 / 73.6 / 69.2 |
| Series | five facts | fixed pair, both right | 6,000 | 42.2 [41.5, 42.9]<br>41.0 / 42.5 / 43.1 | 28.1 [27.5, 28.8]<br>26.8 / 29.6 / 28.0 | 32.2 [31.6, 32.9]<br>30.7 / 32.2 / 33.8 | 42.3 [41.7, 43.0]<br>39.1 / 43.6 / 44.3 | 39.1 [38.3, 39.7]<br>39.1 / 39.4 / 38.6 |
| Series | one fact, five times | last event's fact | 6,000 | 28.0 [27.3, 28.8]<br>26.8 / 26.3 / 31.1 | 61.6 [60.9, 62.3]<br>62.5 / 65.5 / 56.9 | 67.4 [66.7, 68.1]<br>62.4 / 67.5 / 72.2 | 33.3 [32.5, 34.1]<br>30.6 / 36.4 / 32.9 | 42.2 [41.4, 43.0]<br>47.8 / 40.2 / 38.5 |
| Series | one fact, five times | fixed pair, both right | 6,000 | 18.4 [17.8, 19.0]<br>16.5 / 18.0 / 20.6 | 30.4 [29.7, 31.0]<br>30.1 / 33.0 / 28.0 | 35.4 [34.8, 36.1]<br>32.6 / 35.8 / 38.0 | 21.9 [21.3, 22.6]<br>19.5 / 24.0 / 22.3 | 26.2 [25.5, 26.9]<br>28.9 / 25.8 / 24.1 |
| Series | one fact − five facts | last event's fact | 6,000 | -43.7 [-44.6, -42.9]<br>-43.4 / -44.3 / -43.6 | -13.7 [-14.5, -13.0]<br>-13.2 / -13.7 / -14.2 | -11.7 [-12.4, -11.0]<br>-12.7 / -13.5 / -8.9 | -43.0 [-43.8, -42.1]<br>-42.3 / -45.3 / -41.3 | -31.0 [-31.9, -30.2]<br>-29.0 / -33.4 / -30.7 |
| Series | one fact − five facts | fixed pair, both right | 6,000 | -23.8 [-24.6, -23.0]<br>-24.5 / -24.5 / -22.4 | 2.2 [1.5, 3.0]<br>3.3 / 3.4 / -0.0 | 3.2 [2.5, 4.0]<br>1.9 / 3.5 / 4.2 | -20.4 [-21.2, -19.6]<br>-19.7 / -19.6 / -21.9 | -12.8 [-13.7, -12.0]<br>-10.3 / -13.7 / -14.5 |

| benchmark | subset | score | units | R − C | R − RMT-1 | R − Gated blend | R − Fixed blend |
|---|---|---|---|---|---|---|---|
| Series | five facts | H × E | 6,000 | +15.9 [15.5, 16.4]<br>+14.8 / +16.3 / +16.8 | +12.2 [11.7, 12.7]<br>+11.2 / +12.9 / +12.5 | +1.5 [1.0, 2.0]<br>+2.2 / +0.8 / +1.6 | +4.3 [3.9, 4.8]<br>+2.9 / +5.3 / +4.8 |
| Series | five facts | H, untouched facts | 6,000 | +19.8 [19.2, 20.4]<br>+20.6 / +20.5 / +18.3 | +16.7 [16.2, 17.3]<br>+16.1 / +17.7 / +16.4 | +2.8 [2.3, 3.4]<br>+3.6 / +5.8 / -0.9 | +4.6 [4.1, 5.2]<br>+6.0 / +5.7 / +2.2 |
| Series | five facts | E, changed facts | 6,000 | +6.0 [5.6, 6.3]<br>+2.6 / +4.7 / +10.5 | +1.6 [1.2, 1.9]<br>+1.2 / +0.7 / +2.7 | -0.9 [-1.3, -0.6]<br>-0.3 / -6.9 / +4.5 | +1.6 [1.2, 1.9]<br>-2.6 / +1.2 / +6.1 |
| Series | five facts | last event's fact | 6,000 | -3.6 [-4.4, -2.8]<br>-5.5 / -8.7 / +3.6 | -7.3 [-8.1, -6.6]<br>-5.0 / -10.4 / -6.5 | -4.5 [-5.2, -3.8]<br>-2.7 / -11.2 / +0.5 | -1.4 [-2.2, -0.7]<br>-6.7 / -3.0 / +5.5 |
| Series | five facts | fixed pair, both right | 6,000 | +14.1 [13.2, 14.9]<br>+14.2 / +13.0 / +15.0 | +10.0 [9.1, 10.8]<br>+10.3 / +10.3 / +9.3 | -0.1 [-1.0, 0.7]<br>+1.9 / -1.1 / -1.2 | +3.1 [2.3, 4.0]<br>+1.8 / +3.1 / +4.5 |
| Series | one fact, five times | last event's fact | 6,000 | -33.6 [-34.5, -32.7]<br>-35.7 / -39.2 / -25.8 | -39.3 [-40.2, -38.4]<br>-35.7 / -41.2 / -41.2 | -5.3 [-6.0, -4.5]<br>-3.9 / -10.1 / -1.9 | -14.1 [-14.9, -13.3]<br>-21.1 / -13.9 / -7.5 |
| Series | one fact, five times | fixed pair, both right | 6,000 | -12.0 [-12.8, -11.2]<br>-13.6 / -15.0 / -7.4 | -17.1 [-17.9, -16.2]<br>-16.1 / -17.7 / -17.4 | -3.5 [-4.3, -2.9]<br>-3.0 / -5.9 / -1.7 | -7.9 [-8.6, -7.1]<br>-12.4 / -7.8 / -3.5 |
| Series | one fact − five facts | last event's fact | 6,000 | -30.0 [-31.0, -29.0]<br>-30.1 / -30.6 / -29.4 | -32.0 [-33.0, -31.0]<br>-30.6 / -30.8 / -34.7 | -0.8 [-1.7, 0.2]<br>-1.1 / +1.1 / -2.3 | -12.7 [-13.7, -11.7]<br>-14.4 / -10.8 / -12.9 |
| Series | one fact − five facts | fixed pair, both right | 6,000 | -26.1 [-27.1, -25.0]<br>-27.8 / -28.0 / -22.4 | -27.0 [-28.1, -26.0]<br>-26.4 / -28.0 / -26.7 | -3.4 [-4.4, -2.4]<br>-4.8 / -4.9 / -0.5 | -11.0 [-12.0, -10.0]<br>-14.2 / -10.9 / -7.9 |

## Runs

| benchmark | arm | seed | status | precision | commit | added parameters | validation score by epoch | chosen epoch | updates | hours | peak memory, GB | writes | writer tokens per later write | questions | truncated answers | malformed answers |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MultiWOZ 2.4 | R | 17 | scored | bf16 | ade43cd | 0 | 19.5 / 34.0 / 37.2 | 3 | 2664 | 0.64 | 13.30 | 7372 | 41.52 | 221160 | 0 | 0 |
| MultiWOZ 2.4 | R | 29 | scored | bf16 | 10bfc70 | 0 | 23.6 / 34.4 / 37.5 | 3 | 2664 | 0.63 | 13.30 | 7372 | 41.52 | 221160 | 1 | 0 |
| MultiWOZ 2.4 | R | 43 | scored | bf16 | 10bfc70 | 0 | 18.8 / 35.4 / 36.0 | 3 | 2664 | 0.63 | 13.30 | 7372 | 41.52 | 221160 | 0 | 0 |
| MultiWOZ 2.4 | C | 17 | scored | bf16 | ade43cd | 0 | 18.4 / 31.3 / 34.9 | 3 | 2664 | 0.62 | 13.40 | 7372 | 41.52 | 221160 | 0 | 0 |
| MultiWOZ 2.4 | C | 29 | scored | bf16 | 10bfc70 | 0 | 17.8 / 31.7 / 34.6 | 3 | 2664 | 0.65 | 13.40 | 7372 | 41.52 | 221160 | 0 | 0 |
| MultiWOZ 2.4 | C | 43 | scored | bf16 | 10bfc70 | 0 | 17.6 / 27.4 / 32.3 | 3 | 2664 | 0.59 | 13.40 | 7372 | 41.52 | 221160 | 0 | 0 |
| MultiWOZ 2.4 | RMT-1 | 17 | scored | bf16 | ade43cd | 0 | 16.4 / 22.0 / 33.6 | 3 | 2664 | 0.63 | 13.50 | 7372 | 42.52 | 221160 | 0 | 0 |
| MultiWOZ 2.4 | RMT-1 | 29 | scored | bf16 | 10bfc70 | 0 | 15.9 / 21.1 / 34.0 | 3 | 2664 | 0.65 | 13.50 | 7372 | 42.52 | 221160 | 2 | 0 |
| MultiWOZ 2.4 | RMT-1 | 43 | scored | bf16 | 10bfc70 | 0 | 15.9 / 22.7 / 32.6 | 3 | 2664 | 0.63 | 13.50 | 7372 | 42.52 | 221160 | 0 | 0 |
| MultiWOZ 2.4 | Gated blend | 17 | scored | bf16 | ade43cd | 1180416 | 19.4 / 35.5 / 37.1 | 3 | 2664 | 0.59 | 13.40 | 7372 | 41.52 | 221160 | 0 | 0 |
| MultiWOZ 2.4 | Gated blend | 29 | scored | bf16 | 10bfc70 | 1180416 | 19.8 / 33.8 / 37.3 | 3 | 2664 | 0.58 | 13.40 | 7372 | 41.52 | 221160 | 0 | 0 |
| MultiWOZ 2.4 | Gated blend | 43 | scored | bf16 | 10bfc70 | 1180416 | 17.4 / 34.8 / 37.3 | 3 | 2664 | 0.63 | 13.40 | 7372 | 41.52 | 221160 | 0 | 0 |
| MultiWOZ 2.4 | Fixed blend | 17 | scored | bf16 | ade43cd | 0 | 18.9 / 34.2 / 35.8 | 3 | 2664 | 0.56 | 13.40 | 7372 | 41.52 | 221160 | 0 | 0 |
| MultiWOZ 2.4 | Fixed blend | 29 | scored | bf16 | 10bfc70 | 0 | 18.7 / 32.5 / 34.8 | 3 | 2664 | 0.58 | 13.40 | 7372 | 41.52 | 221160 | 0 | 0 |
| MultiWOZ 2.4 | Fixed blend | 43 | scored | bf16 | 10bfc70 | 0 | 16.5 / 33.8 / 35.9 | 3 | 2664 | 0.60 | 13.40 | 7372 | 41.52 | 221160 | 2 | 0 |
| SGD | R | 17 | scored | bf16 | ade43cd | 0 | 44.8 / 54.1 / 55.4 | 3 | 7734 | 1.38 | 12.80 | 42297 | 32.53 | 267684 | 15 | 0 |
| SGD | R | 29 | scored | bf16 | 10bfc70 | 0 | 44.9 / 54.5 / 58.3 | 3 | 7734 | 1.37 | 12.90 | 42297 | 32.53 | 267684 | 2 | 2 |
| SGD | R | 43 | scored | bf16 | 10bfc70 | 0 | 45.4 / 54.7 / 57.9 | 3 | 7734 | 1.42 | 12.70 | 42297 | 32.53 | 267684 | 0 | 2 |
| SGD | C | 17 | scored | bf16 | ade43cd | 0 | 42.1 / 50.0 / 54.0 | 3 | 7734 | 1.54 | 12.80 | 42297 | 32.53 | 267684 | 4 | 2 |
| SGD | C | 29 | scored | bf16 | 10bfc70 | 0 | 40.0 / 48.8 / 53.8 | 3 | 7734 | 1.53 | 12.90 | 42297 | 32.53 | 267684 | 14 | 1 |
| SGD | C | 43 | scored | bf16 | 10bfc70 | 0 | 42.0 / 48.6 / 53.0 | 3 | 7734 | 1.42 | 12.80 | 42297 | 32.53 | 267684 | 1 | 0 |
| SGD | RMT-1 | 17 | scored | bf16 | ade43cd | 0 | 40.1 / 46.8 / 52.3 | 3 | 7734 | 1.42 | 13.00 | 42297 | 33.53 | 267684 | 9 | 0 |
| SGD | RMT-1 | 29 | scored | bf16 | 10bfc70 | 0 | 40.6 / 47.9 / 53.0 | 3 | 7734 | 1.41 | 13.00 | 42297 | 33.53 | 267684 | 26 | 0 |
| SGD | RMT-1 | 43 | scored | bf16 | 10bfc70 | 0 | 40.2 / 47.5 / 52.6 | 3 | 7734 | 1.43 | 12.90 | 42297 | 33.53 | 267684 | 33 | 0 |
| SGD | Gated blend | 17 | scored | bf16 | ade43cd | 1180416 | 46.3 / 55.1 / 58.0 | 3 | 7734 | 1.44 | 12.90 | 42297 | 32.53 | 267684 | 1 | 0 |
| SGD | Gated blend | 29 | scored | bf16 | 10bfc70 | 1180416 | 45.3 / 54.8 / 57.3 | 3 | 7734 | 1.46 | 12.90 | 42297 | 32.53 | 267684 | 1 | 2 |
| SGD | Gated blend | 43 | scored | bf16 | 10bfc70 | 1180416 | 46.6 / 55.1 / 59.1 | 3 | 7734 | 1.62 | 12.80 | 42297 | 32.53 | 267684 | 0 | 0 |
| SGD | Fixed blend | 17 | scored | bf16 | ade43cd | 0 | 44.8 / 53.3 / 57.1 | 3 | 7734 | 1.32 | 12.80 | 42297 | 32.53 | 267684 | 8 | 1 |
| SGD | Fixed blend | 29 | scored | bf16 | 10bfc70 | 0 | 44.9 / 53.9 / 56.8 | 3 | 7734 | 1.47 | 12.90 | 42297 | 32.53 | 267684 | 0 | 0 |
| SGD | Fixed blend | 43 | scored | bf16 | 10bfc70 | 0 | 45.0 / 54.2 / 57.5 | 3 | 7734 | 1.66 | 12.80 | 42297 | 32.53 | 267684 | 4 | 0 |
| Series | R | 17 | scored | bf16 | 7235330 | 0 | 33.4 / 41.8 / 42.6 | 3 | 4689 | 0.54 | 7.90 | – | – | – | – | – |
| Series | R | 29 | scored | bf16 | 7235330 | 0 | 37.6 / 45.2 / 46.6 | 3 | 4689 | 0.41 | 7.90 | – | – | – | – | – |
| Series | R | 43 | scored | fp32 | 7235330 | 0 | 36.0 / 44.5 / 47.2 | 3 | 4689 | 1.51 | 9.60 | – | – | – | – | – |
| Series | C | 17 | scored | bf16 | 7235330 | 0 | 21.2 / 26.4 / 30.6 | 3 | 4689 | 0.53 | 7.90 | – | – | – | – | – |
| Series | C | 29 | scored | bf16 | 7235330 | 0 | 21.6 / 29.0 / 32.6 | 3 | 4689 | 0.54 | 7.90 | – | – | – | – | – |
| Series | C | 43 | scored | fp32 | 7235330 | 0 | 18.9 / 25.8 / 28.3 | 3 | 4689 | 1.66 | 9.60 | – | – | – | – | – |
| Series | RMT-1 | 17 | scored | bf16 | ade43cd | 0 | 21.9 / 28.7 / 33.1 | 3 | 4689 | 0.37 | 8.10 | – | – | – | – | – |
| Series | RMT-1 | 29 | scored | bf16 | 10bfc70 | 0 | 20.8 / 29.0 / 35.9 | 3 | 4689 | 0.37 | 8.10 | – | – | – | – | – |
| Series | RMT-1 | 43 | scored | fp32 | 10bfc70 | 0 | 20.4 / 28.3 / 33.2 | 3 | 4689 | 0.51 | 10.00 | – | – | – | – | – |
| Series | Gated blend | 17 | scored | bf16 | ade43cd | 1180416 | 36.5 / 46.4 / 45.0 | 2 | 4689 | 0.38 | 7.90 | – | – | – | – | – |
| Series | Gated blend | 29 | scored | bf16 | 10bfc70 | 1180416 | 43.5 / 44.1 / 51.5 | 3 | 4689 | 0.37 | 7.90 | – | – | – | – | – |
| Series | Gated blend | 43 | scored | fp32 | 10bfc70 | 1180416 | 37.0 / 45.4 / 45.9 | 3 | 4689 | 0.49 | 9.60 | – | – | – | – | – |
| Series | Fixed blend | 17 | scored | bf16 | ade43cd | 0 | 33.4 / 36.9 / 44.7 | 3 | 4689 | 0.35 | 7.90 | – | – | – | – | – |
| Series | Fixed blend | 29 | scored | bf16 | 10bfc70 | 0 | 32.7 / 42.9 / 46.0 | 3 | 4689 | 0.40 | 7.90 | – | – | – | – | – |
| Series | Fixed blend | 43 | scored | fp32 | 10bfc70 | 0 | 31.6 / 38.2 / 39.9 | 3 | 4689 | 0.43 | 9.60 | – | – | – | – | – |

Files: [scores.csv](scores.csv) and [differences.csv](differences.csv) hold every number, also by user turn, by age, by answer and by load. [curves.csv](curves.csv) has the development scores by epoch. [predictions_multiwoz24.jsonl.xz](predictions_multiwoz24.jsonl.xz), [predictions_sgd.jsonl.xz](predictions_sgd.jsonl.xz), [predictions_series.jsonl.xz](predictions_series.jsonl.xz) hold the answers of every run with the IDs of the release. In the Series file, answers are token ids.
