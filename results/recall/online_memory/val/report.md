# Online state tracking with one vector: development sets

Built by `python -m recall.online_report --split val` from saved predictions. 30 of 30 runs are scored. [DESIGN.md](../DESIGN.md) has the task, the arms and the predictions.

Both benchmarks are used as one-vector streaming adaptations: the model never sees the history again, so the scores cannot be compared with published ones. All numbers are percentages or percentage points. The first line of a cell is the mean over seeds with its 95% interval over whole dialogues (Series: documents within each load), the second line has the seeds 17 / 29 / 43. The intervals do not include the variation between seeds.

## Joint goal accuracy

MultiWOZ 2.4: share of all user turns with all 30 fields right. SGD: official score over all user frames (`#ALL_SERVICES`).

|  | MultiWOZ 2.4: JGA | MultiWOZ 2.4: R minus this arm | SGD: JGA | SGD: R minus this arm |
|---|---|---|---|---|
| **Residual Coconut (R)** | 36.9 [35.4, 38.5]<br>37.2 / 37.5 / 36.0 | – | 57.2 [56.2, 58.3]<br>55.4 / 58.3 / 57.9 | – |
| Coconut (C) | 33.9 [32.6, 35.3]<br>34.9 / 34.6 / 32.3 | +3.0 [2.2, 3.7]<br>+2.3 / +2.9 / +3.7 | 53.6 [52.6, 54.6]<br>54.0 / 53.8 / 53.0 | +3.6 [3.2, 4.1]<br>+1.4 / +4.5 / +5.0 |
| Online RMT-1 | 33.4 [32.0, 34.8]<br>33.6 / 34.0 / 32.6 | +3.5 [2.7, 4.3]<br>+3.6 / +3.5 / +3.4 | 52.6 [51.6, 53.7]<br>52.3 / 53.0 / 52.6 | +4.6 [4.1, 5.1]<br>+3.1 / +5.4 / +5.3 |
| Gated blend | 37.2 [35.7, 38.8]<br>37.1 / 37.3 / 37.3 | -0.3 [-1.0, 0.4]<br>+0.1 / +0.1 / -1.3 | 58.2 [57.1, 59.2]<br>58.0 / 57.3 / 59.1 | -0.9 [-1.3, -0.5]<br>-2.6 / +1.0 / -1.2 |
| Fixed blend | 35.5 [34.0, 37.0]<br>35.8 / 34.8 / 35.9 | +1.4 [0.7, 2.1]<br>+1.4 / +2.7 / +0.1 | 57.1 [56.0, 58.2]<br>57.1 / 56.8 / 57.5 | +0.1 [-0.3, 0.5]<br>-1.7 / +1.6 / +0.5 |

Decision rule of the brief: a consistent advantage needs a gain at every seed and an interval above zero on both benchmarks.

| R against | MultiWOZ 2.4 | SGD | result |
|---|---|---|---|
| Coconut (C) | ahead at every seed, interval above zero | ahead at every seed, interval above zero | consistent advantage of R |
| Online RMT-1 | ahead at every seed, interval above zero | ahead at every seed, interval above zero | consistent advantage of R |
| Gated blend | no consistent difference | no consistent difference | no consistent advantage across the benchmarks |
| Fixed blend | ahead at every seed, interval above zero | no consistent difference | no consistent advantage across the benchmarks |

## Dialogue breakdown

Qualifying: the turn keeps a filled field, fills one that never had a value, and changes nothing else. Kept, new and changed fields are averaged within a turn or frame first. Filled and empty fields are those with and without a value in the reference. The score of the filled fields on SGD is the official average goal accuracy, and slot accuracy counts all 30 fields of a MultiWOZ turn.

| benchmark | subset | score | units | dialogues | R | C | RMT-1 | Gated blend | Fixed blend |
|---|---|---|---|---|---|---|---|---|---|
| MultiWOZ 2.4 | all user turns | JGA | 7,374 | 1,000 | 36.9 [35.4, 38.5]<br>37.2 / 37.5 / 36.0 | 33.9 [32.6, 35.3]<br>34.9 / 34.6 / 32.3 | 33.4 [32.0, 34.8]<br>33.6 / 34.0 / 32.6 | 37.2 [35.7, 38.8]<br>37.1 / 37.3 / 37.3 | 35.5 [34.0, 37.0]<br>35.8 / 34.8 / 35.9 |
| MultiWOZ 2.4 | all user turns | filled fields | 7,275 | 1,000 | 81.6 [80.8, 82.4]<br>82.2 / 81.9 / 80.7 | 78.8 [78.1, 79.6]<br>80.8 / 79.1 / 76.6 | 78.9 [78.1, 79.7]<br>78.9 / 79.5 / 78.5 | 82.2 [81.4, 82.9]<br>82.5 / 82.3 / 81.6 | 80.3 [79.6, 81.1]<br>80.8 / 79.3 / 80.9 |
| MultiWOZ 2.4 | all user turns | empty fields | 7,374 | 1,000 | 99.1 [99.0, 99.2]<br>99.0 / 99.1 / 99.2 | 98.7 [98.7, 98.8]<br>98.3 / 98.8 / 99.2 | 98.5 [98.4, 98.7]<br>98.6 / 98.4 / 98.6 | 99.1 [99.0, 99.2]<br>99.1 / 99.2 / 99.1 | 99.0 [98.9, 99.1]<br>99.0 / 99.1 / 99.0 |
| MultiWOZ 2.4 | all user turns | slot accuracy | 7,374 | 1,000 | 95.2 [95.0, 95.4]<br>95.2 / 95.2 / 95.1 | 94.2 [94.0, 94.5]<br>94.3 / 94.3 / 94.1 | 94.1 [93.8, 94.3]<br>94.1 / 94.1 / 94.1 | 95.4 [95.2, 95.6]<br>95.5 / 95.4 / 95.2 | 94.8 [94.6, 95.1]<br>94.9 / 94.7 / 94.9 |
| MultiWOZ 2.4 | qualifying | JGA | 3,562 | 989 | 30.7 [29.0, 32.5]<br>31.4 / 31.4 / 29.4 | 28.0 [26.4, 29.7]<br>29.4 / 29.4 / 25.3 | 27.2 [25.6, 28.9]<br>27.4 / 28.4 / 25.9 | 31.0 [29.2, 32.8]<br>31.2 / 30.7 / 31.0 | 29.0 [27.3, 30.7]<br>29.3 / 28.0 / 29.8 |
| MultiWOZ 2.4 | qualifying | kept fields | 3,562 | 989 | 84.2 [83.3, 85.1]<br>84.8 / 84.4 / 83.5 | 81.4 [80.4, 82.3]<br>83.1 / 81.7 / 79.4 | 81.6 [80.7, 82.5]<br>81.8 / 82.0 / 80.9 | 84.2 [83.3, 85.1]<br>84.5 / 84.2 / 83.8 | 83.2 [82.3, 84.1]<br>83.1 / 83.0 / 83.5 |
| MultiWOZ 2.4 | qualifying | new fields | 3,562 | 989 | 70.6 [69.5, 71.8]<br>72.0 / 70.9 / 68.9 | 71.3 [70.2, 72.4]<br>74.3 / 72.6 / 67.1 | 71.3 [70.1, 72.4]<br>70.9 / 72.7 / 70.2 | 73.0 [72.0, 74.1]<br>73.5 / 72.8 / 72.8 | 69.6 [68.4, 70.7]<br>71.0 / 66.2 / 71.6 |
| MultiWOZ 2.4 | a value changes | changed fields | 456 | 351 | 63.0 [59.2, 66.9]<br>62.6 / 63.3 / 63.1 | 67.9 [64.1, 71.8]<br>67.7 / 69.0 / 67.0 | 65.4 [61.7, 69.2]<br>63.0 / 65.5 / 67.5 | 69.1 [65.3, 72.9]<br>69.6 / 68.4 / 69.2 | 66.0 [62.1, 69.9]<br>66.7 / 66.4 / 64.9 |
| SGD | all user frames | JGA | 26,077 | 2,482 | 57.2 [56.2, 58.3]<br>55.4 / 58.3 / 57.9 | 53.6 [52.6, 54.6]<br>54.0 / 53.8 / 53.0 | 52.6 [51.6, 53.7]<br>52.3 / 53.0 / 52.6 | 58.2 [57.1, 59.2]<br>58.0 / 57.3 / 59.1 | 57.1 [56.0, 58.2]<br>57.1 / 56.8 / 57.5 |
| SGD | seen services | JGA | 14,740 | 1,922 | 72.8 [71.8, 73.9]<br>71.1 / 73.5 / 73.7 | 70.2 [69.2, 71.2]<br>70.6 / 70.0 / 70.0 | 69.5 [68.5, 70.5]<br>69.4 / 70.0 / 69.0 | 75.6 [74.6, 76.5]<br>75.2 / 76.0 / 75.4 | 74.2 [73.2, 75.2]<br>74.2 / 74.1 / 74.4 |
| SGD | unseen services | JGA | 11,337 | 1,673 | 37.0 [35.6, 38.4]<br>35.0 / 38.6 / 37.4 | 32.0 [30.8, 33.3]<br>32.6 / 32.7 / 30.9 | 30.7 [29.5, 32.0]<br>30.1 / 30.8 / 31.3 | 35.5 [34.2, 36.9]<br>35.7 / 33.0 / 37.9 | 34.9 [33.5, 36.2]<br>34.8 / 34.3 / 35.5 |
| SGD | all user frames | filled fields | 24,285 | 2,472 | 82.5 [81.7, 83.1]<br>81.1 / 84.2 / 82.0 | 80.7 [80.0, 81.4]<br>80.6 / 81.1 / 80.4 | 80.3 [79.6, 81.0]<br>80.1 / 81.1 / 79.8 | 83.1 [82.3, 83.7]<br>82.2 / 83.1 / 83.8 | 82.5 [81.7, 83.2]<br>82.2 / 82.5 / 82.7 |
| SGD | all user frames | empty fields | 20,150 | 2,476 | 93.4 [93.0, 93.9]<br>92.7 / 92.9 / 94.7 | 92.4 [92.0, 92.9]<br>92.8 / 91.9 / 92.6 | 92.6 [92.1, 93.0]<br>92.4 / 91.7 / 93.6 | 93.5 [93.1, 93.9]<br>94.1 / 93.2 / 93.3 | 93.5 [93.1, 93.8]<br>93.5 / 93.5 / 93.4 |
| SGD | qualifying | JGA | 7,764 | 2,367 | 47.1 [45.8, 48.5]<br>45.3 / 48.2 / 48.0 | 43.5 [42.2, 44.8]<br>44.3 / 44.1 / 42.2 | 42.6 [41.3, 43.9]<br>42.7 / 42.8 / 42.3 | 48.4 [47.0, 49.8]<br>47.7 / 47.4 / 50.1 | 47.7 [46.4, 49.1]<br>48.2 / 46.9 / 48.2 |
| SGD | qualifying | kept fields | 7,764 | 2,367 | 80.4 [79.4, 81.3]<br>78.6 / 82.6 / 79.8 | 77.3 [76.3, 78.2]<br>77.4 / 77.8 / 76.7 | 76.8 [75.8, 77.7]<br>76.4 / 77.3 / 76.7 | 80.1 [79.2, 81.0]<br>79.4 / 79.7 / 81.4 | 79.5 [78.5, 80.5]<br>79.0 / 79.6 / 79.9 |
| SGD | qualifying | new fields | 7,764 | 2,367 | 81.8 [81.1, 82.5]<br>80.7 / 83.1 / 81.6 | 83.3 [82.7, 84.0]<br>83.5 / 83.5 / 83.0 | 83.3 [82.6, 84.0]<br>83.7 / 84.0 / 82.2 | 84.2 [83.5, 84.9]<br>82.7 / 85.3 / 84.6 | 84.7 [84.0, 85.4]<br>85.5 / 83.7 / 85.0 |
| SGD | a value changes | changed fields | 1,266 | 953 | 81.5 [80.0, 83.0]<br>79.5 / 83.2 / 81.7 | 85.2 [83.8, 86.6]<br>85.0 / 85.2 / 85.4 | 85.4 [84.0, 86.7]<br>84.1 / 87.1 / 85.1 | 86.4 [85.0, 87.7]<br>85.4 / 87.4 / 86.3 | 84.3 [82.8, 85.7]<br>85.5 / 84.9 / 82.5 |

| benchmark | subset | score | units | dialogues | R − C | R − RMT-1 | R − Gated blend | R − Fixed blend |
|---|---|---|---|---|---|---|---|---|
| MultiWOZ 2.4 | all user turns | JGA | 7,374 | 1,000 | +3.0 [2.2, 3.7]<br>+2.3 / +2.9 / +3.7 | +3.5 [2.7, 4.3]<br>+3.6 / +3.5 / +3.4 | -0.3 [-1.0, 0.4]<br>+0.1 / +0.1 / -1.3 | +1.4 [0.7, 2.1]<br>+1.4 / +2.7 / +0.1 |
| MultiWOZ 2.4 | all user turns | filled fields | 7,275 | 1,000 | +2.8 [2.4, 3.2]<br>+1.4 / +2.8 / +4.1 | +2.7 [2.3, 3.1]<br>+3.3 / +2.4 / +2.3 | -0.5 [-0.9, -0.2]<br>-0.3 / -0.4 / -0.9 | +1.3 [0.9, 1.6]<br>+1.3 / +2.6 / -0.1 |
| MultiWOZ 2.4 | all user turns | empty fields | 7,374 | 1,000 | +0.3 [0.3, 0.4]<br>+0.7 / +0.3 / +0.0 | +0.5 [0.5, 0.6]<br>+0.4 / +0.6 / +0.6 | -0.0 [-0.1, 0.0]<br>-0.1 / -0.1 / +0.1 | +0.1 [0.0, 0.1]<br>-0.0 / -0.0 / +0.2 |
| MultiWOZ 2.4 | all user turns | slot accuracy | 7,374 | 1,000 | +0.9 [0.8, 1.0]<br>+0.9 / +0.9 / +1.0 | +1.1 [1.0, 1.2]<br>+1.1 / +1.1 / +1.1 | -0.2 [-0.3, -0.1]<br>-0.3 / -0.2 / -0.1 | +0.3 [0.3, 0.4]<br>+0.3 / +0.5 / +0.2 |
| MultiWOZ 2.4 | qualifying | JGA | 3,562 | 989 | +2.7 [1.8, 3.6]<br>+2.0 / +2.0 / +4.1 | +3.5 [2.5, 4.5]<br>+4.0 / +3.1 / +3.5 | -0.2 [-1.2, 0.7]<br>+0.1 / +0.7 / -1.6 | +1.7 [0.8, 2.6]<br>+2.1 / +3.5 / -0.4 |
| MultiWOZ 2.4 | qualifying | kept fields | 3,562 | 989 | +2.8 [2.3, 3.4]<br>+1.6 / +2.8 / +4.1 | +2.6 [2.1, 3.2]<br>+3.0 / +2.4 / +2.5 | +0.1 [-0.3, 0.5]<br>+0.3 / +0.2 / -0.3 | +1.0 [0.6, 1.4]<br>+1.7 / +1.4 / -0.1 |
| MultiWOZ 2.4 | qualifying | new fields | 3,562 | 989 | -0.7 [-1.6, 0.2]<br>-2.2 / -1.7 / +1.8 | -0.6 [-1.5, 0.2]<br>+1.1 / -1.8 / -1.3 | -2.4 [-3.1, -1.7]<br>-1.5 / -1.9 / -3.8 | +1.0 [0.3, 1.8]<br>+1.0 / +4.8 / -2.7 |
| MultiWOZ 2.4 | a value changes | changed fields | 456 | 351 | -4.9 [-7.4, -2.4]<br>-5.0 / -5.7 / -3.9 | -2.4 [-5.2, 0.4]<br>-0.3 / -2.3 / -4.5 | -6.1 [-8.4, -3.8]<br>-7.0 / -5.1 / -6.1 | -3.0 [-5.4, -0.6]<br>-4.0 / -3.1 / -1.8 |
| SGD | all user frames | JGA | 26,077 | 2,482 | +3.6 [3.2, 4.1]<br>+1.4 / +4.5 / +5.0 | +4.6 [4.1, 5.1]<br>+3.1 / +5.4 / +5.3 | -0.9 [-1.3, -0.5]<br>-2.6 / +1.0 / -1.2 | +0.1 [-0.3, 0.5]<br>-1.7 / +1.6 / +0.5 |
| SGD | seen services | JGA | 14,740 | 1,922 | +2.6 [1.9, 3.3]<br>+0.6 / +3.5 / +3.7 | +3.3 [2.6, 4.0]<br>+1.7 / +3.5 / +4.7 | -2.8 [-3.3, -2.2]<br>-4.1 / -2.5 / -1.7 | -1.4 [-2.0, -0.8]<br>-3.1 / -0.5 / -0.6 |
| SGD | unseen services | JGA | 11,337 | 1,673 | +4.9 [4.3, 5.6]<br>+2.4 / +5.9 / +6.5 | +6.2 [5.6, 6.9]<br>+4.9 / +7.8 / +6.1 | +1.5 [0.9, 2.0]<br>-0.7 / +5.5 / -0.5 | +2.1 [1.6, 2.7]<br>+0.2 / +4.3 / +1.9 |
| SGD | all user frames | filled fields | 24,285 | 2,472 | +1.7 [1.5, 2.0]<br>+0.5 / +3.1 / +1.6 | +2.1 [1.9, 2.4]<br>+1.0 / +3.2 / +2.2 | -0.6 [-0.8, -0.4]<br>-1.1 / +1.1 / -1.8 | -0.0 [-0.2, 0.2]<br>-1.1 / +1.7 / -0.7 |
| SGD | all user frames | empty fields | 20,150 | 2,476 | +1.0 [0.7, 1.3]<br>-0.1 / +1.0 / +2.1 | +0.9 [0.6, 1.2]<br>+0.3 / +1.2 / +1.1 | -0.1 [-0.3, 0.2]<br>-1.4 / -0.3 / +1.4 | -0.0 [-0.3, 0.2]<br>-0.8 / -0.6 / +1.3 |
| SGD | qualifying | JGA | 7,764 | 2,367 | +3.6 [3.0, 4.3]<br>+1.0 / +4.1 / +5.8 | +4.6 [3.9, 5.2]<br>+2.6 / +5.4 / +5.7 | -1.2 [-1.8, -0.6]<br>-2.4 / +0.8 / -2.1 | -0.6 [-1.2, -0.0]<br>-2.9 / +1.3 / -0.2 |
| SGD | qualifying | kept fields | 7,764 | 2,367 | +3.1 [2.7, 3.5]<br>+1.2 / +4.8 / +3.2 | +3.6 [3.2, 4.0]<br>+2.2 / +5.4 / +3.2 | +0.2 [-0.1, 0.6]<br>-0.7 / +2.9 / -1.5 | +0.8 [0.5, 1.2]<br>-0.4 / +3.0 / -0.1 |
| SGD | qualifying | new fields | 7,764 | 2,367 | -1.5 [-2.0, -1.1]<br>-2.8 / -0.4 / -1.5 | -1.5 [-2.0, -1.1]<br>-3.0 / -0.9 / -0.6 | -2.4 [-2.8, -2.0]<br>-2.0 / -2.2 / -3.0 | -2.9 [-3.3, -2.5]<br>-4.9 / -0.5 / -3.4 |
| SGD | a value changes | changed fields | 1,266 | 953 | -3.7 [-4.9, -2.5]<br>-5.5 / -1.9 / -3.7 | -3.9 [-5.0, -2.8]<br>-4.6 / -3.9 / -3.3 | -4.9 [-6.0, -3.8]<br>-5.9 / -4.2 / -4.5 | -2.8 [-3.8, -1.7]<br>-6.0 / -1.7 / -0.7 |

What a filled field got as an answer, in percent of all such fields. This table was added after the validation results of seed 17. An answer counts as right here if it is one of the accepted spellings, up to case and spaces, so there is no partial credit. An earlier value is one that the field had before in the same dialogue. The intervals are in the CSV files.

| benchmark | fields | answer | R | C | RMT-1 | Gated blend | Fixed blend |
|---|---|---|---|---|---|---|---|
| MultiWOZ 2.4 | kept, 34,070 | the right value | 79.4 | 74.5 | 74.7 | 79.9 | 77.5 |
| MultiWOZ 2.4 | kept, 34,070 | an earlier value | 0.7 | 0.6 | 0.7 | 0.6 | 0.6 |
| MultiWOZ 2.4 | kept, 34,070 | nothing | 10.5 | 11.8 | 10.4 | 9.9 | 11.6 |
| MultiWOZ 2.4 | kept, 34,070 | something else | 9.3 | 13.1 | 14.3 | 9.7 | 10.3 |
| MultiWOZ 2.4 | new, 8,234 | the right value | 76.1 | 76.5 | 76.3 | 78.2 | 75.5 |
| MultiWOZ 2.4 | new, 8,234 | nothing | 15.7 | 14.9 | 14.2 | 13.9 | 16.9 |
| MultiWOZ 2.4 | new, 8,234 | something else | 8.2 | 8.6 | 9.5 | 7.9 | 7.6 |
| MultiWOZ 2.4 | changed, 482 | the right value | 62.2 | 67.2 | 64.9 | 68.3 | 65.1 |
| MultiWOZ 2.4 | changed, 482 | an earlier value | 22.1 | 18.3 | 19.8 | 17.6 | 19.6 |
| MultiWOZ 2.4 | changed, 482 | nothing | 4.1 | 2.9 | 3.3 | 3.0 | 3.6 |
| MultiWOZ 2.4 | changed, 482 | something else | 11.6 | 11.7 | 12.0 | 11.1 | 11.8 |
| SGD | kept, 64,934 | the right value | 75.2 | 71.3 | 70.8 | 76.0 | 74.7 |
| SGD | kept, 64,934 | an earlier value | 0.5 | 0.3 | 0.3 | 0.4 | 0.3 |
| SGD | kept, 64,934 | nothing | 8.5 | 8.8 | 9.3 | 8.2 | 9.0 |
| SGD | kept, 64,934 | something else | 15.7 | 19.6 | 19.5 | 15.4 | 16.0 |
| SGD | new, 18,204 | the right value | 78.0 | 78.1 | 77.9 | 80.0 | 80.1 |
| SGD | new, 18,204 | nothing | 9.8 | 9.2 | 8.8 | 8.9 | 7.9 |
| SGD | new, 18,204 | something else | 12.2 | 12.7 | 13.3 | 11.2 | 12.0 |
| SGD | changed, 1,452 | the right value | 70.6 | 75.6 | 76.3 | 78.2 | 75.3 |
| SGD | changed, 1,452 | an earlier value | 11.5 | 6.7 | 6.3 | 6.0 | 7.1 |
| SGD | changed, 1,452 | nothing | 3.8 | 4.1 | 4.2 | 4.0 | 4.4 |
| SGD | changed, 1,452 | something else | 14.1 | 13.6 | 13.2 | 11.7 | 13.2 |

![Filled fields by the age of their value, and the lead of R in joint goal accuracy by user turn](figure.png)

## Runs

| benchmark | arm | seed | status | precision | commit | added parameters | validation score by epoch | chosen epoch | updates | hours | peak memory, GB | writes | writer tokens per later write | questions | truncated answers | malformed answers |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MultiWOZ 2.4 | R | 17 | scored | bf16 | ade43cd | 0 | 19.5 / 34.0 / 37.2 | 3 | 2664 | 0.64 | 13.30 | 7374 | 41.59 | 221220 | 0 | 0 |
| MultiWOZ 2.4 | R | 29 | scored | bf16 | 10bfc70 | 0 | 23.6 / 34.4 / 37.5 | 3 | 2664 | 0.63 | 13.30 | 7374 | 41.59 | 221220 | 0 | 0 |
| MultiWOZ 2.4 | R | 43 | scored | bf16 | 10bfc70 | 0 | 18.8 / 35.4 / 36.0 | 3 | 2664 | 0.63 | 13.30 | 7374 | 41.59 | 221220 | 1 | 0 |
| MultiWOZ 2.4 | C | 17 | scored | bf16 | ade43cd | 0 | 18.4 / 31.3 / 34.9 | 3 | 2664 | 0.62 | 13.40 | 7374 | 41.59 | 221220 | 0 | 0 |
| MultiWOZ 2.4 | C | 29 | scored | bf16 | 10bfc70 | 0 | 17.8 / 31.7 / 34.6 | 3 | 2664 | 0.65 | 13.40 | 7374 | 41.59 | 221220 | 3 | 0 |
| MultiWOZ 2.4 | C | 43 | scored | bf16 | 10bfc70 | 0 | 17.6 / 27.4 / 32.3 | 3 | 2664 | 0.59 | 13.40 | 7374 | 41.59 | 221220 | 1 | 0 |
| MultiWOZ 2.4 | RMT-1 | 17 | scored | bf16 | ade43cd | 0 | 16.4 / 22.0 / 33.6 | 3 | 2664 | 0.63 | 13.50 | 7374 | 42.59 | 221220 | 2 | 0 |
| MultiWOZ 2.4 | RMT-1 | 29 | scored | bf16 | 10bfc70 | 0 | 15.9 / 21.1 / 34.0 | 3 | 2664 | 0.65 | 13.50 | 7374 | 42.59 | 221220 | 4 | 0 |
| MultiWOZ 2.4 | RMT-1 | 43 | scored | bf16 | 10bfc70 | 0 | 15.9 / 22.7 / 32.6 | 3 | 2664 | 0.63 | 13.50 | 7374 | 42.59 | 221220 | 1 | 0 |
| MultiWOZ 2.4 | Gated blend | 17 | scored | bf16 | ade43cd | 1180416 | 19.4 / 35.5 / 37.1 | 3 | 2664 | 0.59 | 13.40 | 7374 | 41.59 | 221220 | 0 | 0 |
| MultiWOZ 2.4 | Gated blend | 29 | scored | bf16 | 10bfc70 | 1180416 | 19.8 / 33.8 / 37.3 | 3 | 2664 | 0.58 | 13.40 | 7374 | 41.59 | 221220 | 0 | 0 |
| MultiWOZ 2.4 | Gated blend | 43 | scored | bf16 | 10bfc70 | 1180416 | 17.4 / 34.8 / 37.3 | 3 | 2664 | 0.63 | 13.40 | 7374 | 41.59 | 221220 | 0 | 0 |
| MultiWOZ 2.4 | Fixed blend | 17 | scored | bf16 | ade43cd | 0 | 18.9 / 34.2 / 35.8 | 3 | 2664 | 0.56 | 13.40 | 7374 | 41.59 | 221220 | 0 | 0 |
| MultiWOZ 2.4 | Fixed blend | 29 | scored | bf16 | 10bfc70 | 0 | 18.7 / 32.5 / 34.8 | 3 | 2664 | 0.58 | 13.40 | 7374 | 41.59 | 221220 | 0 | 0 |
| MultiWOZ 2.4 | Fixed blend | 43 | scored | bf16 | 10bfc70 | 0 | 16.5 / 33.8 / 35.9 | 3 | 2664 | 0.60 | 13.40 | 7374 | 41.59 | 221220 | 1 | 0 |
| SGD | R | 17 | scored | bf16 | ade43cd | 0 | 44.8 / 54.1 / 55.4 | 3 | 7734 | 1.38 | 12.80 | 24363 | 30.89 | 151724 | 0 | 0 |
| SGD | R | 29 | scored | bf16 | 10bfc70 | 0 | 44.9 / 54.5 / 58.3 | 3 | 7734 | 1.37 | 12.90 | 24363 | 30.89 | 151724 | 0 | 3 |
| SGD | R | 43 | scored | bf16 | 10bfc70 | 0 | 45.4 / 54.7 / 57.9 | 3 | 7734 | 1.42 | 12.70 | 24363 | 30.89 | 151724 | 0 | 7 |
| SGD | C | 17 | scored | bf16 | ade43cd | 0 | 42.1 / 50.0 / 54.0 | 3 | 7734 | 1.54 | 12.80 | 24363 | 30.89 | 151724 | 2 | 0 |
| SGD | C | 29 | scored | bf16 | 10bfc70 | 0 | 40.0 / 48.8 / 53.8 | 3 | 7734 | 1.53 | 12.90 | 24363 | 30.89 | 151724 | 2 | 0 |
| SGD | C | 43 | scored | bf16 | 10bfc70 | 0 | 42.0 / 48.6 / 53.0 | 3 | 7734 | 1.42 | 12.80 | 24363 | 30.89 | 151724 | 2 | 11 |
| SGD | RMT-1 | 17 | scored | bf16 | ade43cd | 0 | 40.1 / 46.8 / 52.3 | 3 | 7734 | 1.42 | 13.00 | 24363 | 31.89 | 151724 | 1 | 3 |
| SGD | RMT-1 | 29 | scored | bf16 | 10bfc70 | 0 | 40.6 / 47.9 / 53.0 | 3 | 7734 | 1.41 | 13.00 | 24363 | 31.89 | 151724 | 13 | 0 |
| SGD | RMT-1 | 43 | scored | bf16 | 10bfc70 | 0 | 40.2 / 47.5 / 52.6 | 3 | 7734 | 1.43 | 12.90 | 24363 | 31.89 | 151724 | 10 | 0 |
| SGD | Gated blend | 17 | scored | bf16 | ade43cd | 1180416 | 46.3 / 55.1 / 58.0 | 3 | 7734 | 1.44 | 12.90 | 24363 | 30.89 | 151724 | 0 | 0 |
| SGD | Gated blend | 29 | scored | bf16 | 10bfc70 | 1180416 | 45.3 / 54.8 / 57.3 | 3 | 7734 | 1.46 | 12.90 | 24363 | 30.89 | 151724 | 0 | 8 |
| SGD | Gated blend | 43 | scored | bf16 | 10bfc70 | 1180416 | 46.6 / 55.1 / 59.1 | 3 | 7734 | 1.62 | 12.80 | 24363 | 30.89 | 151724 | 0 | 0 |
| SGD | Fixed blend | 17 | scored | bf16 | ade43cd | 0 | 44.8 / 53.3 / 57.1 | 3 | 7734 | 1.32 | 12.80 | 24363 | 30.89 | 151724 | 0 | 1 |
| SGD | Fixed blend | 29 | scored | bf16 | 10bfc70 | 0 | 44.9 / 53.9 / 56.8 | 3 | 7734 | 1.47 | 12.90 | 24363 | 30.89 | 151724 | 2 | 0 |
| SGD | Fixed blend | 43 | scored | bf16 | 10bfc70 | 0 | 45.0 / 54.2 / 57.5 | 3 | 7734 | 1.66 | 12.80 | 24363 | 30.89 | 151724 | 2 | 0 |

Files: [scores.csv](scores.csv) and [differences.csv](differences.csv) hold every number, also by user turn, by age, by answer and by load. [curves.csv](curves.csv) has the development scores by epoch. [predictions_multiwoz24.jsonl.xz](predictions_multiwoz24.jsonl.xz), [predictions_sgd.jsonl.xz](predictions_sgd.jsonl.xz) hold the answers of every run with the IDs of the release.
