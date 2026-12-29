# Several facts changed in a row: test set

10 of 10 planned runs are scored, on 6,000 documents. Built by `python -m recall.analyze --study series --split test` from saved predictions. Intervals are 95% bootstrap intervals over documents within each load. They do not include the spread between seeds, which is listed separately.

![figure](figure.png)

## Rates by the number of changes

Always 6 slots, so five transitions. Every change hits a fact of its own at a transition of its own, and with five changes no transition is quiet. Mean over the loads 6, 8, 16. Kept: a fact that never changes is right. Changed: one changed fact has its new value. These two facts and this change are the same in every row. Old value: the changed fact is answered as before. All facts: the share of the whole document that is right.

| access | arm | seeds | changes | kept | changed | old value | both right | all facts | both right, per seed | both right with the memory of another document |
|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 0, not trained | 57.2 [56.5, 57.8] | – | – | – | 57.5 [57.2, 57.7] | – | – |
| state | C | 3 | 1 | 53.7 [53.0, 54.4] | 61.9 [61.2, 62.6] | 14.8 [14.3, 15.3] | 35.9 [35.3, 36.6] | 55.1 [54.9, 55.4] | 35.4 / 39.0 / 33.4 | – |
| state | C | 3 | 2 | 50.1 [49.4, 50.8] | 61.4 [60.7, 62.1] | 12.9 [12.4, 13.4] | 33.1 [32.4, 33.7] | 53.3 [53.0, 53.5] | 32.8 / 35.3 / 31.2 | – |
| state | C | 3 | 3 | 45.7 [45.0, 46.4] | 60.2 [59.6, 61.0] | 11.1 [10.6, 11.6] | 29.0 [28.4, 29.7] | 51.3 [51.0, 51.6] | 28.6 / 30.5 / 28.1 | – |
| state | C | 3 | 5 | 36.2 [35.5, 36.9] | 56.3 [55.6, 57.1] | 8.4 [8.0, 8.8] | 21.3 [20.7, 21.8] | 49.3 [49.0, 49.6] | 21.0 / 21.8 / 20.9 | 0.01 |
| state | R | 3 | 0, not trained | 73.8 [73.2, 74.4] | – | – | – | 73.9 [73.6, 74.1] | – | – |
| state | R | 3 | 1 | 71.4 [70.8, 72.0] | 66.4 [65.7, 67.0] | 17.3 [16.7, 17.8] | 50.9 [50.3, 51.5] | 70.9 [70.7, 71.1] | 47.0 / 53.3 / 52.4 | – |
| state | R | 3 | 2 | 68.5 [67.9, 69.1] | 65.9 [65.3, 66.6] | 16.2 [15.7, 16.7] | 48.5 [47.8, 49.1] | 67.9 [67.6, 68.1] | 45.3 / 50.1 / 50.0 | – |
| state | R | 3 | 3 | 64.6 [63.9, 65.2] | 65.4 [64.7, 66.0] | 15.1 [14.6, 15.6] | 45.2 [44.5, 45.8] | 65.1 [64.8, 65.4] | 42.5 / 46.7 / 46.4 | – |
| state | R | 3 | 5 | 55.9 [55.2, 56.6] | 62.9 [62.2, 63.5] | 13.3 [12.8, 13.9] | 37.1 [36.4, 37.7] | 60.4 [60.1, 60.8] | 36.0 / 37.9 / 37.4 | 0.01 |
| state | StepDecay | 3 | 0, not trained | 62.9 [62.2, 63.5] | – | – | – | 63.9 [63.7, 64.2] | – | – |
| state | StepDecay | 3 | 1 | 60.2 [59.6, 60.9] | 65.3 [64.6, 65.9] | 14.5 [14.0, 15.0] | 42.7 [42.0, 43.4] | 61.3 [61.0, 61.5] | 41.6 / 42.8 / 43.7 | – |
| state | StepDecay | 3 | 2 | 56.8 [56.1, 57.4] | 64.3 [63.6, 65.0] | 13.4 [12.9, 13.9] | 39.4 [38.7, 40.0] | 58.7 [58.5, 59.0] | 38.6 / 39.3 / 40.1 | – |
| state | StepDecay | 3 | 3 | 52.3 [51.6, 53.0] | 62.6 [62.0, 63.3] | 12.2 [11.8, 12.7] | 35.2 [34.6, 35.9] | 56.4 [56.1, 56.7] | 35.1 / 35.0 / 35.6 | – |
| state | StepDecay | 3 | 5 | 42.2 [41.4, 42.9] | 58.8 [58.1, 59.5] | 10.0 [9.6, 10.5] | 26.2 [25.6, 26.8] | 52.9 [52.6, 53.3] | 26.6 / 26.4 / 25.7 | 0.00 |
| full | Direct | 1 | 0, not trained | 98.2 [97.8, 98.5] | – | – | – | 98.4 [98.2, 98.5] | – | – |
| full | Direct | 1 | 1 | 98.7 [98.4, 99.0] | 99.0 [98.8, 99.3] | 0.8 [0.6, 1.1] | 97.7 [97.3, 98.1] | 98.7 [98.6, 98.8] | 97.7 | – |
| full | Direct | 1 | 2 | 98.3 [98.0, 98.6] | 99.2 [99.0, 99.4] | 0.6 [0.4, 0.8] | 97.5 [97.2, 97.9] | 98.7 [98.5, 98.8] | 97.5 | – |
| full | Direct | 1 | 3 | 98.1 [97.8, 98.5] | 99.2 [99.0, 99.5] | 0.5 [0.3, 0.7] | 97.4 [97.0, 97.8] | 98.6 [98.4, 98.7] | 97.4 | – |
| full | Direct | 1 | 5 | 97.2 [96.8, 97.6] | 98.8 [98.5, 99.0] | 0.7 [0.5, 0.9] | 96.0 [95.5, 96.5] | 98.0 [97.8, 98.2] | 96.0 | – |

## Paired differences

| access | difference | rate | changes | seeds | points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | kept | 1 | 3 | 17.73 | [16.9, 18.6] | +17.3 / +18.7 / +17.1 | 0.87 | 3047 | 796 | 6000 |
| state | R − C | kept | 2 | 3 | 18.42 | [17.6, 19.3] | +17.6 / +20.3 / +17.4 | 1.60 | 3115 | 791 | 6000 |
| state | R − C | kept | 3 | 3 | 18.93 | [18.1, 19.8] | +18.7 / +20.8 / +17.3 | 1.78 | 3147 | 792 | 6000 |
| state | R − C | kept | 5 | 3 | 19.69 | [18.8, 20.6] | +19.9 / +21.3 / +17.9 | 1.70 | 3195 | 802 | 6000 |
| state | R − C | kept | from 1 to 5 | 3 | 1.96 | [1.0, 2.9] | +2.5 / +2.6 / +0.8 | 1.03 | 1966 | 1740 | 6000 |
| state | R − C | changed | 1 | 3 | 4.49 | [3.6, 5.4] | +0.6 / +1.1 / +11.8 | 6.36 | 2051 | 1455 | 6000 |
| state | R − C | changed | 2 | 3 | 4.53 | [3.7, 5.4] | +1.0 / +1.1 / +11.5 | 6.03 | 2073 | 1469 | 6000 |
| state | R − C | changed | 3 | 3 | 5.10 | [4.2, 6.0] | +1.7 / +2.6 / +10.9 | 5.06 | 2089 | 1422 | 6000 |
| state | R − C | changed | 5 | 3 | 6.54 | [5.7, 7.4] | +4.5 / +5.0 / +10.2 | 3.16 | 2241 | 1384 | 6000 |
| state | R − C | changed | from 1 to 5 | 3 | 2.05 | [1.1, 3.0] | +3.9 / +3.9 / -1.7 | 3.20 | 1957 | 1739 | 6000 |
| state | R − C | old value | 1 | 3 | 2.48 | [1.8, 3.2] | +5.5 / +2.9 / -1.0 | 3.28 | 1636 | 1295 | 6000 |
| state | R − C | old value | 2 | 3 | 3.25 | [2.6, 3.9] | +6.0 / +3.7 / +0.0 | 3.00 | 1630 | 1185 | 6000 |
| state | R − C | old value | 3 | 3 | 3.98 | [3.3, 4.6] | +6.2 / +4.2 / +1.6 | 2.35 | 1572 | 1017 | 6000 |
| state | R − C | old value | 5 | 3 | 4.94 | [4.3, 5.5] | +6.7 / +5.2 / +2.9 | 1.93 | 1515 | 785 | 6000 |
| state | R − C | old value | from 1 to 5 | 3 | 2.46 | [1.7, 3.2] | +1.2 / +2.3 / +3.9 | 1.35 | 1551 | 1234 | 6000 |
| state | R − C | both right | 1 | 3 | 15.02 | [14.2, 15.9] | +11.6 / +14.3 / +19.1 | 3.76 | 2752 | 900 | 6000 |
| state | R − C | both right | 2 | 3 | 15.39 | [14.6, 16.2] | +12.5 / +14.8 / +18.9 | 3.24 | 2804 | 873 | 6000 |
| state | R − C | both right | 3 | 3 | 16.12 | [15.3, 16.9] | +13.9 / +16.2 / +18.3 | 2.21 | 2806 | 820 | 6000 |
| state | R − C | both right | 5 | 3 | 15.86 | [15.1, 16.6] | +15.0 / +16.1 / +16.5 | 0.78 | 2750 | 786 | 6000 |
| state | R − C | both right | from 1 to 5 | 3 | 0.84 | [-0.1, 1.8] | +3.3 / +1.8 / -2.6 | 3.05 | 1796 | 1742 | 6000 |
| state | R − C | all facts | 1 | 3 | 15.80 | [15.5, 16.1] | +15.0 / +16.1 / +16.3 | 0.72 | 5220 | 460 | 6000 |
| state | R − C | all facts | 2 | 3 | 14.58 | [14.2, 14.9] | +13.2 / +15.2 / +15.3 | 1.19 | 5052 | 628 | 6000 |
| state | R − C | all facts | 3 | 3 | 13.82 | [13.5, 14.2] | +12.4 / +14.4 / +14.7 | 1.26 | 4855 | 786 | 6000 |
| state | R − C | all facts | 5 | 3 | 11.14 | [10.7, 11.6] | +8.9 / +12.1 / +12.4 | 1.96 | 4249 | 1175 | 6000 |
| state | R − C | all facts | from 1 to 5 | 3 | -4.66 | [-5.1, -4.2] | -6.1 / -4.0 / -3.9 | 1.24 | 2168 | 3418 | 6000 |
| state | StepDecay − C | kept | 1 | 3 | 6.52 | [5.7, 7.3] | +7.8 / +5.5 / +6.2 | 1.18 | 2143 | 1280 | 6000 |
| state | StepDecay − C | kept | 2 | 3 | 6.68 | [5.9, 7.5] | +8.1 / +6.6 / +5.4 | 1.35 | 2170 | 1274 | 6000 |
| state | StepDecay − C | kept | 3 | 3 | 6.65 | [5.8, 7.5] | +8.9 / +6.8 / +4.3 | 2.31 | 2191 | 1305 | 6000 |
| state | StepDecay − C | kept | 5 | 3 | 5.93 | [5.1, 6.7] | +8.3 / +6.8 / +2.6 | 2.94 | 2093 | 1282 | 6000 |
| state | StepDecay − C | kept | from 1 to 5 | 3 | -0.59 | [-1.5, 0.3] | +0.5 / +1.3 / -3.5 | 2.59 | 1758 | 1843 | 6000 |
| state | StepDecay − C | changed | 1 | 3 | 3.38 | [2.6, 4.2] | +1.4 / -1.8 / +10.5 | 6.39 | 1914 | 1452 | 6000 |
| state | StepDecay − C | changed | 2 | 3 | 2.89 | [2.1, 3.7] | +0.5 / -1.7 / +9.9 | 6.16 | 1898 | 1506 | 6000 |
| state | StepDecay − C | changed | 3 | 3 | 2.40 | [1.6, 3.2] | -0.5 / -1.5 / +9.1 | 5.87 | 1834 | 1493 | 6000 |
| state | StepDecay − C | changed | 5 | 3 | 2.49 | [1.7, 3.3] | -0.2 / +0.1 / +7.5 | 4.38 | 1839 | 1515 | 6000 |
| state | StepDecay − C | changed | from 1 to 5 | 3 | -0.89 | [-1.8, -0.0] | -1.6 / +1.9 / -3.0 | 2.53 | 1737 | 1867 | 6000 |
| state | StepDecay − C | old value | 1 | 3 | -0.29 | [-0.9, 0.4] | +1.3 / +1.3 / -3.5 | 2.81 | 1246 | 1294 | 6000 |
| state | StepDecay − C | old value | 2 | 3 | 0.44 | [-0.2, 1.1] | +2.3 / +1.8 / -2.8 | 2.80 | 1211 | 1177 | 6000 |
| state | StepDecay − C | old value | 3 | 3 | 1.12 | [0.6, 1.7] | +2.9 / +2.2 / -1.8 | 2.55 | 1176 | 1007 | 6000 |
| state | StepDecay − C | old value | 5 | 3 | 1.59 | [1.1, 2.1] | +3.8 / +2.2 / -1.2 | 2.57 | 1047 | 814 | 6000 |
| state | StepDecay − C | old value | from 1 to 5 | 3 | 1.88 | [1.2, 2.6] | +2.5 / +0.9 / +2.3 | 0.87 | 1411 | 1158 | 6000 |
| state | StepDecay − C | both right | 1 | 3 | 6.79 | [6.0, 7.6] | +6.2 / +3.8 / +10.3 | 3.31 | 2100 | 1256 | 6000 |
| state | StepDecay − C | both right | 2 | 3 | 6.27 | [5.5, 7.1] | +5.8 / +4.0 / +9.0 | 2.49 | 2049 | 1214 | 6000 |
| state | StepDecay − C | both right | 3 | 3 | 6.18 | [5.4, 7.0] | +6.5 / +4.5 / +7.6 | 1.56 | 2005 | 1183 | 6000 |
| state | StepDecay − C | both right | 5 | 3 | 4.96 | [4.2, 5.7] | +5.5 / +4.6 / +4.8 | 0.50 | 1783 | 1113 | 6000 |
| state | StepDecay − C | both right | from 1 to 5 | 3 | -1.83 | [-2.7, -1.0] | -0.7 / +0.8 / -5.5 | 3.29 | 1612 | 1839 | 6000 |
| state | StepDecay − C | all facts | 1 | 3 | 6.15 | [5.9, 6.4] | +7.1 / +4.8 / +6.6 | 1.17 | 3819 | 1505 | 6000 |
| state | StepDecay − C | all facts | 2 | 3 | 5.45 | [5.1, 5.8] | +6.1 / +4.2 / +6.0 | 1.06 | 3750 | 1628 | 6000 |
| state | StepDecay − C | all facts | 3 | 3 | 5.11 | [4.8, 5.4] | +5.5 / +3.9 / +6.0 | 1.10 | 3696 | 1724 | 6000 |
| state | StepDecay − C | all facts | 5 | 3 | 3.66 | [3.3, 4.1] | +3.2 / +3.1 / +4.8 | 0.97 | 3203 | 2014 | 6000 |
| state | StepDecay − C | all facts | from 1 to 5 | 3 | -2.48 | [-2.9, -2.0] | -3.9 / -1.8 / -1.8 | 1.23 | 2451 | 3126 | 6000 |
| state | StepDecay − R | kept | 1 | 3 | -11.21 | [-12.0, -10.4] | -9.5 / -13.2 / -10.9 | 1.87 | 1012 | 2469 | 6000 |
| state | StepDecay − R | kept | 2 | 3 | -11.74 | [-12.6, -10.9] | -9.5 / -13.7 / -12.0 | 2.11 | 1036 | 2529 | 6000 |
| state | StepDecay − R | kept | 3 | 3 | -12.28 | [-13.1, -11.4] | -9.8 / -14.0 / -13.0 | 2.20 | 1064 | 2629 | 6000 |
| state | StepDecay − R | kept | 5 | 3 | -13.76 | [-14.6, -12.9] | -11.5 / -14.5 / -15.3 | 1.97 | 1018 | 2769 | 6000 |
| state | StepDecay − R | kept | from 1 to 5 | 3 | -2.55 | [-3.4, -1.7] | -2.1 / -1.3 / -4.3 | 1.58 | 1653 | 2006 | 6000 |
| state | StepDecay − R | changed | 1 | 3 | -1.11 | [-2.0, -0.3] | +0.8 / -2.8 / -1.3 | 1.81 | 1633 | 1778 | 6000 |
| state | StepDecay − R | changed | 2 | 3 | -1.64 | [-2.5, -0.8] | -0.5 / -2.8 / -1.6 | 1.19 | 1598 | 1819 | 6000 |
| state | StepDecay − R | changed | 3 | 3 | -2.70 | [-3.5, -1.9] | -2.2 / -4.1 / -1.8 | 1.25 | 1570 | 1906 | 6000 |
| state | StepDecay − R | changed | 5 | 3 | -4.05 | [-4.9, -3.2] | -4.7 / -4.8 / -2.6 | 1.23 | 1509 | 2012 | 6000 |
| state | StepDecay − R | changed | from 1 to 5 | 3 | -2.94 | [-3.8, -2.1] | -5.5 / -2.0 / -1.3 | 2.23 | 1570 | 1908 | 6000 |
| state | StepDecay − R | old value | 1 | 3 | -2.77 | [-3.5, -2.1] | -4.2 / -1.5 / -2.6 | 1.35 | 1219 | 1617 | 6000 |
| state | StepDecay − R | old value | 2 | 3 | -2.81 | [-3.5, -2.1] | -3.7 / -1.9 / -2.8 | 0.90 | 1183 | 1561 | 6000 |
| state | StepDecay − R | old value | 3 | 3 | -2.86 | [-3.5, -2.2] | -3.3 / -1.9 / -3.4 | 0.80 | 1098 | 1483 | 6000 |
| state | StepDecay − R | old value | 5 | 3 | -3.34 | [-4.0, -2.7] | -2.9 / -3.0 / -4.1 | 0.68 | 941 | 1429 | 6000 |
| state | StepDecay − R | old value | from 1 to 5 | 3 | -0.57 | [-1.3, 0.1] | +1.3 / -1.4 / -1.6 | 1.61 | 1324 | 1409 | 6000 |
| state | StepDecay − R | both right | 1 | 3 | -8.22 | [-9.1, -7.4] | -5.4 / -10.5 / -8.7 | 2.59 | 1238 | 2268 | 6000 |
| state | StepDecay − R | both right | 2 | 3 | -9.12 | [-10.0, -8.3] | -6.7 / -10.8 / -9.9 | 2.19 | 1177 | 2322 | 6000 |
| state | StepDecay − R | both right | 3 | 3 | -9.94 | [-10.8, -9.1] | -7.4 / -11.7 / -10.7 | 2.27 | 1140 | 2361 | 6000 |
| state | StepDecay − R | both right | 5 | 3 | -10.89 | [-11.7, -10.1] | -9.5 / -11.5 / -11.7 | 1.24 | 1038 | 2401 | 6000 |
| state | StepDecay − R | both right | from 1 to 5 | 3 | -2.67 | [-3.6, -1.7] | -4.0 / -1.0 / -3.0 | 1.55 | 1628 | 1958 | 6000 |
| state | StepDecay − R | all facts | 1 | 3 | -9.65 | [-10.0, -9.3] | -7.9 / -11.3 / -9.7 | 1.70 | 1003 | 4473 | 6000 |
| state | StepDecay − R | all facts | 2 | 3 | -9.13 | [-9.5, -8.8] | -7.1 / -11.0 / -9.3 | 1.94 | 1178 | 4325 | 6000 |
| state | StepDecay − R | all facts | 3 | 3 | -8.71 | [-9.1, -8.4] | -6.9 / -10.6 / -8.7 | 1.83 | 1341 | 4190 | 6000 |
| state | StepDecay − R | all facts | 5 | 3 | -7.48 | [-7.9, -7.0] | -5.7 / -9.0 / -7.7 | 1.66 | 1651 | 3759 | 6000 |
| state | StepDecay − R | all facts | from 1 to 5 | 3 | 2.17 | [1.7, 2.6] | +2.2 / +2.2 / +2.1 | 0.08 | 3042 | 2487 | 6000 |

## Five changes: right answers by the time of the change

What changed at transition 5 has passed through no further transition, what changed at transition 1 through four, and what never changed through all five. Last column: the same change alone, on the documents where it is the one that every world has.

| access | arm | seeds | changed at transition | right | old value | right, if it is the only change |
|---|---|---|---|---|---|---|
| state | C | 3 | never | 36.2 [35.5, 36.9] | – | – |
| state | C | 3 | 1 | 44.5 [43.8, 45.2] | 9.24 | 61.5 [60.1, 62.9] |
| state | C | 3 | 2 | 49.8 [49.1, 50.5] | 8.88 | 59.4 [57.9, 60.9] |
| state | C | 3 | 3 | 54.8 [54.1, 55.5] | 8.76 | 58.5 [57.1, 60.0] |
| state | C | 3 | 4 | 60.6 [60.0, 61.3] | 7.99 | 59.4 [57.8, 60.9] |
| state | C | 3 | 5 | 75.3 [74.7, 75.9] | 5.61 | 70.6 [69.1, 72.0] |
| state | R | 3 | never | 55.9 [55.2, 56.6] | – | – |
| state | R | 3 | 1 | 57.2 [56.5, 57.8] | 15.84 | 67.2 [65.8, 68.6] |
| state | R | 3 | 2 | 58.3 [57.6, 59.0] | 15.42 | 64.8 [63.3, 66.3] |
| state | R | 3 | 3 | 60.9 [60.2, 61.5] | 13.66 | 63.3 [61.9, 64.8] |
| state | R | 3 | 4 | 64.3 [63.6, 64.9] | 12.39 | 65.8 [64.4, 67.2] |
| state | R | 3 | 5 | 72.3 [71.7, 72.9] | 9.42 | 70.7 [69.3, 72.1] |
| state | StepDecay | 3 | never | 42.2 [41.4, 42.9] | – | – |
| state | StepDecay | 3 | 1 | 46.7 [46.0, 47.4] | 13.01 | 63.0 [61.6, 64.4] |
| state | StepDecay | 3 | 2 | 50.8 [50.1, 51.5] | 12.06 | 60.4 [59.0, 61.9] |
| state | StepDecay | 3 | 3 | 60.2 [59.5, 60.9] | 8.56 | 64.9 [63.5, 66.4] |
| state | StepDecay | 3 | 4 | 65.4 [64.8, 66.1] | 7.72 | 67.2 [65.8, 68.7] |
| state | StepDecay | 3 | 5 | 73.6 [73.0, 74.3] | 6.82 | 70.7 [69.2, 72.1] |
| full | Direct | 1 | never | 97.2 [96.8, 97.6] | – | – |
| full | Direct | 1 | 1 | 97.7 [97.3, 98.0] | 1.42 | 99.2 [98.7, 99.7] |
| full | Direct | 1 | 2 | 98.5 [98.2, 98.8] | 0.78 | 99.2 [98.7, 99.7] |
| full | Direct | 1 | 3 | 99.1 [98.9, 99.4] | 0.52 | 98.7 [98.0, 99.2] |
| full | Direct | 1 | 4 | 99.0 [98.7, 99.2] | 0.75 | 98.8 [98.2, 99.4] |
| full | Direct | 1 | 5 | 99.6 [99.4, 99.7] | 0.38 | 99.2 [98.6, 99.7] |

## Differences by the time of the change, five changes

| access | difference | changed at transition | seeds | points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents |
|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | never | 3 | 19.69 | [18.8, 20.6] | +19.9 / +21.3 / +17.9 | 1.70 | 3195 | 802 | 6000 |
| state | R − C | 1 | 3 | 12.69 | [11.8, 13.6] | +9.0 / +15.1 / +13.9 | 3.23 | 2694 | 1125 | 6000 |
| state | R − C | 2 | 3 | 8.50 | [7.6, 9.4] | +5.3 / +9.8 / +10.4 | 2.79 | 2400 | 1316 | 6000 |
| state | R − C | 3 | 3 | 6.07 | [5.2, 6.9] | +4.5 / +5.5 / +8.2 | 1.92 | 2212 | 1407 | 6000 |
| state | R − C | 4 | 3 | 3.62 | [2.8, 4.5] | -1.0 / +1.4 / +10.4 | 6.03 | 2043 | 1518 | 6000 |
| state | R − C | 5 | 3 | -2.98 | [-3.8, -2.2] | -5.0 / -8.4 / +4.5 | 6.69 | 1414 | 1817 | 6000 |
| state | StepDecay − C | never | 3 | 5.93 | [5.1, 6.7] | +8.3 / +6.8 / +2.6 | 2.94 | 2093 | 1282 | 6000 |
| state | StepDecay − C | 1 | 3 | 2.22 | [1.4, 3.0] | +0.4 / +1.5 / +4.7 | 2.23 | 1836 | 1563 | 6000 |
| state | StepDecay − C | 2 | 3 | 0.96 | [0.2, 1.8] | -1.1 / +1.5 / +2.4 | 1.80 | 1755 | 1630 | 6000 |
| state | StepDecay − C | 3 | 3 | 5.44 | [4.7, 6.2] | +1.5 / +5.3 / +9.5 | 4.00 | 1972 | 1261 | 6000 |
| state | StepDecay − C | 4 | 3 | 4.80 | [4.0, 5.6] | +1.4 / +0.3 / +12.8 | 6.92 | 1978 | 1319 | 6000 |
| state | StepDecay − C | 5 | 3 | -1.62 | [-2.4, -0.9] | -4.0 / -8.0 / +7.1 | 7.78 | 1429 | 1661 | 6000 |
| state | StepDecay − R | never | 3 | -13.76 | [-14.6, -12.9] | -11.5 / -14.5 / -15.3 | 1.97 | 1018 | 2769 | 6000 |
| state | StepDecay − R | 1 | 3 | -10.47 | [-11.3, -9.6] | -8.6 / -13.6 / -9.2 | 2.74 | 1188 | 2486 | 6000 |
| state | StepDecay − R | 2 | 3 | -7.54 | [-8.4, -6.7] | -6.3 / -8.3 / -8.0 | 1.04 | 1324 | 2274 | 6000 |
| state | StepDecay − R | 3 | 3 | -0.62 | [-1.5, 0.2] | -2.9 / -0.2 / +1.3 | 2.16 | 1700 | 1815 | 6000 |
| state | StepDecay − R | 4 | 3 | 1.18 | [0.4, 2.0] | +2.3 / -1.1 / +2.3 | 1.98 | 1771 | 1653 | 6000 |
| state | StepDecay − R | 5 | 3 | 1.36 | [0.6, 2.2] | +1.1 / +0.4 / +2.6 | 1.10 | 1696 | 1551 | 6000 |

## One fact changed again and again

All changes hit the same fact. Earlier value: any that it had before. Last column: the same last change, but the earlier ones hit other facts.

| access | arm | seeds | changes | last value | earlier value | kept | both right | last value, earlier changes on other facts |
|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 2 | 58.9 [58.2, 59.6] | 23.7 [23.1, 24.3] | 52.2 [51.5, 52.8] | 32.8 [32.2, 33.5] | 65.5 [64.8, 66.2] |
| state | C | 3 | 3 | 59.2 [58.4, 59.9] | 25.9 [25.3, 26.6] | 50.1 [49.4, 50.8] | 31.2 [30.6, 31.9] | 69.2 [68.5, 69.8] |
| state | C | 3 | 5 | 62.0 [61.3, 62.7] | 25.7 [25.0, 26.3] | 46.9 [46.1, 47.5] | 30.9 [30.2, 31.5] | 75.3 [74.7, 75.9] |
| state | R | 3 | 2 | 41.1 [40.4, 41.9] | 43.2 [42.4, 44.0] | 69.8 [69.2, 70.4] | 30.2 [29.5, 30.8] | 68.0 [67.3, 68.6] |
| state | R | 3 | 3 | 33.3 [32.5, 34.0] | 51.3 [50.5, 52.1] | 67.8 [67.2, 68.4] | 23.6 [22.9, 24.2] | 69.8 [69.2, 70.4] |
| state | R | 3 | 5 | 27.6 [26.9, 28.4] | 57.1 [56.3, 57.9] | 63.5 [62.8, 64.1] | 18.4 [17.8, 19.0] | 72.3 [71.7, 72.9] |
| state | StepDecay | 3 | 2 | 57.7 [57.0, 58.4] | 26.5 [25.8, 27.1] | 58.6 [58.0, 59.3] | 36.3 [35.6, 37.0] | 68.6 [67.9, 69.2] |
| state | StepDecay | 3 | 3 | 55.3 [54.6, 56.0] | 31.1 [30.4, 31.8] | 56.2 [55.5, 56.8] | 33.1 [32.4, 33.8] | 70.9 [70.2, 71.5] |
| state | StepDecay | 3 | 5 | 54.4 [53.6, 55.1] | 33.6 [32.8, 34.3] | 52.6 [51.9, 53.3] | 30.3 [29.7, 31.0] | 73.6 [73.0, 74.3] |
| full | Direct | 1 | 2 | 94.7 [94.1, 95.2] | 5.3 [4.7, 5.9] | 98.3 [98.0, 98.7] | 93.1 [92.5, 93.8] | 99.4 [99.2, 99.6] |
| full | Direct | 1 | 3 | 90.1 [89.4, 90.9] | 9.8 [9.1, 10.6] | 98.3 [98.0, 98.7] | 88.8 [88.0, 89.6] | 99.7 [99.5, 99.8] |
| full | Direct | 1 | 5 | 95.3 [94.8, 95.8] | 4.6 [4.0, 5.1] | 97.9 [97.5, 98.3] | 93.2 [92.6, 93.9] | 99.6 [99.4, 99.7] |

## Differences if one fact changes again and again

| access | difference | changes | rate | seeds | points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | 2 | last value | 3 | -17.75 | [-18.7, -16.8] | -19.8 / -22.8 / -10.7 | 6.28 | 1015 | 3090 | 6000 |
| state | R − C | 2 | earlier value | 3 | 19.51 | [18.6, 20.4] | +20.6 / +22.5 / +15.4 | 3.66 | 3162 | 852 | 6000 |
| state | R − C | 2 | kept | 3 | 17.67 | [16.9, 18.5] | +16.7 / +19.0 / +17.3 | 1.20 | 3040 | 788 | 6000 |
| state | R − C | 2 | both right | 3 | -2.66 | [-3.5, -1.8] | -4.6 / -4.8 / +1.4 | 3.53 | 1568 | 1903 | 6000 |
| state | R − C | 3 | last value | 3 | -25.90 | [-26.8, -25.0] | -28.8 / -30.9 / -18.0 | 6.91 | 683 | 3586 | 6000 |
| state | R − C | 3 | earlier value | 3 | 25.40 | [24.5, 26.3] | +27.7 / +28.6 / +19.8 | 4.84 | 3529 | 666 | 6000 |
| state | R − C | 3 | kept | 3 | 17.72 | [16.9, 18.6] | +17.2 / +18.4 / +17.5 | 0.64 | 3008 | 779 | 6000 |
| state | R − C | 3 | both right | 3 | -7.67 | [-8.5, -6.8] | -10.3 / -9.4 / -3.3 | 3.79 | 1218 | 2203 | 6000 |
| state | R − C | 5 | last value | 3 | -34.41 | [-35.3, -33.5] | -37.5 / -39.3 / -26.5 | 6.91 | 444 | 4144 | 6000 |
| state | R − C | 5 | earlier value | 3 | 31.44 | [30.5, 32.3] | +34.4 / +34.5 / +25.4 | 5.27 | 3950 | 541 | 6000 |
| state | R − C | 5 | kept | 3 | 16.64 | [15.8, 17.5] | +16.6 / +16.5 / +16.8 | 0.10 | 2971 | 889 | 6000 |
| state | R − C | 5 | both right | 3 | -12.47 | [-13.3, -11.7] | -14.5 / -14.7 / -8.2 | 3.73 | 915 | 2434 | 6000 |
| state | StepDecay − C | 2 | last value | 3 | -1.17 | [-2.0, -0.4] | -2.3 / -6.3 / +5.1 | 5.76 | 1679 | 1817 | 6000 |
| state | StepDecay − C | 2 | earlier value | 3 | 2.77 | [2.0, 3.6] | +2.6 / +5.1 / +0.7 | 2.20 | 1752 | 1418 | 6000 |
| state | StepDecay − C | 2 | kept | 3 | 6.46 | [5.7, 7.3] | +7.6 / +6.2 / +5.5 | 1.10 | 2155 | 1296 | 6000 |
| state | StepDecay − C | 2 | both right | 3 | 3.51 | [2.7, 4.3] | +3.4 / +0.8 / +6.3 | 2.78 | 1855 | 1403 | 6000 |
| state | StepDecay − C | 3 | last value | 3 | -3.87 | [-4.7, -3.0] | -4.7 / -11.8 / +4.9 | 8.37 | 1525 | 2037 | 6000 |
| state | StepDecay − C | 3 | earlier value | 3 | 5.15 | [4.4, 5.9] | +4.7 / +9.9 / +0.8 | 4.58 | 1999 | 1340 | 6000 |
| state | StepDecay − C | 3 | kept | 3 | 6.08 | [5.3, 6.9] | +7.5 / +5.9 / +4.8 | 1.33 | 2137 | 1312 | 6000 |
| state | StepDecay − C | 3 | both right | 3 | 1.90 | [1.1, 2.7] | +2.0 / -1.7 / +5.4 | 3.58 | 1728 | 1471 | 6000 |
| state | StepDecay − C | 5 | last value | 3 | -7.67 | [-8.5, -6.8] | -7.5 / -15.7 / +0.2 | 7.93 | 1254 | 2261 | 6000 |
| state | StepDecay − C | 5 | earlier value | 3 | 7.91 | [7.1, 8.7] | +6.9 / +13.0 / +3.8 | 4.70 | 2223 | 1140 | 6000 |
| state | StepDecay − C | 5 | kept | 3 | 5.76 | [4.9, 6.6] | +7.7 / +4.4 / +5.1 | 1.74 | 2101 | 1323 | 6000 |
| state | StepDecay − C | 5 | both right | 3 | -0.51 | [-1.3, 0.3] | +1.0 / -5.1 / +2.6 | 4.09 | 1560 | 1620 | 6000 |
| state | StepDecay − R | 2 | last value | 3 | 16.58 | [15.7, 17.5] | +17.5 / +16.5 / +15.8 | 0.85 | 2961 | 1000 | 6000 |
| state | StepDecay − R | 2 | earlier value | 3 | -16.74 | [-17.6, -15.9] | -18.0 / -17.5 / -14.8 | 1.71 | 924 | 2977 | 6000 |
| state | StepDecay − R | 2 | kept | 3 | -11.21 | [-12.0, -10.4] | -9.1 / -12.8 / -11.8 | 1.94 | 1007 | 2447 | 6000 |
| state | StepDecay − R | 2 | both right | 3 | 6.16 | [5.3, 7.0] | +8.0 / +5.6 / +4.9 | 1.61 | 2136 | 1392 | 6000 |
| state | StepDecay − R | 3 | last value | 3 | 22.03 | [21.1, 22.9] | +24.2 / +19.0 / +22.9 | 2.68 | 3377 | 757 | 6000 |
| state | StepDecay − R | 3 | earlier value | 3 | -20.25 | [-21.1, -19.4] | -23.1 / -18.7 / -19.0 | 2.43 | 834 | 3227 | 6000 |
| state | StepDecay − R | 3 | kept | 3 | -11.64 | [-12.5, -10.8] | -9.7 / -12.5 / -12.7 | 1.68 | 1024 | 2504 | 6000 |
| state | StepDecay − R | 3 | both right | 3 | 9.57 | [8.7, 10.4] | +12.3 / +7.7 / +8.7 | 2.40 | 2299 | 1101 | 6000 |
| state | StepDecay − R | 5 | last value | 3 | 26.74 | [25.8, 27.6] | +30.0 / +23.6 / +26.7 | 3.18 | 3662 | 607 | 6000 |
| state | StepDecay − R | 5 | earlier value | 3 | -23.53 | [-24.4, -22.6] | -27.6 / -21.5 / -21.5 | 3.49 | 779 | 3471 | 6000 |
| state | StepDecay − R | 5 | kept | 3 | -10.89 | [-11.7, -10.1] | -8.9 / -12.1 / -11.7 | 1.74 | 1115 | 2524 | 6000 |
| state | StepDecay − R | 5 | both right | 3 | 11.96 | [11.2, 12.7] | +15.5 / +9.6 / +10.8 | 3.12 | 2436 | 912 | 6000 |

## One fact changed again and again: which of its values is the answer?

Percent of all answers.

| access | arm | seeds | changes | last value | 1 before it | 2 before it | 3 before it | 4 before it | value in the document | none of these |
|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 2 | 58.89 | 16.47 | – | – | – | 7.26 | 17.38 |
| state | C | 3 | 3 | 59.17 | 14.39 | 7.71 | – | – | 3.83 | 14.91 |
| state | C | 3 | 5 | 62.02 | 12.04 | 5.67 | 3.83 | 2.43 | 1.68 | 12.33 |
| state | R | 3 | 2 | 41.14 | 31.11 | – | – | – | 12.12 | 15.63 |
| state | R | 3 | 3 | 33.27 | 22.88 | 19.52 | – | – | 8.93 | 15.41 |
| state | R | 3 | 5 | 27.61 | 15.74 | 12.95 | 11.91 | 11.16 | 5.33 | 15.30 |
| state | StepDecay | 3 | 2 | 57.72 | 19.11 | – | – | – | 7.38 | 15.79 |
| state | StepDecay | 3 | 3 | 55.30 | 17.08 | 9.84 | – | – | 4.16 | 13.62 |
| state | StepDecay | 3 | 5 | 54.36 | 14.29 | 7.94 | 5.43 | 3.98 | 1.91 | 12.09 |
| full | Direct | 1 | 2 | 94.68 | 5.22 | – | – | – | 0.07 | 0.03 |
| full | Direct | 1 | 3 | 90.15 | 9.08 | 0.70 | – | – | 0.02 | 0.05 |
| full | Direct | 1 | 5 | 95.30 | 1.92 | 2.32 | 0.25 | 0.07 | 0.00 | 0.15 |

## What the wrong answers are

Percent of all answers.

| access | arm | seeds | changes | untouched fact: right | untouched fact: value of another change | untouched fact: another value of the document | untouched fact: anything else | changed fact: right | changed fact: its old value | changed fact: value of another change | changed fact: another value of the document | changed fact: anything else |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 1 | 53.70 | 5.82 | 29.52 | 10.96 | 61.87 | 14.79 | 0.00 | 15.09 | 8.24 |
| state | C | 3 | 5 | 36.23 | 32.19 | 17.21 | 14.37 | 56.33 | 8.41 | 15.05 | 10.08 | 10.13 |
| state | R | 3 | 1 | 71.43 | 3.65 | 22.48 | 2.43 | 66.37 | 17.27 | 0.00 | 13.43 | 2.93 |
| state | R | 3 | 5 | 55.93 | 23.33 | 16.35 | 4.39 | 62.87 | 13.34 | 9.61 | 10.18 | 3.99 |
| state | StepDecay | 3 | 1 | 60.22 | 5.33 | 27.33 | 7.12 | 65.26 | 14.50 | 0.00 | 14.04 | 6.20 |
| state | StepDecay | 3 | 5 | 42.17 | 30.08 | 16.77 | 10.98 | 58.82 | 10.00 | 13.32 | 9.66 | 8.21 |
| full | Direct | 1 | 1 | 98.67 | 0.18 | 1.15 | 0.00 | 99.00 | 0.83 | 0.00 | 0.17 | 0.00 |
| full | Direct | 1 | 5 | 97.17 | 1.73 | 1.10 | 0.00 | 98.75 | 0.68 | 0.45 | 0.12 | 0.00 |

## Weights of one rule run with another

The trained weights stay, only the carry changes at test time.

| access | arm | seeds | run with the rule of | both right, changes: 1 | both right, changes: 2 | both right, changes: 3 | both right, changes: 5 | kept, changes: 5 | changed, changes: 5 | old value, changes: 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 3 | R | 3.25 | 3.32 | 3.37 | 3.57 | 62.41 | 5.36 | 56.85 |
| state | R | 3 | C | 0.14 | 0.06 | 0.08 | 0.02 | 0.21 | 18.73 | 0.16 |
| state | StepDecay | 3 | C | 22.74 | 18.89 | 14.44 | 7.98 | 11.91 | 68.86 | 1.38 |
| state | StepDecay | 3 | R | 12.48 | 12.45 | 12.16 | 11.66 | 60.01 | 17.72 | 45.26 |

## One update that knows nothing about the document

A test-time intervention with five changes. The update of one transition is replaced by its mean over the documents of the batch. If an update writes only its own change, only that fact is lost and its old value comes back.

| access | arm | seeds | mean update used | its fact: new value | its fact: old value | other changed facts right | untouched fact right |
|---|---|---|---|---|---|---|---|
| state | C | 3 | nowhere, as trained | 57.00 | 8.10 | 57.00 | 36.23 |
| state | C | 3 | at transition 1 | 0.25 | 0.20 | 66.33 | 0.29 |
| state | C | 3 | at transition 2 | 0.32 | 0.26 | 53.53 | 0.30 |
| state | C | 3 | at transition 3 | 0.34 | 0.47 | 38.21 | 0.34 |
| state | C | 3 | at transition 4 | 0.47 | 0.40 | 20.76 | 0.49 |
| state | C | 3 | at transition 5 | 0.48 | 0.43 | 0.53 | 0.45 |
| state | R | 3 | nowhere, as trained | 62.58 | 13.35 | 62.58 | 55.93 |
| state | R | 3 | at transition 1 | 0.01 | 54.72 | 75.08 | 54.54 |
| state | R | 3 | at transition 2 | 0.04 | 58.73 | 66.13 | 59.33 |
| state | R | 3 | at transition 3 | 0.02 | 59.42 | 65.60 | 59.31 |
| state | R | 3 | at transition 4 | 0.02 | 58.99 | 65.37 | 59.47 |
| state | R | 3 | at transition 5 | 0.01 | 60.04 | 63.56 | 60.28 |
| state | StepDecay | 3 | nowhere, as trained | 59.36 | 9.63 | 59.36 | 42.17 |
| state | StepDecay | 3 | at transition 1 | 0.04 | 35.72 | 72.45 | 35.03 |
| state | StepDecay | 3 | at transition 2 | 0.07 | 38.16 | 65.05 | 37.46 |
| state | StepDecay | 3 | at transition 3 | 0.19 | 21.29 | 54.19 | 21.42 |
| state | StepDecay | 3 | at transition 4 | 0.37 | 4.82 | 28.40 | 5.22 |
| state | StepDecay | 3 | at transition 5 | 0.65 | 1.51 | 2.32 | 1.62 |

## What do the transitions do to the part of the state that is special to the document?

That part is the difference from the mean over the batch. The cosine compares it with the one in slot 1. The size of the update is relative to the part that is already in the state: near 0 it leaves the memory alone. For C the update is the whole next state. Medians over documents, K=6.

| changes | access | arm | seeds | cosine with slot 1, at slots 2 to 6 | size of the update, after slots 1 to 5 |
|---|---|---|---|---|---|
| 5 | state | C | 3 | 0.68 / 0.60 / 0.54 / 0.49 / 0.44 | 1.96 / 0.99 / 1.03 / 1.05 / 1.04 |
| 5 | state | R | 3 | 0.91 / 0.85 / 0.81 / 0.76 / 0.71 | 0.53 / 0.38 / 0.35 / 0.34 / 0.36 |
| 5 | state | StepDecay | 3 | 0.88 / 0.76 / 0.64 / 0.55 / 0.47 | 0.84 / 0.60 / 0.66 / 0.86 / 1.03 |
| 1 | state | C | 3 | 0.72 / 0.68 / 0.64 / 0.60 / 0.56 | 2.06 / 1.00 / 1.04 / 1.09 / 1.08 |
| 1 | state | R | 3 | 0.97 / 0.93 / 0.89 / 0.87 / 0.82 | 0.31 / 0.12 / 0.13 / 0.15 / 0.27 |
| 1 | state | StepDecay | 3 | 0.94 / 0.82 / 0.71 / 0.65 / 0.59 | 0.66 / 0.49 / 0.63 / 0.87 / 1.16 |

## Runs

| access | arm | seed | status | precision | device | commit | validation score by epoch | chosen epoch | updates | hours | peak memory, GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 7235330 | 21.2 / 26.4 / 30.6 | 3 | 4689 | 0.53 | 7.90 |
| state | C | 29 | done | bf16 | NVIDIA GeForce RTX 4090 | 7235330 | 21.6 / 29.0 / 32.6 | 3 | 4689 | 0.54 | 7.90 |
| state | C | 43 | done | fp32 | Tesla V100S-PCIE-32GB | 7235330 | 18.9 / 25.8 / 28.3 | 3 | 4689 | 1.66 | 9.60 |
| state | R | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 7235330 | 33.4 / 41.8 / 42.6 | 3 | 4689 | 0.54 | 7.90 |
| state | R | 29 | done | bf16 | NVIDIA GeForce RTX 4090 | 7235330 | 37.6 / 45.2 / 46.6 | 3 | 4689 | 0.41 | 7.90 |
| state | R | 43 | done | fp32 | Tesla V100S-PCIE-32GB | 7235330 | 36.0 / 44.5 / 47.2 | 3 | 4689 | 1.51 | 9.60 |
| state | StepDecay | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 7235330 | 25.9 / 32.0 / 36.7 | 3 | 4689 | 0.54 | 7.90 |
| state | StepDecay | 29 | done | bf16 | NVIDIA GeForce RTX 4090 | 7235330 | 26.1 / 34.7 / 35.4 | 3 | 4689 | 0.41 | 7.90 |
| state | StepDecay | 43 | done | fp32 | Tesla V100S-PCIE-32GB | 7235330 | 22.8 / 30.1 / 36.2 | 3 | 4689 | 1.67 | 9.60 |
| full | Direct | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | 7235330 | 90.2 / 85.7 / 97.4 | 3 | 4689 | 0.42 | 9.60 |

Further files: [by_load.csv](by_load.csv), [motion.csv](motion.csv), [predictions.csv.gz](predictions.csv.gz). Every table above is also a CSV file.
