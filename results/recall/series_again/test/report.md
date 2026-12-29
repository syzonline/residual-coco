# Several facts changed in a row, trained with more changes to one fact: test set

6 of 6 planned runs are scored, on 6,000 documents. Built by `python -m recall.analyze --study series_again --split test` from saved predictions. Intervals are 95% bootstrap intervals over documents within each load. They do not include the spread between seeds, which is listed separately.

![figure](figure.png)

## This training against the first one

The same arms, seeds and documents after the training of [`series`](../../series/test/report.md), where 19% of the documents changed one fact again and again and 2% of the questions asked for such a fact. Here it is 50% and 12.5%. Points: this training minus the first one. In the rows `R − C` they show how far the difference between the arms has moved.

| arm | changes | they hit | rate | first training | this training | seeds | points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C | 1 | different facts | changed | 61.87 | 60.22 | 3 | -1.65 | [-2.5, -0.8] | -1.5 / -6.1 / +2.6 | 4.36 | 1658 | 1872 | 6000 |
| C | 1 | different facts | kept | 53.70 | 54.08 | 3 | 0.38 | [-0.4, 1.2] | +0.8 / +1.7 / -1.4 | 1.56 | 1698 | 1699 | 6000 |
| C | 1 | different facts | both right | 35.90 | 34.03 | 3 | -1.87 | [-2.7, -1.1] | -1.5 / -3.1 / -1.0 | 1.10 | 1492 | 1737 | 6000 |
| C | 2 | different facts | changed | 61.41 | 60.51 | 3 | -0.90 | [-1.8, -0.0] | -1.4 / -5.5 / +4.2 | 4.84 | 1711 | 1827 | 6000 |
| C | 2 | different facts | kept | 50.07 | 50.28 | 3 | 0.21 | [-0.6, 1.0] | +0.4 / +2.1 / -1.9 | 2.02 | 1660 | 1654 | 6000 |
| C | 2 | different facts | both right | 33.08 | 31.32 | 3 | -1.77 | [-2.6, -1.0] | -1.9 / -2.7 / -0.7 | 1.04 | 1484 | 1692 | 6000 |
| C | 3 | different facts | changed | 60.25 | 59.53 | 3 | -0.72 | [-1.6, 0.1] | -1.3 / -4.7 / +3.9 | 4.33 | 1694 | 1802 | 6000 |
| C | 3 | different facts | kept | 45.67 | 46.66 | 3 | 0.99 | [0.2, 1.8] | +1.8 / +3.0 / -1.8 | 2.46 | 1689 | 1570 | 6000 |
| C | 3 | different facts | both right | 29.05 | 28.54 | 3 | -0.51 | [-1.3, 0.2] | -0.2 / -0.6 / -0.8 | 0.31 | 1465 | 1520 | 6000 |
| C | 5 | different facts | changed | 56.33 | 54.99 | 3 | -1.34 | [-2.2, -0.5] | -3.0 / -3.4 / +2.4 | 3.27 | 1614 | 1803 | 6000 |
| C | 5 | different facts | kept | 36.23 | 38.71 | 3 | 2.47 | [1.7, 3.2] | +3.1 / +4.2 / +0.1 | 2.12 | 1802 | 1498 | 6000 |
| C | 5 | different facts | both right | 21.25 | 21.84 | 3 | 0.59 | [-0.1, 1.3] | +0.9 / +0.8 / +0.1 | 0.44 | 1378 | 1309 | 6000 |
| C | 2 | one fact | last value | 58.89 | 75.34 | 3 | 16.44 | [15.6, 17.2] | +17.3 / +11.1 / +21.0 | 5.00 | 2913 | 819 | 6000 |
| C | 2 | one fact | kept | 52.17 | 51.67 | 3 | -0.50 | [-1.3, 0.3] | -0.1 / +0.5 / -1.9 | 1.22 | 1642 | 1723 | 6000 |
| C | 2 | one fact | both right | 32.82 | 39.52 | 3 | 6.69 | [5.9, 7.5] | +7.0 / +4.8 / +8.3 | 1.79 | 2133 | 1258 | 6000 |
| C | 3 | one fact | last value | 59.17 | 83.98 | 3 | 24.81 | [24.0, 25.6] | +24.4 / +19.0 / +31.1 | 6.08 | 3499 | 441 | 6000 |
| C | 3 | one fact | kept | 50.08 | 49.61 | 3 | -0.47 | [-1.3, 0.3] | -0.1 / +0.4 / -1.7 | 1.11 | 1618 | 1701 | 6000 |
| C | 3 | one fact | both right | 31.23 | 41.89 | 3 | 10.67 | [9.9, 11.5] | +10.0 / +9.1 / +13.0 | 2.04 | 2396 | 1010 | 6000 |
| C | 5 | one fact | last value | 62.02 | 91.75 | 3 | 29.73 | [29.0, 30.5] | +28.2 / +25.6 / +35.3 | 5.02 | 3852 | 189 | 6000 |
| C | 5 | one fact | kept | 46.85 | 46.37 | 3 | -0.48 | [-1.3, 0.3] | +0.6 / +0.1 / -2.2 | 1.49 | 1603 | 1672 | 6000 |
| C | 5 | one fact | both right | 30.86 | 42.72 | 3 | 11.87 | [11.1, 12.7] | +11.6 / +11.0 / +13.0 | 1.02 | 2518 | 990 | 6000 |
| R | 1 | different facts | changed | 66.37 | 62.56 | 3 | -3.81 | [-4.7, -3.0] | -1.9 / -3.2 / -6.3 | 2.26 | 1498 | 2002 | 6000 |
| R | 1 | different facts | kept | 71.43 | 70.18 | 3 | -1.25 | [-2.0, -0.5] | -1.9 / -0.8 / -1.1 | 0.55 | 1460 | 1641 | 6000 |
| R | 1 | different facts | both right | 50.92 | 46.59 | 3 | -4.32 | [-5.1, -3.5] | -3.1 / -3.5 / -6.4 | 1.81 | 1473 | 2002 | 6000 |
| R | 2 | different facts | changed | 65.94 | 63.78 | 3 | -2.16 | [-3.0, -1.3] | -1.1 / -0.7 / -4.7 | 2.26 | 1569 | 1884 | 6000 |
| R | 2 | different facts | kept | 68.49 | 66.46 | 3 | -2.03 | [-2.8, -1.3] | -2.2 / -1.7 / -2.3 | 0.32 | 1469 | 1750 | 6000 |
| R | 2 | different facts | both right | 48.47 | 44.82 | 3 | -3.66 | [-4.5, -2.8] | -2.9 / -1.8 / -6.2 | 2.30 | 1523 | 1990 | 6000 |
| R | 3 | different facts | changed | 65.35 | 63.05 | 3 | -2.30 | [-3.1, -1.5] | -2.2 / -0.5 / -4.2 | 1.82 | 1599 | 1912 | 6000 |
| R | 3 | different facts | kept | 64.59 | 62.21 | 3 | -2.38 | [-3.2, -1.6] | -2.8 / -1.9 / -2.4 | 0.43 | 1502 | 1811 | 6000 |
| R | 3 | different facts | both right | 45.17 | 41.13 | 3 | -4.04 | [-4.9, -3.2] | -3.6 / -2.4 / -6.1 | 1.86 | 1473 | 1997 | 6000 |
| R | 5 | different facts | changed | 62.87 | 58.03 | 3 | -4.84 | [-5.7, -4.0] | -5.3 / -4.7 / -4.6 | 0.37 | 1416 | 2047 | 6000 |
| R | 5 | different facts | kept | 55.93 | 54.55 | 3 | -1.38 | [-2.2, -0.6] | -3.6 / +1.1 / -1.6 | 2.34 | 1652 | 1823 | 6000 |
| R | 5 | different facts | both right | 37.11 | 33.00 | 3 | -4.11 | [-4.9, -3.3] | -5.5 / -2.2 / -4.6 | 1.73 | 1429 | 1898 | 6000 |
| R | 2 | one fact | last value | 41.14 | 66.18 | 3 | 25.04 | [24.2, 25.9] | +24.3 / +29.8 / +21.0 | 4.43 | 3510 | 591 | 6000 |
| R | 2 | one fact | kept | 69.84 | 67.81 | 3 | -2.03 | [-2.8, -1.3] | -1.9 / -2.3 / -2.0 | 0.21 | 1445 | 1709 | 6000 |
| R | 2 | one fact | both right | 30.17 | 45.72 | 3 | 15.55 | [14.7, 16.4] | +15.1 / +18.8 / +12.8 | 2.99 | 2815 | 892 | 6000 |
| R | 3 | one fact | last value | 33.27 | 67.80 | 3 | 34.53 | [33.7, 35.4] | +35.2 / +36.8 / +31.6 | 2.70 | 4090 | 350 | 6000 |
| R | 3 | one fact | kept | 67.79 | 65.18 | 3 | -2.62 | [-3.4, -1.9] | -2.9 / -2.3 / -2.7 | 0.31 | 1413 | 1766 | 6000 |
| R | 3 | one fact | both right | 23.56 | 44.14 | 3 | 20.59 | [19.8, 21.4] | +21.0 / +22.4 / +18.3 | 2.07 | 3128 | 633 | 6000 |
| R | 5 | one fact | last value | 27.61 | 79.16 | 3 | 51.55 | [50.8, 52.3] | +53.5 / +55.0 / +46.2 | 4.71 | 5161 | 62 | 6000 |
| R | 5 | one fact | kept | 63.49 | 60.18 | 3 | -3.31 | [-4.1, -2.5] | -4.0 / -1.7 / -4.3 | 1.39 | 1454 | 1909 | 6000 |
| R | 5 | one fact | both right | 18.39 | 47.29 | 3 | 28.90 | [28.1, 29.7] | +29.6 / +32.5 / +24.6 | 3.98 | 3790 | 372 | 6000 |
| R − C | 1 | different facts | changed | 4.49 | 2.33 | 3 | -2.16 | [-3.3, -1.0] | -0.4 / +2.9 / -9.0 | 6.11 | 1973 | 2167 | 6000 |
| R − C | 1 | different facts | kept | 17.73 | 16.11 | 3 | -1.63 | [-2.7, -0.6] | -2.7 / -2.4 / +0.2 | 1.62 | 1963 | 2110 | 6000 |
| R − C | 1 | different facts | both right | 15.02 | 12.57 | 3 | -2.45 | [-3.5, -1.3] | -1.6 / -0.4 / -5.4 | 2.63 | 1865 | 2120 | 6000 |
| R − C | 2 | different facts | changed | 4.53 | 3.28 | 3 | -1.26 | [-2.3, -0.2] | +0.3 / +4.8 / -8.9 | 7.01 | 1952 | 2077 | 6000 |
| R − C | 2 | different facts | kept | 18.42 | 16.18 | 3 | -2.24 | [-3.3, -1.2] | -2.6 / -3.8 / -0.4 | 1.72 | 1927 | 2152 | 6000 |
| R − C | 2 | different facts | both right | 15.39 | 13.50 | 3 | -1.89 | [-3.0, -0.8] | -0.9 / +0.9 / -5.6 | 3.34 | 1885 | 2122 | 6000 |
| R − C | 3 | different facts | changed | 5.10 | 3.52 | 3 | -1.58 | [-2.7, -0.5] | -0.9 / +4.2 / -8.1 | 6.15 | 1966 | 2087 | 6000 |
| R − C | 3 | different facts | kept | 18.93 | 15.55 | 3 | -3.38 | [-4.5, -2.3] | -4.6 / -4.9 / -0.7 | 2.37 | 1855 | 2240 | 6000 |
| R − C | 3 | different facts | both right | 16.12 | 12.59 | 3 | -3.53 | [-4.6, -2.5] | -3.5 / -1.8 / -5.3 | 1.76 | 1786 | 2175 | 6000 |
| R − C | 5 | different facts | changed | 6.54 | 3.04 | 3 | -3.51 | [-4.6, -2.4] | -2.2 / -1.3 / -7.0 | 3.08 | 1816 | 2162 | 6000 |
| R − C | 5 | different facts | kept | 19.69 | 15.84 | 3 | -3.85 | [-5.0, -2.7] | -6.8 / -3.1 / -1.7 | 2.63 | 1874 | 2263 | 6000 |
| R − C | 5 | different facts | both right | 15.86 | 11.16 | 3 | -4.70 | [-5.7, -3.7] | -6.4 / -3.0 / -4.7 | 1.68 | 1663 | 2134 | 6000 |
| R − C | 2 | one fact | last value | -17.75 | -9.16 | 3 | 8.59 | [7.5, 9.7] | +7.0 / +18.7 / +0.1 | 9.43 | 2557 | 1659 | 6000 |
| R − C | 2 | one fact | kept | 17.67 | 16.13 | 3 | -1.53 | [-2.6, -0.5] | -1.8 / -2.7 / -0.1 | 1.33 | 1958 | 2116 | 6000 |
| R − C | 2 | one fact | both right | -2.66 | 6.20 | 3 | 8.86 | [7.7, 10.0] | +8.1 / +14.0 / +4.5 | 4.78 | 2555 | 1640 | 6000 |
| R − C | 3 | one fact | last value | -25.90 | -16.18 | 3 | 9.72 | [8.5, 10.8] | +10.9 / +17.8 / +0.4 | 8.76 | 2662 | 1615 | 6000 |
| R − C | 3 | one fact | kept | 17.72 | 15.57 | 3 | -2.14 | [-3.2, -1.1] | -2.8 / -2.6 / -0.9 | 1.04 | 1963 | 2132 | 6000 |
| R − C | 3 | one fact | both right | -7.67 | 2.25 | 3 | 9.92 | [8.8, 11.1] | +11.1 / +13.3 / +5.4 | 4.10 | 2585 | 1588 | 6000 |
| R − C | 5 | one fact | last value | -34.41 | -12.59 | 3 | 21.82 | [20.8, 22.9] | +25.2 / +29.4 / +10.9 | 9.71 | 3337 | 1028 | 6000 |
| R − C | 5 | one fact | kept | 16.64 | 13.81 | 3 | -2.83 | [-3.9, -1.7] | -4.6 / -1.8 / -2.1 | 1.54 | 1914 | 2179 | 6000 |
| R − C | 5 | one fact | both right | -12.47 | 4.57 | 3 | 17.03 | [15.9, 18.2] | +18.0 / +21.5 / +11.7 | 4.99 | 2958 | 1296 | 6000 |

## One fact changed again and again, by the transition of the last change

The last value, and with it the untouched fact, for the arms of both trainings. With five changes the last one always comes at transition 5. With two or three it can come earlier, and then quiet transitions follow.

| changes | last one at transition | rate | C, first training | C, this one | R, first training | R, this one | difference | seeds | points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 2 | last value | 56.38 | 55.12 | 36.93 | 38.22 | R − C, this training | 3 | -16.89 | [-19.8, -13.9] | -24.9 / -12.5 / -13.2 | 6.94 | 105 | 308 | 599 |
| 2 | 2 | both right | 32.11 | 31.35 | 27.22 | 28.34 | R − C, this training | 3 | -3.01 | [-5.8, -0.2] | -8.0 / +1.0 / -2.0 | 4.58 | 158 | 189 | 599 |
| 2 | 3 | last value | 54.37 | 63.30 | 37.18 | 50.08 | R − C, this training | 3 | -13.22 | [-15.3, -11.1] | -19.2 / -7.5 / -13.0 | 5.84 | 248 | 566 | 1243 |
| 2 | 3 | both right | 30.81 | 34.01 | 27.40 | 36.40 | R − C, this training | 3 | 2.39 | [0.4, 4.4] | -1.3 / +5.6 / +2.8 | 3.49 | 414 | 332 | 1243 |
| 2 | 4 | last value | 53.29 | 73.32 | 39.01 | 63.55 | R − C, this training | 3 | -9.77 | [-11.4, -8.1] | -14.3 / -2.7 / -12.3 | 6.18 | 390 | 726 | 1798 |
| 2 | 4 | both right | 29.85 | 38.45 | 28.86 | 45.27 | R − C, this training | 3 | 6.82 | [5.1, 8.5] | +2.9 / +11.2 / +6.3 | 4.18 | 686 | 431 | 1798 |
| 2 | 5 | last value | 66.19 | 88.32 | 45.94 | 83.76 | R − C, this training | 3 | -4.56 | [-5.6, -3.5] | -5.0 / -1.2 / -7.5 | 3.21 | 413 | 643 | 2360 |
| 2 | 5 | both right | 36.37 | 45.30 | 33.38 | 55.38 | R − C, this training | 3 | 10.08 | [8.7, 11.5] | +9.3 / +11.6 / +9.4 | 1.31 | 979 | 473 | 2360 |
| 3 | 3 | last value | 50.17 | 64.82 | 27.80 | 37.64 | R − C, this training | 3 | -27.18 | [-30.1, -24.1] | -28.4 / -25.6 / -27.4 | 1.42 | 75 | 383 | 614 |
| 3 | 3 | both right | 27.33 | 32.59 | 18.61 | 25.78 | R − C, this training | 3 | -6.81 | [-9.5, -4.0] | -4.9 / -7.3 / -8.2 | 1.73 | 145 | 219 | 614 |
| 3 | 4 | last value | 52.07 | 77.20 | 29.65 | 50.68 | R − C, this training | 3 | -26.52 | [-28.2, -24.9] | -30.5 / -21.5 / -27.6 | 4.59 | 201 | 1123 | 1859 |
| 3 | 4 | both right | 27.20 | 38.91 | 21.17 | 34.54 | R − C, this training | 3 | -4.37 | [-6.0, -2.7] | -7.4 / +0.0 / -5.8 | 3.90 | 506 | 668 | 1859 |
| 3 | 5 | last value | 64.52 | 90.96 | 36.10 | 82.06 | R − C, this training | 3 | -8.90 | [-9.8, -8.0] | -9.6 / -6.4 / -10.7 | 2.27 | 433 | 1133 | 3527 |
| 3 | 5 | both right | 34.03 | 45.04 | 25.66 | 52.35 | R − C, this training | 3 | 7.31 | [6.1, 8.5] | +6.1 / +7.9 / +7.9 | 1.02 | 1371 | 809 | 3527 |
| 5 | 5 | last value | 62.02 | 91.75 | 27.61 | 79.16 | R − C, this training | 3 | -12.59 | [-13.3, -11.9] | -12.2 / -9.9 / -15.6 | 2.89 | 602 | 2225 | 6000 |
| 5 | 5 | both right | 30.86 | 42.72 | 18.39 | 47.29 | R − C, this training | 3 | 4.57 | [3.6, 5.4] | +3.4 / +6.8 / +3.5 | 1.91 | 2161 | 1580 | 6000 |

## Does an update remove the value that it replaces?

A test-time intervention from `recall.removal`, for the arms of both trainings. The last event changes the asked fact, for the first time or after four other changes of it. The update of this transition then comes from a twin document in which the fact had another value right before. An update that removes the old value now removes a wrong one, and the real one comes back. If the update only adds the new value, nothing changes.

| training | arm | seeds | changes of the fact | own update: last value | own update: the one before it | update of the twin: last value | update of the twin: the one before it | the one before it comes back, points | 95% CI | per seed |
|---|---|---|---|---|---|---|---|---|---|---|
| first | C | 3 | 1 | 70.7 [70.1, 71.4] | 11.8 [11.3, 12.2] | 70.5 [69.8, 71.1] | 0.0 [0.0, 0.1] | -11.72 | [-12.2, -11.2] | -12.3 / -8.2 / -14.7 |
| first | C | 3 | 5 | 62.0 [61.3, 62.7] | 12.0 [11.5, 12.6] | 61.6 [60.9, 62.3] | 0.0 [0.0, 0.0] | -12.02 | [-12.5, -11.5] | -11.4 / -12.2 / -12.5 |
| first | R | 3 | 1 | 71.1 [70.5, 71.8] | 14.8 [14.2, 15.3] | 72.0 [71.4, 72.7] | 13.4 [12.9, 13.9] | -1.32 | [-1.6, -1.1] | -1.5 / -1.4 / -1.1 |
| first | R | 3 | 5 | 27.6 [26.9, 28.4] | 15.7 [15.1, 16.3] | 28.4 [27.7, 29.2] | 14.2 [13.6, 14.8] | -1.55 | [-1.8, -1.3] | -1.6 / -2.1 / -0.9 |
| first | StepDecay | 3 | 1 | 71.9 [71.3, 72.6] | 12.2 [11.7, 12.7] | 74.9 [74.3, 75.5] | 0.0 [0.0, 0.1] | -12.16 | [-12.7, -11.7] | -13.6 / -11.2 / -11.7 |
| first | StepDecay | 3 | 5 | 54.4 [53.7, 55.2] | 14.3 [13.8, 14.9] | 58.1 [57.4, 58.9] | 0.1 [0.0, 0.1] | -14.26 | [-14.8, -13.7] | -13.3 / -14.5 / -15.0 |
| this one | C | 3 | 1 | 84.1 [83.6, 84.6] | 6.9 [6.5, 7.2] | 84.0 [83.4, 84.5] | 0.0 [0.0, 0.0] | -6.84 | [-7.2, -6.5] | -7.5 / -6.0 / -6.9 |
| this one | C | 3 | 5 | 91.8 [91.4, 92.2] | 4.3 [4.0, 4.6] | 91.7 [91.3, 92.1] | 0.0 [0.0, 0.0] | -4.28 | [-4.6, -4.0] | -4.0 / -4.6 / -4.2 |
| this one | R | 3 | 1 | 85.8 [85.3, 86.3] | 7.3 [6.9, 7.7] | 86.2 [85.7, 86.7] | 6.7 [6.4, 7.1] | -0.57 | [-0.8, -0.4] | -0.2 / -0.6 / -0.9 |
| this one | R | 3 | 5 | 79.2 [78.5, 79.8] | 6.6 [6.2, 7.0] | 79.3 [78.6, 80.0] | 6.4 [6.0, 6.8] | -0.23 | [-0.4, -0.1] | -0.4 / -0.3 / -0.0 |

## Does the loudest update win?

A test-time intervention from `recall.removal`. In R the final state is the first one plus all updates. After five changes to one fact, single updates are scaled in this sum. Percent of all answers about the changed fact, and beside them the untouched one. The size is the root mean square of what an update has special to the document. 1.45 is the ratio of the last sizes after the two trainings, measured on validation documents at seeds 17 and 29, and 0.69 its inverse.

| training | arm | seeds | sum of the updates | value of change 1 | value of change 2 | value of change 3 | value of change 4 | value of change 5 | value in the document | none of these | untouched fact right | size of updates 1 to 5, document part |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| first | R | 3 | as trained | 11.18 | 11.92 | 12.93 | 15.74 | 27.64 | 5.35 | 15.24 | 63.48 | 8.3 / 7.0 / 7.2 / 7.8 / 9.3 |
| first | R | 3 | last update × 1.45 | 4.71 | 4.88 | 5.21 | 5.62 | 69.69 | 2.37 | 7.52 | 60.13 | – |
| first | R | 3 | last update × 0.69 | 14.22 | 15.71 | 17.03 | 21.03 | 7.29 | 6.79 | 17.92 | 64.18 | – |
| first | R | 3 | third update × 2 | 1.96 | 1.92 | 81.78 | 2.80 | 5.49 | 1.03 | 5.01 | 57.18 | – |
| this one | R | 3 | as trained | 1.89 | 2.36 | 4.23 | 6.62 | 79.17 | 1.64 | 4.08 | 60.22 | 9.0 / 7.3 / 7.9 / 8.4 / 13.9 |
| this one | R | 3 | last update × 1.45 | 0.04 | 0.12 | 0.23 | 0.32 | 98.96 | 0.06 | 0.27 | 56.07 | – |
| this one | R | 3 | last update × 0.69 | 6.09 | 7.74 | 13.42 | 21.26 | 33.32 | 5.69 | 12.48 | 62.07 | – |
| this one | R | 3 | third update × 2 | 0.63 | 0.81 | 62.87 | 2.32 | 30.41 | 0.51 | 2.46 | 55.56 | – |

## Rates by the number of changes

Always 6 slots, so five transitions. Every change hits a fact of its own at a transition of its own, and with five changes no transition is quiet. Mean over the loads 6, 8, 16. Kept: a fact that never changes is right. Changed: one changed fact has its new value. These two facts and this change are the same in every row. Old value: the changed fact is answered as before. All facts: the share of the whole document that is right.

| access | arm | seeds | changes | kept | changed | old value | both right | all facts | both right, per seed | both right with the memory of another document |
|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 0, not trained | 56.8 [56.1, 57.5] | – | – | – | 57.0 [56.7, 57.2] | – | – |
| state | C | 3 | 1 | 54.1 [53.4, 54.7] | 60.2 [59.4, 61.0] | 16.2 [15.7, 16.8] | 34.0 [33.4, 34.7] | 54.6 [54.4, 54.9] | 33.8 / 35.9 / 32.4 | – |
| state | C | 3 | 2 | 50.3 [49.6, 50.9] | 60.5 [59.7, 61.3] | 14.2 [13.6, 14.7] | 31.3 [30.6, 32.0] | 52.1 [51.8, 52.4] | 30.9 / 32.6 / 30.5 | – |
| state | C | 3 | 3 | 46.7 [46.0, 47.3] | 59.5 [58.7, 60.3] | 12.2 [11.7, 12.7] | 28.5 [27.9, 29.2] | 50.0 [49.8, 50.3] | 28.4 / 29.8 / 27.3 | – |
| state | C | 3 | 5 | 38.7 [38.0, 39.4] | 55.0 [54.1, 55.8] | 9.5 [9.1, 10.0] | 21.8 [21.2, 22.4] | 46.6 [46.2, 46.9] | 21.9 / 22.7 / 21.0 | 0.00 |
| state | R | 3 | 0, not trained | 72.7 [72.1, 73.3] | – | – | – | 73.1 [72.9, 73.3] | – | – |
| state | R | 3 | 1 | 70.2 [69.6, 70.8] | 62.6 [61.8, 63.3] | 20.6 [20.0, 21.3] | 46.6 [45.9, 47.3] | 69.5 [69.3, 69.8] | 43.9 / 49.8 / 46.0 | – |
| state | R | 3 | 2 | 66.5 [65.8, 67.1] | 63.8 [63.0, 64.6] | 18.4 [17.8, 19.0] | 44.8 [44.1, 45.5] | 65.7 [65.4, 66.0] | 42.4 / 48.2 / 43.8 | – |
| state | R | 3 | 3 | 62.2 [61.5, 62.9] | 63.1 [62.3, 63.8] | 17.2 [16.6, 17.8] | 41.1 [40.4, 41.8] | 62.4 [62.1, 62.7] | 38.8 / 44.3 / 40.3 | – |
| state | R | 3 | 5 | 54.6 [53.8, 55.2] | 58.0 [57.2, 58.8] | 15.9 [15.3, 16.4] | 33.0 [32.3, 33.7] | 55.7 [55.4, 56.1] | 30.5 / 35.7 / 32.7 | 0.01 |

## Paired differences

| access | difference | rate | changes | seeds | points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | kept | 1 | 3 | 16.11 | [15.3, 16.9] | +14.6 / +16.3 / +17.4 | 1.40 | 2898 | 850 | 6000 |
| state | R − C | kept | 2 | 3 | 16.18 | [15.4, 17.0] | +15.0 / +16.5 / +17.0 | 1.04 | 2919 | 874 | 6000 |
| state | R − C | kept | 3 | 3 | 15.55 | [14.7, 16.4] | +14.2 / +15.9 / +16.6 | 1.26 | 2857 | 921 | 6000 |
| state | R − C | kept | 5 | 3 | 15.84 | [15.0, 16.7] | +13.1 / +18.2 / +16.2 | 2.57 | 2893 | 913 | 6000 |
| state | R − C | kept | from 1 to 5 | 3 | -0.26 | [-1.2, 0.6] | -1.5 / +1.9 / -1.1 | 1.85 | 1803 | 1835 | 6000 |
| state | R − C | changed | 1 | 3 | 2.33 | [1.5, 3.2] | +0.2 / +3.9 / +2.9 | 1.95 | 1962 | 1625 | 6000 |
| state | R − C | changed | 2 | 3 | 3.28 | [2.5, 4.1] | +1.3 / +5.9 / +2.6 | 2.39 | 1935 | 1486 | 6000 |
| state | R − C | changed | 3 | 3 | 3.52 | [2.7, 4.4] | +0.9 / +6.8 / +2.9 | 3.04 | 1942 | 1488 | 6000 |
| state | R − C | changed | 5 | 3 | 3.04 | [2.2, 3.9] | +2.3 / +3.7 / +3.2 | 0.73 | 1867 | 1495 | 6000 |
| state | R − C | changed | from 1 to 5 | 3 | 0.71 | [-0.2, 1.6] | +2.1 / -0.2 / +0.3 | 1.22 | 1846 | 1766 | 6000 |
| state | R − C | old value | 1 | 3 | 4.41 | [3.7, 5.2] | +5.1 / +3.5 / +4.6 | 0.80 | 1819 | 1214 | 6000 |
| state | R − C | old value | 2 | 3 | 4.24 | [3.6, 4.9] | +4.9 / +2.6 / +5.2 | 1.39 | 1673 | 1114 | 6000 |
| state | R − C | old value | 3 | 3 | 5.03 | [4.4, 5.7] | +5.4 / +3.7 / +6.0 | 1.18 | 1694 | 984 | 6000 |
| state | R − C | old value | 5 | 3 | 6.37 | [5.7, 7.0] | +6.3 / +6.2 / +6.6 | 0.21 | 1678 | 774 | 6000 |
| state | R − C | old value | from 1 to 5 | 3 | 1.97 | [1.2, 2.7] | +1.2 / +2.7 / +2.0 | 0.74 | 1572 | 1355 | 6000 |
| state | R − C | both right | 1 | 3 | 12.57 | [11.7, 13.4] | +10.1 / +14.0 / +13.6 | 2.14 | 2555 | 1043 | 6000 |
| state | R − C | both right | 2 | 3 | 13.50 | [12.7, 14.3] | +11.5 / +15.7 / +13.3 | 2.09 | 2622 | 968 | 6000 |
| state | R − C | both right | 3 | 3 | 12.59 | [11.8, 13.4] | +10.4 / +14.4 / +13.0 | 2.04 | 2550 | 960 | 6000 |
| state | R − C | both right | 5 | 3 | 11.16 | [10.4, 11.9] | +8.6 / +13.1 / +11.8 | 2.30 | 2359 | 909 | 6000 |
| state | R − C | both right | from 1 to 5 | 3 | -1.41 | [-2.3, -0.5] | -1.5 / -0.9 / -1.9 | 0.51 | 1705 | 1836 | 6000 |
| state | R − C | all facts | 1 | 3 | 14.91 | [14.6, 15.2] | +13.7 / +15.6 / +15.4 | 1.06 | 5155 | 522 | 6000 |
| state | R − C | all facts | 2 | 3 | 13.60 | [13.3, 13.9] | +12.3 / +14.7 / +13.9 | 1.21 | 4912 | 697 | 6000 |
| state | R − C | all facts | 3 | 3 | 12.34 | [12.0, 12.7] | +10.8 / +13.7 / +12.5 | 1.44 | 4690 | 923 | 6000 |
| state | R − C | all facts | 5 | 3 | 9.15 | [8.7, 9.6] | +7.0 / +10.9 / +9.6 | 1.98 | 3938 | 1460 | 6000 |
| state | R − C | all facts | from 1 to 5 | 3 | -5.75 | [-6.2, -5.3] | -6.7 / -4.7 / -5.8 | 0.99 | 2020 | 3578 | 6000 |

## Five changes: right answers by the time of the change

What changed at transition 5 has passed through no further transition, what changed at transition 1 through four, and what never changed through all five. Last column: the same change alone, on the documents where it is the one that every world has.

| access | arm | seeds | changed at transition | right | old value | right, if it is the only change |
|---|---|---|---|---|---|---|
| state | C | 3 | never | 38.7 [38.0, 39.4] | – | – |
| state | C | 3 | 1 | 28.8 [28.2, 29.4] | 14.37 | 42.5 [41.0, 44.0] |
| state | C | 3 | 2 | 38.3 [37.6, 38.9] | 11.98 | 50.4 [48.8, 51.9] |
| state | C | 3 | 3 | 49.6 [48.8, 50.3] | 10.59 | 57.1 [55.6, 58.7] |
| state | C | 3 | 4 | 66.2 [65.6, 66.9] | 7.63 | 67.0 [65.4, 68.6] |
| state | C | 3 | 5 | 90.7 [90.2, 91.1] | 2.87 | 84.1 [82.9, 85.3] |
| state | R | 3 | never | 54.6 [53.8, 55.2] | – | – |
| state | R | 3 | 1 | 38.8 [38.1, 39.5] | 23.81 | 47.3 [45.8, 48.7] |
| state | R | 3 | 2 | 44.3 [43.6, 45.0] | 21.52 | 47.3 [45.8, 48.9] |
| state | R | 3 | 3 | 55.3 [54.6, 56.1] | 16.18 | 59.0 [57.6, 60.4] |
| state | R | 3 | 4 | 61.6 [60.9, 62.3] | 13.56 | 73.5 [72.1, 74.8] |
| state | R | 3 | 5 | 89.7 [89.3, 90.2] | 3.97 | 85.7 [84.6, 86.8] |

## Differences by the time of the change, five changes

| access | difference | changed at transition | seeds | points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents |
|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | never | 3 | 15.84 | [15.0, 16.7] | +13.1 / +18.2 / +16.2 | 2.57 | 2893 | 913 | 6000 |
| state | R − C | 1 | 3 | 9.97 | [9.2, 10.8] | +10.5 / +9.7 / +9.7 | 0.50 | 2309 | 1069 | 6000 |
| state | R − C | 2 | 3 | 6.01 | [5.1, 6.9] | +0.6 / +8.1 / +9.3 | 4.71 | 2242 | 1472 | 6000 |
| state | R − C | 3 | 3 | 5.76 | [4.9, 6.7] | +2.5 / +9.1 / +5.7 | 3.34 | 2267 | 1544 | 6000 |
| state | R − C | 4 | 3 | -4.67 | [-5.6, -3.8] | -6.2 / -7.5 / -0.3 | 3.83 | 1597 | 2127 | 6000 |
| state | R − C | 5 | 3 | -0.94 | [-1.5, -0.4] | -0.4 / +0.3 / -2.7 | 1.58 | 1016 | 1167 | 6000 |

## One fact changed again and again

All changes hit the same fact. Earlier value: any that it had before. Last column: the same last change, but the earlier ones hit other facts.

| access | arm | seeds | changes | last value | earlier value | kept | both right | last value, earlier changes on other facts |
|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 2 | 75.3 [74.6, 76.0] | 12.3 [11.9, 12.8] | 51.7 [51.0, 52.3] | 39.5 [38.8, 40.2] | 73.8 [73.1, 74.5] |
| state | C | 3 | 3 | 84.0 [83.4, 84.6] | 9.6 [9.2, 10.1] | 49.6 [48.9, 50.3] | 41.9 [41.2, 42.6] | 81.8 [81.2, 82.4] |
| state | C | 3 | 5 | 91.8 [91.3, 92.2] | 6.0 [5.7, 6.4] | 46.4 [45.7, 47.1] | 42.7 [42.0, 43.4] | 90.7 [90.2, 91.1] |
| state | R | 3 | 2 | 66.2 [65.4, 67.0] | 22.5 [21.8, 23.2] | 67.8 [67.2, 68.4] | 45.7 [45.0, 46.5] | 77.5 [76.8, 78.1] |
| state | R | 3 | 3 | 67.8 [67.0, 68.6] | 24.1 [23.4, 24.8] | 65.2 [64.5, 65.8] | 44.1 [43.4, 44.9] | 83.5 [82.9, 84.1] |
| state | R | 3 | 5 | 79.2 [78.5, 79.8] | 16.8 [16.2, 17.4] | 60.2 [59.5, 60.8] | 47.3 [46.5, 48.0] | 89.7 [89.3, 90.2] |

## Differences if one fact changes again and again

| access | difference | changes | rate | seeds | points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | 2 | last value | 3 | -9.16 | [-10.0, -8.3] | -12.7 / -4.1 / -10.7 | 4.53 | 1156 | 2243 | 6000 |
| state | R − C | 2 | earlier value | 3 | 10.13 | [9.4, 10.9] | +11.1 / +7.2 / +12.1 | 2.58 | 2078 | 800 | 6000 |
| state | R − C | 2 | kept | 3 | 16.13 | [15.3, 17.0] | +14.9 / +16.3 / +17.2 | 1.13 | 2919 | 859 | 6000 |
| state | R − C | 2 | both right | 3 | 6.20 | [5.3, 7.1] | +3.5 / +9.2 / +5.9 | 2.89 | 2237 | 1425 | 6000 |
| state | R − C | 3 | last value | 3 | -16.18 | [-17.0, -15.3] | -18.0 / -13.0 / -17.5 | 2.76 | 709 | 2639 | 6000 |
| state | R − C | 3 | earlier value | 3 | 14.48 | [13.8, 15.2] | +14.3 / +12.8 / +16.3 | 1.77 | 2350 | 527 | 6000 |
| state | R − C | 3 | kept | 3 | 15.57 | [14.7, 16.4] | +14.4 / +15.8 / +16.6 | 1.13 | 2887 | 895 | 6000 |
| state | R − C | 3 | both right | 3 | 2.25 | [1.3, 3.1] | +0.8 / +3.9 / +2.1 | 1.56 | 2022 | 1696 | 6000 |
| state | R − C | 5 | last value | 3 | -12.59 | [-13.3, -11.9] | -12.2 / -9.9 / -15.6 | 2.89 | 602 | 2225 | 6000 |
| state | R − C | 5 | earlier value | 3 | 10.74 | [10.1, 11.4] | +10.3 / +8.2 / +13.7 | 2.79 | 1962 | 501 | 6000 |
| state | R − C | 5 | kept | 3 | 13.81 | [13.0, 14.7] | +12.0 / +14.8 / +14.7 | 1.54 | 2753 | 993 | 6000 |
| state | R − C | 5 | both right | 3 | 4.57 | [3.6, 5.4] | +3.4 / +6.8 / +3.5 | 1.91 | 2161 | 1580 | 6000 |

## One fact changed again and again: which of its values is the answer?

Percent of all answers.

| access | arm | seeds | changes | last value | 1 before it | 2 before it | 3 before it | 4 before it | value in the document | none of these |
|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 2 | 75.34 | 7.11 | – | – | – | 5.24 | 12.31 |
| state | C | 3 | 3 | 83.98 | 6.27 | 1.61 | – | – | 1.73 | 6.41 |
| state | C | 3 | 5 | 91.75 | 4.30 | 0.87 | 0.33 | 0.21 | 0.33 | 2.22 |
| state | R | 3 | 2 | 66.18 | 13.29 | – | – | – | 9.19 | 11.33 |
| state | R | 3 | 3 | 67.80 | 13.44 | 5.65 | – | – | 5.00 | 8.11 |
| state | R | 3 | 5 | 79.16 | 6.61 | 4.25 | 2.37 | 1.90 | 1.64 | 4.07 |

## What the wrong answers are

Percent of all answers.

| access | arm | seeds | changes | untouched fact: right | untouched fact: value of another change | untouched fact: another value of the document | untouched fact: anything else | changed fact: right | changed fact: its old value | changed fact: value of another change | changed fact: another value of the document | changed fact: anything else |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 1 | 54.08 | 6.01 | 28.77 | 11.14 | 60.22 | 16.23 | 0.00 | 14.58 | 8.97 |
| state | C | 3 | 5 | 38.71 | 31.41 | 16.40 | 13.48 | 54.99 | 9.51 | 17.67 | 8.29 | 9.54 |
| state | R | 3 | 1 | 70.18 | 4.12 | 23.29 | 2.41 | 62.56 | 20.64 | 0.00 | 14.26 | 2.55 |
| state | R | 3 | 5 | 54.55 | 25.01 | 16.45 | 3.99 | 58.03 | 15.88 | 12.73 | 9.56 | 3.81 |

## Weights of one rule run with another

The trained weights stay, only the carry changes at test time.

| access | arm | seeds | run with the rule of | both right, changes: 1 | both right, changes: 2 | both right, changes: 3 | both right, changes: 5 | kept, changes: 5 | changed, changes: 5 | old value, changes: 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 3 | R | 1.79 | 1.86 | 1.86 | 2.07 | 63.01 | 2.90 | 59.54 |
| state | R | 3 | C | 0.10 | 0.07 | 0.02 | 0.03 | 0.16 | 14.47 | 0.11 |

## One update that knows nothing about the document

A test-time intervention with five changes. The update of one transition is replaced by its mean over the documents of the batch. If an update writes only its own change, only that fact is lost and its old value comes back.

| access | arm | seeds | mean update used | its fact: new value | its fact: old value | other changed facts right | untouched fact right |
|---|---|---|---|---|---|---|---|
| state | C | 3 | nowhere, as trained | 54.72 | 9.49 | 54.72 | 38.71 |
| state | C | 3 | at transition 1 | 0.23 | 0.37 | 62.75 | 0.25 |
| state | C | 3 | at transition 2 | 0.27 | 0.19 | 54.26 | 0.29 |
| state | C | 3 | at transition 3 | 0.32 | 0.26 | 41.36 | 0.34 |
| state | C | 3 | at transition 4 | 0.35 | 0.37 | 23.51 | 0.42 |
| state | C | 3 | at transition 5 | 0.52 | 0.43 | 0.47 | 0.54 |
| state | R | 3 | nowhere, as trained | 57.94 | 15.81 | 57.94 | 54.55 |
| state | R | 3 | at transition 1 | 0.03 | 48.96 | 76.12 | 47.59 |
| state | R | 3 | at transition 2 | 0.04 | 57.35 | 62.74 | 57.10 |
| state | R | 3 | at transition 3 | 0.01 | 58.04 | 60.58 | 57.92 |
| state | R | 3 | at transition 4 | 0.02 | 58.55 | 59.74 | 58.04 |
| state | R | 3 | at transition 5 | 0.03 | 61.12 | 55.59 | 60.38 |

## What do the transitions do to the part of the state that is special to the document?

That part is the difference from the mean over the batch. The cosine compares it with the one in slot 1. The size of the update is relative to the part that is already in the state: near 0 it leaves the memory alone. For C the update is the whole next state. Medians over documents, K=6.

| changes | access | arm | seeds | cosine with slot 1, at slots 2 to 6 | size of the update, after slots 1 to 5 |
|---|---|---|---|---|---|
| 5 | state | C | 3 | 0.68 / 0.62 / 0.55 / 0.50 / 0.44 | 2.17 / 0.96 / 1.03 / 1.03 / 1.02 |
| 5 | state | R | 3 | 0.91 / 0.85 / 0.80 / 0.75 / 0.68 | 0.60 / 0.38 / 0.38 / 0.37 / 0.45 |
| 1 | state | C | 3 | 0.72 / 0.68 / 0.64 / 0.60 / 0.56 | 2.34 / 0.96 / 1.03 / 1.07 / 1.07 |
| 1 | state | R | 3 | 0.94 / 0.91 / 0.87 / 0.85 / 0.81 | 0.52 / 0.13 / 0.13 / 0.14 / 0.23 |

## Runs

| access | arm | seed | status | precision | device | commit | validation score by epoch | chosen epoch | updates | hours | peak memory, GB | five changes to one fact, by epoch: both right | five changes to one fact, by epoch: last value |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | a7f8d40 | 19.2 / 23.9 / 27.5 | 3 | 4689 | 0.55 | 7.90 | 34.3 / 38.6 / 44.9 | 89.3 / 90.2 / 93.8 |
| state | C | 29 | done | bf16 | NVIDIA GeForce RTX 4090 | a7f8d40 | 22.8 / 26.5 / 29.6 | 3 | 4689 | 0.55 | 7.90 | 38.3 / 39.3 / 45.0 | 92.7 / 90.5 / 91.6 |
| state | C | 43 | done | fp32 | Tesla V100S-PCIE-32GB | a7f8d40 | 18.4 / 23.9 / 27.3 | 3 | 4689 | 1.12 | 9.60 | 34.3 / 38.1 / 41.8 | 89.9 / 91.5 / 91.5 |
| state | R | 17 | done | bf16 | NVIDIA GeForce RTX 4090 | a7f8d40 | 29.6 / 37.0 / 38.7 | 3 | 4689 | 0.55 | 7.90 | 42.6 / 45.5 / 46.9 | 72.8 / 77.4 / 80.2 |
| state | R | 29 | done | bf16 | NVIDIA GeForce RTX 4090 | a7f8d40 | 35.5 / 38.1 / 43.0 | 3 | 4689 | 0.55 | 7.90 | 40.9 / 46.1 / 50.3 | 68.4 / 76.3 / 81.8 |
| state | R | 43 | done | fp32 | Tesla V100S-PCIE-32GB | a7f8d40 | 27.6 / 32.5 / 39.5 | 3 | 4689 | 1.12 | 9.60 | 36.9 / 43.1 / 45.5 | 67.5 / 73.1 / 78.5 |

Further files: [by_load.csv](by_load.csv), [motion.csv](motion.csv), [predictions.csv.gz](predictions.csv.gz). Every table above is also a CSV file.
