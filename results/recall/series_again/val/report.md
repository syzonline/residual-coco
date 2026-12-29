# Several facts changed in a row, trained with more changes to one fact: validation set

6 of 6 planned runs are scored, on 1,500 documents. Built by `python -m recall.analyze --study series_again --split val` from saved predictions. Intervals are 95% bootstrap intervals over documents within each load. They do not include the spread between seeds, which is listed separately.

![figure](figure.png)

## This training against the first one

The same arms, seeds and documents after the training of [`series`](../../series/val/report.md), where 19% of the documents changed one fact again and again and 2% of the questions asked for such a fact. Here it is 50% and 12.5%. Points: this training minus the first one. In the rows `R − C` they show how far the difference between the arms has moved.

| arm | changes | they hit | rate | first training | this training | seeds | points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C | 1 | different facts | changed | 62.96 | 59.69 | 3 | -3.27 | [-5.0, -1.6] | -5.0 / -7.5 / +2.7 | 5.28 | 388 | 490 | 1500 |
| C | 1 | different facts | kept | 54.69 | 53.78 | 3 | -0.91 | [-2.5, 0.7] | +0.3 / -0.3 / -2.8 | 1.66 | 410 | 443 | 1500 |
| C | 1 | different facts | both right | 37.13 | 33.69 | 3 | -3.44 | [-5.1, -1.8] | -4.9 / -5.4 / -0.1 | 2.94 | 370 | 467 | 1500 |
| C | 2 | different facts | changed | 62.18 | 59.89 | 3 | -2.29 | [-4.0, -0.6] | -3.9 / -6.5 / +3.5 | 5.20 | 422 | 485 | 1500 |
| C | 2 | different facts | kept | 50.71 | 50.73 | 3 | 0.02 | [-1.6, 1.6] | +0.9 / +0.7 / -1.5 | 1.35 | 438 | 430 | 1500 |
| C | 2 | different facts | both right | 33.96 | 31.02 | 3 | -2.93 | [-4.5, -1.3] | -3.9 / -4.4 / -0.5 | 2.10 | 358 | 451 | 1500 |
| C | 3 | different facts | changed | 61.31 | 58.40 | 3 | -2.91 | [-4.6, -1.2] | -3.3 / -6.9 / +1.5 | 4.21 | 386 | 482 | 1500 |
| C | 3 | different facts | kept | 46.42 | 46.40 | 3 | -0.02 | [-1.6, 1.6] | +0.5 / +1.9 / -2.5 | 2.24 | 422 | 434 | 1500 |
| C | 3 | different facts | both right | 30.13 | 27.64 | 3 | -2.49 | [-4.1, -0.9] | -2.6 / -2.7 / -2.2 | 0.25 | 343 | 416 | 1500 |
| C | 5 | different facts | changed | 57.53 | 53.42 | 3 | -4.11 | [-5.8, -2.5] | -6.0 / -5.7 / -0.6 | 3.04 | 348 | 494 | 1500 |
| C | 5 | different facts | kept | 35.76 | 38.36 | 3 | 2.60 | [1.1, 4.2] | +2.5 / +5.0 / +0.3 | 2.37 | 447 | 372 | 1500 |
| C | 5 | different facts | both right | 20.89 | 20.22 | 3 | -0.67 | [-2.0, 0.7] | -1.2 / +0.1 / -0.9 | 0.66 | 326 | 344 | 1500 |
| C | 2 | one fact | last value | 58.62 | 76.29 | 3 | 17.67 | [16.0, 19.3] | +16.6 / +14.1 / +22.3 | 4.24 | 741 | 186 | 1500 |
| C | 2 | one fact | kept | 52.42 | 52.16 | 3 | -0.27 | [-1.9, 1.4] | +1.8 / +0.2 / -2.8 | 2.34 | 423 | 446 | 1500 |
| C | 2 | one fact | both right | 32.96 | 40.33 | 3 | 7.38 | [5.8, 9.0] | +8.1 / +5.8 / +8.2 | 1.37 | 538 | 291 | 1500 |
| C | 3 | one fact | last value | 60.84 | 85.20 | 3 | 24.36 | [22.8, 25.9] | +23.3 / +21.2 / +28.6 | 3.82 | 853 | 108 | 1500 |
| C | 3 | one fact | kept | 50.58 | 50.04 | 3 | -0.53 | [-2.1, 1.0] | +0.7 / +0.8 / -3.1 | 2.25 | 409 | 423 | 1500 |
| C | 3 | one fact | both right | 32.33 | 42.67 | 3 | 10.33 | [8.7, 12.0] | +10.0 / +9.9 / +11.1 | 0.70 | 620 | 275 | 1500 |
| C | 5 | one fact | last value | 63.00 | 92.31 | 3 | 29.31 | [27.8, 30.8] | +29.5 / +23.9 / +34.5 | 5.27 | 942 | 58 | 1500 |
| C | 5 | one fact | kept | 46.60 | 47.07 | 3 | 0.47 | [-1.1, 2.0] | +1.1 / +1.4 / -1.1 | 1.39 | 426 | 400 | 1500 |
| C | 5 | one fact | both right | 30.69 | 43.98 | 3 | 13.29 | [11.7, 14.9] | +13.1 / +12.7 / +14.1 | 0.69 | 663 | 228 | 1500 |
| R | 1 | different facts | changed | 67.20 | 61.40 | 3 | -5.80 | [-7.5, -4.1] | -3.5 / -4.7 / -9.3 | 3.06 | 344 | 512 | 1500 |
| R | 1 | different facts | kept | 71.42 | 70.27 | 3 | -1.16 | [-2.6, 0.3] | -0.5 / -0.5 / -2.5 | 1.14 | 351 | 403 | 1500 |
| R | 1 | different facts | both right | 51.00 | 45.56 | 3 | -5.44 | [-7.1, -3.8] | -4.5 / -4.3 / -7.5 | 1.81 | 345 | 522 | 1500 |
| R | 2 | different facts | changed | 67.00 | 63.76 | 3 | -3.24 | [-5.0, -1.5] | -1.7 / -0.9 / -7.1 | 3.40 | 390 | 484 | 1500 |
| R | 2 | different facts | kept | 68.11 | 65.53 | 3 | -2.58 | [-4.1, -1.0] | -1.5 / -1.0 / -5.3 | 2.34 | 362 | 443 | 1500 |
| R | 2 | different facts | both right | 48.38 | 43.62 | 3 | -4.76 | [-6.5, -3.1] | -3.7 / -2.5 / -8.1 | 2.94 | 357 | 522 | 1500 |
| R | 3 | different facts | changed | 66.82 | 62.73 | 3 | -4.09 | [-5.8, -2.4] | -3.0 / -2.9 / -6.3 | 1.94 | 354 | 487 | 1500 |
| R | 3 | different facts | kept | 64.96 | 61.40 | 3 | -3.56 | [-5.1, -2.0] | -2.1 / -2.6 / -5.9 | 2.07 | 366 | 480 | 1500 |
| R | 3 | different facts | both right | 45.80 | 40.13 | 3 | -5.67 | [-7.4, -3.9] | -4.4 / -4.3 / -8.3 | 2.25 | 363 | 530 | 1500 |
| R | 5 | different facts | changed | 63.02 | 58.11 | 3 | -4.91 | [-6.7, -3.2] | -2.9 / -6.7 / -5.1 | 1.90 | 370 | 529 | 1500 |
| R | 5 | different facts | kept | 56.07 | 54.09 | 3 | -1.98 | [-3.6, -0.3] | -2.0 / +1.1 / -5.0 | 3.03 | 395 | 445 | 1500 |
| R | 5 | different facts | both right | 36.80 | 32.31 | 3 | -4.49 | [-6.2, -2.9] | -3.3 / -3.2 / -7.0 | 2.17 | 356 | 499 | 1500 |
| R | 2 | one fact | last value | 43.04 | 68.44 | 3 | 25.40 | [23.6, 27.2] | +24.1 / +29.8 / +22.3 | 3.92 | 872 | 152 | 1500 |
| R | 2 | one fact | kept | 69.02 | 67.27 | 3 | -1.76 | [-3.2, -0.3] | -0.5 / -0.1 / -4.7 | 2.59 | 341 | 414 | 1500 |
| R | 2 | one fact | both right | 30.56 | 46.64 | 3 | 16.09 | [14.3, 17.8] | +15.9 / +19.9 / +12.5 | 3.67 | 704 | 228 | 1500 |
| R | 3 | one fact | last value | 34.51 | 69.16 | 3 | 34.64 | [32.9, 36.4] | +34.1 / +38.2 / +31.6 | 3.33 | 1046 | 97 | 1500 |
| R | 3 | one fact | kept | 67.78 | 64.93 | 3 | -2.84 | [-4.4, -1.3] | -2.3 / -1.9 / -4.4 | 1.36 | 346 | 464 | 1500 |
| R | 3 | one fact | both right | 23.82 | 44.76 | 3 | 20.93 | [19.2, 22.7] | +21.2 / +23.7 / +17.9 | 2.88 | 797 | 167 | 1500 |
| R | 5 | one fact | last value | 28.76 | 80.22 | 3 | 51.47 | [49.9, 53.0] | +53.1 / +54.4 / +46.9 | 3.98 | 1293 | 14 | 1500 |
| R | 5 | one fact | kept | 63.40 | 59.60 | 3 | -3.80 | [-5.4, -2.2] | -2.6 / -1.8 / -7.0 | 2.80 | 355 | 484 | 1500 |
| R | 5 | one fact | both right | 18.76 | 47.51 | 3 | 28.76 | [27.2, 30.3] | +29.7 / +31.8 / +24.7 | 3.63 | 948 | 87 | 1500 |
| R − C | 1 | different facts | changed | 4.24 | 1.71 | 3 | -2.53 | [-4.8, -0.3] | +1.5 / +2.8 / -11.9 | 8.17 | 478 | 538 | 1500 |
| R − C | 1 | different facts | kept | 16.73 | 16.49 | 3 | -0.24 | [-2.4, 1.9] | -0.9 / -0.2 / +0.3 | 0.60 | 494 | 516 | 1500 |
| R − C | 1 | different facts | both right | 13.87 | 11.87 | 3 | -2.00 | [-4.3, 0.2] | +0.3 / +1.1 / -7.5 | 4.75 | 506 | 555 | 1500 |
| R − C | 2 | different facts | changed | 4.82 | 3.87 | 3 | -0.96 | [-3.2, 1.2] | +2.2 / +5.6 / -10.7 | 8.58 | 497 | 520 | 1500 |
| R − C | 2 | different facts | kept | 17.40 | 14.80 | 3 | -2.60 | [-4.8, -0.4] | -2.3 / -1.7 / -3.7 | 1.03 | 471 | 547 | 1500 |
| R − C | 2 | different facts | both right | 14.42 | 12.60 | 3 | -1.82 | [-4.1, 0.4] | +0.1 / +1.9 / -7.5 | 5.03 | 481 | 536 | 1500 |
| R − C | 3 | different facts | changed | 5.51 | 4.33 | 3 | -1.18 | [-3.4, 1.0] | +0.3 / +4.0 / -7.8 | 6.03 | 486 | 514 | 1500 |
| R − C | 3 | different facts | kept | 18.53 | 15.00 | 3 | -3.53 | [-5.7, -1.3] | -2.6 / -4.5 / -3.5 | 0.97 | 484 | 577 | 1500 |
| R − C | 3 | different facts | both right | 15.67 | 12.49 | 3 | -3.18 | [-5.4, -0.9] | -1.8 / -1.7 / -6.1 | 2.50 | 464 | 535 | 1500 |
| R − C | 5 | different facts | changed | 5.49 | 4.69 | 3 | -0.80 | [-3.0, 1.4] | +3.1 / -1.0 / -4.5 | 3.77 | 507 | 538 | 1500 |
| R − C | 5 | different facts | kept | 20.31 | 15.73 | 3 | -4.58 | [-6.8, -2.3] | -4.5 / -3.9 / -5.3 | 0.67 | 464 | 569 | 1500 |
| R − C | 5 | different facts | both right | 15.91 | 12.09 | 3 | -3.82 | [-5.9, -1.7] | -2.1 / -3.3 / -6.1 | 2.09 | 420 | 536 | 1500 |
| R − C | 2 | one fact | last value | -15.58 | -7.84 | 3 | 7.73 | [5.4, 10.0] | +7.5 / +15.7 / -0.1 | 7.90 | 615 | 436 | 1500 |
| R − C | 2 | one fact | kept | 16.60 | 15.11 | 3 | -1.49 | [-3.7, 0.6] | -2.3 / -0.3 / -1.9 | 1.07 | 491 | 540 | 1500 |
| R − C | 2 | one fact | both right | -2.40 | 6.31 | 3 | 8.71 | [6.3, 11.0] | +7.7 / +14.1 / +4.3 | 4.94 | 638 | 423 | 1500 |
| R − C | 3 | one fact | last value | -26.33 | -16.04 | 3 | 10.29 | [8.0, 12.5] | +10.9 / +17.0 / +3.0 | 7.02 | 672 | 382 | 1500 |
| R − C | 3 | one fact | kept | 17.20 | 14.89 | 3 | -2.31 | [-4.4, -0.2] | -3.0 / -2.7 / -1.3 | 0.92 | 461 | 551 | 1500 |
| R − C | 3 | one fact | both right | -8.51 | 2.09 | 3 | 10.60 | [8.4, 12.9] | +11.2 / +13.8 / +6.8 | 3.54 | 654 | 390 | 1500 |
| R − C | 5 | one fact | last value | -34.24 | -12.09 | 3 | 22.16 | [20.0, 24.3] | +23.5 / +30.5 / +12.5 | 9.08 | 840 | 260 | 1500 |
| R − C | 5 | one fact | kept | 16.80 | 12.53 | 3 | -4.27 | [-6.5, -2.1] | -3.7 / -3.2 / -5.9 | 1.41 | 442 | 562 | 1500 |
| R − C | 5 | one fact | both right | -11.93 | 3.53 | 3 | 15.47 | [13.3, 17.6] | +16.7 / +19.1 / +10.7 | 4.33 | 736 | 346 | 1500 |

## One fact changed again and again, by the transition of the last change

The last value, and with it the untouched fact, for the arms of both trainings. With five changes the last one always comes at transition 5. With two or three it can come earlier, and then quiet transitions follow.

| changes | last one at transition | rate | C, first training | C, this one | R, first training | R, this one | difference | seeds | points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 2 | last value | 51.81 | 52.25 | 39.74 | 42.36 | R − C, this training | 3 | -9.90 | [-16.0, -4.0] | -17.4 / -15.3 / +3.0 | 11.21 | 27 | 62 | 138 |
| 2 | 2 | both right | 30.34 | 29.26 | 28.10 | 31.11 | R − C, this training | 3 | 1.85 | [-3.7, 7.4] | -1.5 / -5.3 / +12.3 | 9.27 | 39 | 35 | 138 |
| 2 | 3 | last value | 54.32 | 64.57 | 37.87 | 50.69 | R − C, this training | 3 | -13.89 | [-18.0, -9.8] | -14.3 / -9.8 / -17.5 | 3.91 | 53 | 134 | 295 |
| 2 | 3 | both right | 28.15 | 37.15 | 28.53 | 35.35 | R − C, this training | 3 | -1.79 | [-5.9, 2.4] | -0.9 / +1.1 / -5.5 | 3.38 | 86 | 96 | 295 |
| 2 | 4 | last value | 53.98 | 73.57 | 40.75 | 64.52 | R − C, this training | 3 | -9.04 | [-12.2, -5.9] | -10.0 / -6.6 / -10.6 | 2.13 | 94 | 184 | 446 |
| 2 | 4 | both right | 32.54 | 38.71 | 29.31 | 44.21 | R − C, this training | 3 | 5.51 | [2.2, 8.8] | +4.3 / +5.9 / +6.3 | 1.10 | 166 | 117 | 446 |
| 2 | 5 | last value | 65.38 | 89.05 | 47.87 | 85.42 | R − C, this training | 3 | -3.64 | [-5.7, -1.6] | -5.6 / -1.5 / -3.8 | 2.09 | 102 | 151 | 621 |
| 2 | 5 | both right | 36.01 | 45.53 | 32.94 | 57.25 | R − C, this training | 3 | 11.72 | [9.0, 14.4] | +9.3 / +16.2 / +9.6 | 3.89 | 271 | 116 | 621 |
| 3 | 3 | last value | 55.05 | 68.11 | 27.74 | 39.00 | R − C, this training | 3 | -29.11 | [-35.3, -23.0] | -32.1 / -36.9 / -18.4 | 9.56 | 16 | 91 | 144 |
| 3 | 3 | both right | 26.22 | 33.58 | 18.73 | 25.45 | R − C, this training | 3 | -8.13 | [-13.6, -2.5] | -7.4 / -17.8 / +0.8 | 9.33 | 30 | 51 | 144 |
| 3 | 4 | last value | 53.59 | 77.70 | 29.63 | 49.72 | R − C, this training | 3 | -27.97 | [-31.4, -24.6] | -28.8 / -28.8 / -26.2 | 1.50 | 39 | 255 | 423 |
| 3 | 4 | both right | 30.26 | 38.69 | 21.12 | 33.57 | R − C, this training | 3 | -5.12 | [-8.6, -1.7] | -6.6 / -4.7 / -4.0 | 1.34 | 104 | 158 | 423 |
| 3 | 5 | last value | 64.99 | 91.22 | 37.79 | 82.60 | R − C, this training | 3 | -8.62 | [-10.3, -6.9] | -9.6 / -6.6 / -9.7 | 1.78 | 108 | 292 | 933 |
| 3 | 5 | both right | 34.22 | 45.92 | 25.84 | 52.87 | R − C, this training | 3 | 6.94 | [4.7, 9.1] | +7.2 / +7.7 / +6.0 | 0.86 | 370 | 222 | 933 |
| 5 | 5 | last value | 63.00 | 92.31 | 28.76 | 80.22 | R − C, this training | 3 | -12.09 | [-13.5, -10.7] | -13.7 / -9.6 / -13.0 | 2.18 | 150 | 548 | 1500 |
| 5 | 5 | both right | 30.69 | 43.98 | 18.76 | 47.51 | R − C, this training | 3 | 3.53 | [1.8, 5.3] | +1.9 / +5.1 / +3.7 | 1.60 | 533 | 402 | 1500 |

## Does an update remove the value that it replaces?

A test-time intervention from `recall.removal`, for the arms of both trainings. The last event changes the asked fact, for the first time or after four other changes of it. The update of this transition then comes from a twin document in which the fact had another value right before. An update that removes the old value now removes a wrong one, and the real one comes back. If the update only adds the new value, nothing changes.

| training | arm | seeds | changes of the fact | own update: last value | own update: the one before it | update of the twin: last value | update of the twin: the one before it | the one before it comes back, points | 95% CI | per seed |
|---|---|---|---|---|---|---|---|---|---|---|
| first | C | 3 | 1 | 70.9 [69.6, 72.2] | 12.2 [11.2, 13.1] | 70.5 [69.2, 71.7] | 0.0 [0.0, 0.1] | -12.13 | [-13.1, -11.2] | -12.1 / -7.7 / -16.6 |
| first | C | 3 | 5 | 63.0 [61.5, 64.5] | 11.7 [10.7, 12.8] | 63.2 [61.7, 64.6] | 0.0 [0.0, 0.1] | -11.71 | [-12.8, -10.7] | -10.6 / -10.7 / -13.8 |
| first | R | 3 | 1 | 71.2 [69.9, 72.5] | 14.5 [13.5, 15.6] | 72.4 [71.1, 73.7] | 13.1 [12.1, 14.1] | -1.40 | [-1.9, -0.9] | -0.9 / -1.9 / -1.4 |
| first | R | 3 | 5 | 28.8 [27.3, 30.3] | 16.2 [15.0, 17.4] | 29.2 [27.7, 30.7] | 14.4 [13.3, 15.5] | -1.80 | [-2.3, -1.4] | -1.3 / -2.2 / -1.9 |
| first | StepDecay | 3 | 1 | 73.0 [71.8, 74.3] | 12.1 [11.1, 13.1] | 75.5 [74.3, 76.7] | 0.0 [0.0, 0.1] | -12.07 | [-13.0, -11.1] | -12.7 / -11.0 / -12.5 |
| first | StepDecay | 3 | 5 | 55.4 [53.8, 56.9] | 13.8 [12.7, 14.9] | 59.3 [57.8, 60.7] | 0.2 [0.1, 0.4] | -13.60 | [-14.7, -12.5] | -12.3 / -14.5 / -14.0 |
| this one | C | 3 | 1 | 84.3 [83.2, 85.4] | 7.0 [6.3, 7.8] | 83.9 [82.8, 85.0] | 0.0 [0.0, 0.0] | -7.04 | [-7.8, -6.3] | -8.6 / -5.8 / -6.7 |
| this one | C | 3 | 5 | 92.3 [91.5, 93.1] | 4.2 [3.6, 4.8] | 93.0 [92.2, 93.7] | 0.0 [0.0, 0.1] | -4.16 | [-4.8, -3.6] | -3.7 / -4.5 / -4.3 |
| this one | R | 3 | 1 | 86.0 [85.0, 87.0] | 6.9 [6.2, 7.7] | 86.2 [85.2, 87.2] | 6.7 [6.0, 7.4] | -0.24 | [-0.6, 0.1] | +0.1 / -0.3 / -0.5 |
| this one | R | 3 | 5 | 80.2 [78.9, 81.4] | 6.8 [6.0, 7.6] | 80.0 [78.7, 81.2] | 6.7 [6.0, 7.5] | -0.07 | [-0.4, 0.3] | +0.1 / -0.3 / +0.1 |

## Does the loudest update win?

A test-time intervention from `recall.removal`. In R the final state is the first one plus all updates. After five changes to one fact, single updates are scaled in this sum. Percent of all answers about the changed fact, and beside them the untouched one. The size is the root mean square of what an update has special to the document. 1.45 is the ratio of the last sizes after the two trainings, measured on validation documents at seeds 17 and 29, and 0.69 its inverse.

| training | arm | seeds | sum of the updates | value of change 1 | value of change 2 | value of change 3 | value of change 4 | value of change 5 | value in the document | none of these | untouched fact right | size of updates 1 to 5, document part |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| first | R | 3 | as trained | 10.51 | 11.98 | 12.27 | 16.22 | 28.80 | 5.31 | 14.91 | 63.42 | 8.3 / 7.0 / 7.2 / 7.8 / 9.3 |
| first | R | 3 | last update × 1.45 | 4.67 | 4.89 | 4.40 | 6.24 | 69.44 | 2.44 | 7.91 | 59.13 | – |
| first | R | 3 | last update × 0.69 | 13.13 | 16.13 | 16.89 | 21.89 | 8.24 | 6.24 | 17.47 | 63.44 | – |
| first | R | 3 | third update × 2 | 1.76 | 2.44 | 80.16 | 3.02 | 6.13 | 1.22 | 5.27 | 56.67 | – |
| this one | R | 3 | as trained | 1.53 | 2.11 | 3.69 | 6.78 | 80.18 | 1.76 | 3.96 | 59.62 | 9.0 / 7.3 / 7.9 / 8.4 / 14.0 |
| this one | R | 3 | last update × 1.45 | 0.04 | 0.09 | 0.20 | 0.29 | 99.00 | 0.11 | 0.27 | 54.96 | – |
| this one | R | 3 | last update × 0.69 | 5.89 | 7.64 | 12.80 | 20.98 | 34.00 | 5.89 | 12.80 | 61.80 | – |
| this one | R | 3 | third update × 2 | 0.53 | 0.56 | 61.87 | 2.36 | 31.22 | 0.62 | 2.84 | 54.69 | – |

## Rates by the number of changes

Always 6 slots, so five transitions. Every change hits a fact of its own at a transition of its own, and with five changes no transition is quiet. Mean over the loads 6, 8, 16. Kept: a fact that never changes is right. Changed: one changed fact has its new value. These two facts and this change are the same in every row. Old value: the changed fact is answered as before. All facts: the share of the whole document that is right.

| access | arm | seeds | changes | kept | changed | old value | both right | all facts | both right, per seed | both right with the memory of another document |
|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 0, not trained | 55.9 [54.5, 57.2] | – | – | – | 56.5 [56.0, 57.0] | – | – |
| state | C | 3 | 1 | 53.8 [52.4, 55.1] | 59.7 [58.2, 61.2] | 15.9 [14.8, 17.0] | 33.7 [32.4, 35.0] | 54.4 [53.9, 54.8] | 33.0 / 35.3 / 32.7 | – |
| state | C | 3 | 2 | 50.7 [49.4, 52.1] | 59.9 [58.3, 61.4] | 13.7 [12.7, 14.7] | 31.0 [29.7, 32.3] | 52.4 [51.9, 52.9] | 30.0 / 32.6 / 30.5 | – |
| state | C | 3 | 3 | 46.4 [45.0, 47.8] | 58.4 [56.8, 60.0] | 12.1 [11.1, 13.1] | 27.6 [26.4, 28.9] | 50.3 [49.7, 50.8] | 26.5 / 29.4 / 27.1 | – |
| state | C | 3 | 5 | 38.4 [37.0, 39.7] | 53.4 [51.7, 55.1] | 10.0 [9.1, 10.9] | 20.2 [19.0, 21.4] | 46.6 [46.0, 47.3] | 20.5 / 21.1 / 19.1 | 0.00 |
| state | R | 3 | 0, not trained | 73.1 [71.9, 74.2] | – | – | – | 72.9 [72.5, 73.4] | – | – |
| state | R | 3 | 1 | 70.3 [69.0, 71.4] | 61.4 [59.9, 62.9] | 21.8 [20.6, 23.1] | 45.6 [44.2, 46.9] | 69.1 [68.6, 69.5] | 43.3 / 48.4 / 44.9 | – |
| state | R | 3 | 2 | 65.5 [64.2, 66.8] | 63.8 [62.2, 65.3] | 18.8 [17.6, 20.0] | 43.6 [42.2, 45.0] | 65.7 [65.1, 66.2] | 41.6 / 46.7 / 42.6 | – |
| state | R | 3 | 3 | 61.4 [60.1, 62.7] | 62.7 [61.1, 64.3] | 17.4 [16.2, 18.6] | 40.1 [38.7, 41.6] | 62.4 [61.8, 62.9] | 38.7 / 42.3 / 39.4 | – |
| state | R | 3 | 5 | 54.1 [52.7, 55.5] | 58.1 [56.5, 59.7] | 16.2 [15.1, 17.3] | 32.3 [30.9, 33.7] | 55.7 [55.0, 56.4] | 31.1 / 34.7 / 31.1 | 0.00 |

## Paired differences

| access | difference | rate | changes | seeds | points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | kept | 1 | 3 | 16.49 | [14.8, 18.2] | +15.0 / +17.7 / +16.7 | 1.38 | 728 | 211 | 1500 |
| state | R − C | kept | 2 | 3 | 14.80 | [13.1, 16.5] | +14.7 / +15.4 / +14.3 | 0.57 | 696 | 239 | 1500 |
| state | R − C | kept | 3 | 3 | 15.00 | [13.3, 16.7] | +16.5 / +15.2 / +13.3 | 1.58 | 709 | 252 | 1500 |
| state | R − C | kept | 5 | 3 | 15.73 | [14.0, 17.5] | +14.5 / +18.7 / +14.0 | 2.55 | 734 | 242 | 1500 |
| state | R − C | kept | from 1 to 5 | 3 | -0.76 | [-2.6, 1.0] | -0.5 / +0.9 / -2.7 | 1.85 | 434 | 454 | 1500 |
| state | R − C | changed | 1 | 3 | 1.71 | [-0.0, 3.5] | +0.8 / +2.4 / +1.9 | 0.82 | 478 | 428 | 1500 |
| state | R − C | changed | 2 | 3 | 3.87 | [2.2, 5.6] | +3.0 / +6.2 / +2.4 | 2.04 | 506 | 382 | 1500 |
| state | R − C | changed | 3 | 3 | 4.33 | [2.7, 6.0] | +2.4 / +6.1 / +4.5 | 1.84 | 490 | 367 | 1500 |
| state | R − C | changed | 5 | 3 | 4.69 | [3.0, 6.4] | +3.3 / +4.9 / +5.9 | 1.34 | 494 | 364 | 1500 |
| state | R − C | changed | from 1 to 5 | 3 | 2.98 | [1.1, 4.9] | +2.5 / +2.5 / +4.0 | 0.89 | 503 | 430 | 1500 |
| state | R − C | old value | 1 | 3 | 5.98 | [4.5, 7.5] | +5.7 / +4.3 / +7.9 | 1.78 | 478 | 285 | 1500 |
| state | R − C | old value | 2 | 3 | 5.07 | [3.7, 6.4] | +6.3 / +2.3 / +6.6 | 2.37 | 424 | 246 | 1500 |
| state | R − C | old value | 3 | 3 | 5.29 | [3.9, 6.7] | +5.7 / +3.2 / +6.9 | 1.91 | 427 | 237 | 1500 |
| state | R − C | old value | 5 | 3 | 6.20 | [4.9, 7.5] | +5.8 / +5.7 / +7.1 | 0.81 | 435 | 206 | 1500 |
| state | R − C | old value | from 1 to 5 | 3 | 0.22 | [-1.3, 1.8] | +0.1 / +1.3 / -0.7 | 1.04 | 379 | 370 | 1500 |
| state | R − C | both right | 1 | 3 | 11.87 | [10.2, 13.6] | +10.3 / +13.1 / +12.2 | 1.40 | 627 | 276 | 1500 |
| state | R − C | both right | 2 | 3 | 12.60 | [11.0, 14.3] | +11.6 / +14.1 / +12.1 | 1.30 | 639 | 260 | 1500 |
| state | R − C | both right | 3 | 3 | 12.49 | [10.8, 14.1] | +12.3 / +12.9 / +12.3 | 0.33 | 617 | 241 | 1500 |
| state | R − C | both right | 5 | 3 | 12.09 | [10.6, 13.6] | +10.5 / +13.7 / +12.1 | 1.57 | 572 | 191 | 1500 |
| state | R − C | both right | from 1 to 5 | 3 | 0.22 | [-1.6, 2.1] | +0.2 / +0.6 / -0.1 | 0.37 | 447 | 447 | 1500 |
| state | R − C | all facts | 1 | 3 | 14.71 | [14.1, 15.3] | +13.9 / +15.7 / +14.5 | 0.93 | 1288 | 117 | 1500 |
| state | R − C | all facts | 2 | 3 | 13.24 | [12.6, 13.9] | +12.6 / +14.2 / +12.9 | 0.87 | 1229 | 176 | 1500 |
| state | R − C | all facts | 3 | 3 | 12.11 | [11.4, 12.8] | +11.5 / +13.1 / +11.7 | 0.91 | 1163 | 237 | 1500 |
| state | R − C | all facts | 5 | 3 | 9.08 | [8.2, 9.9] | +7.3 / +11.0 / +8.9 | 1.83 | 979 | 360 | 1500 |
| state | R − C | all facts | from 1 to 5 | 3 | -5.63 | [-6.6, -4.7] | -6.6 / -4.7 / -5.6 | 0.92 | 526 | 888 | 1500 |

## Five changes: right answers by the time of the change

What changed at transition 5 has passed through no further transition, what changed at transition 1 through four, and what never changed through all five. Last column: the same change alone, on the documents where it is the one that every world has.

| access | arm | seeds | changed at transition | right | old value | right, if it is the only change |
|---|---|---|---|---|---|---|
| state | C | 3 | never | 38.4 [37.0, 39.7] | – | – |
| state | C | 3 | 1 | 27.4 [26.1, 28.6] | 14.80 | 43.0 [40.0, 46.0] |
| state | C | 3 | 2 | 40.2 [38.8, 41.5] | 12.09 | 49.8 [46.8, 52.8] |
| state | C | 3 | 3 | 49.8 [48.4, 51.3] | 11.38 | 58.6 [55.4, 61.6] |
| state | C | 3 | 4 | 66.5 [65.1, 67.9] | 8.24 | 64.9 [61.6, 68.1] |
| state | C | 3 | 5 | 90.5 [89.6, 91.3] | 2.84 | 82.2 [79.7, 84.7] |
| state | R | 3 | never | 54.1 [52.7, 55.5] | – | – |
| state | R | 3 | 1 | 38.4 [37.1, 39.8] | 23.69 | 49.2 [46.3, 52.1] |
| state | R | 3 | 2 | 43.7 [42.3, 45.1] | 23.22 | 42.3 [39.0, 45.7] |
| state | R | 3 | 3 | 57.0 [55.5, 58.3] | 15.93 | 59.8 [57.0, 62.7] |
| state | R | 3 | 4 | 61.3 [59.9, 62.7] | 13.40 | 72.0 [69.2, 74.8] |
| state | R | 3 | 5 | 90.4 [89.6, 91.3] | 3.98 | 83.7 [81.2, 86.1] |

## Differences by the time of the change, five changes

| access | difference | changed at transition | seeds | points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents |
|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | never | 3 | 15.73 | [14.0, 17.5] | +14.5 / +18.7 / +14.0 | 2.55 | 734 | 242 | 1500 |
| state | R − C | 1 | 3 | 11.09 | [9.5, 12.7] | +12.1 / +10.9 / +10.3 | 0.91 | 615 | 265 | 1500 |
| state | R − C | 2 | 3 | 3.53 | [1.8, 5.2] | -0.9 / +6.0 / +5.5 | 3.82 | 507 | 405 | 1500 |
| state | R − C | 3 | 3 | 7.13 | [5.4, 8.8] | -0.4 / +10.7 / +11.1 | 6.53 | 588 | 360 | 1500 |
| state | R − C | 4 | 3 | -5.27 | [-7.1, -3.5] | -7.2 / -6.8 / -1.8 | 3.01 | 391 | 538 | 1500 |
| state | R − C | 5 | 3 | -0.04 | [-1.2, 1.1] | +0.1 / +0.7 / -0.9 | 0.84 | 283 | 282 | 1500 |

## One fact changed again and again

All changes hit the same fact. Earlier value: any that it had before. Last column: the same last change, but the earlier ones hit other facts.

| access | arm | seeds | changes | last value | earlier value | kept | both right | last value, earlier changes on other facts |
|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 2 | 76.3 [74.9, 77.6] | 11.8 [10.8, 12.8] | 52.2 [50.8, 53.5] | 40.3 [39.0, 41.7] | 74.5 [73.1, 75.8] |
| state | C | 3 | 3 | 85.2 [84.1, 86.3] | 8.6 [7.8, 9.5] | 50.0 [48.7, 51.4] | 42.7 [41.3, 44.0] | 82.8 [81.6, 84.0] |
| state | C | 3 | 5 | 92.3 [91.5, 93.1] | 5.3 [4.7, 6.0] | 47.1 [45.7, 48.4] | 44.0 [42.6, 45.3] | 90.5 [89.6, 91.3] |
| state | R | 3 | 2 | 68.4 [66.8, 70.0] | 21.2 [19.9, 22.6] | 67.3 [66.0, 68.5] | 46.6 [45.1, 48.1] | 78.2 [76.8, 79.4] |
| state | R | 3 | 3 | 69.2 [67.5, 70.7] | 23.0 [21.6, 24.5] | 64.9 [63.6, 66.2] | 44.8 [43.2, 46.3] | 84.5 [83.4, 85.6] |
| state | R | 3 | 5 | 80.2 [79.0, 81.4] | 15.8 [14.8, 17.0] | 59.6 [58.2, 61.0] | 47.5 [46.1, 48.9] | 90.4 [89.6, 91.3] |

## Differences if one fact changes again and again

| access | difference | changes | rate | seeds | points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | 2 | last value | 3 | -7.84 | [-9.5, -6.3] | -9.7 / -5.9 / -7.9 | 1.90 | 276 | 531 | 1500 |
| state | R − C | 2 | earlier value | 3 | 9.40 | [8.0, 10.8] | +9.5 / +8.7 / +10.0 | 0.64 | 486 | 174 | 1500 |
| state | R − C | 2 | kept | 3 | 15.11 | [13.4, 16.7] | +14.5 / +15.3 / +15.5 | 0.57 | 704 | 229 | 1500 |
| state | R − C | 2 | both right | 3 | 6.31 | [4.5, 8.1] | +4.8 / +8.1 / +6.1 | 1.65 | 562 | 364 | 1500 |
| state | R − C | 3 | last value | 3 | -16.04 | [-17.7, -14.4] | -17.2 / -15.7 / -15.2 | 1.04 | 163 | 638 | 1500 |
| state | R − C | 3 | earlier value | 3 | 14.42 | [13.0, 15.9] | +14.3 / +14.5 / +14.5 | 0.08 | 580 | 133 | 1500 |
| state | R − C | 3 | kept | 3 | 14.89 | [13.2, 16.6] | +14.9 / +14.6 / +15.2 | 0.30 | 719 | 241 | 1500 |
| state | R − C | 3 | both right | 3 | 2.09 | [0.3, 3.9] | +1.9 / +1.7 / +2.7 | 0.50 | 504 | 431 | 1500 |
| state | R − C | 5 | last value | 3 | -12.09 | [-13.5, -10.7] | -13.7 / -9.6 / -13.0 | 2.18 | 150 | 548 | 1500 |
| state | R − C | 5 | earlier value | 3 | 10.53 | [9.3, 11.8] | +10.6 / +8.7 / +12.3 | 1.83 | 489 | 115 | 1500 |
| state | R − C | 5 | kept | 3 | 12.53 | [10.8, 14.2] | +11.4 / +13.0 / +13.2 | 0.99 | 678 | 283 | 1500 |
| state | R − C | 5 | both right | 3 | 3.53 | [1.8, 5.3] | +1.9 / +5.1 / +3.7 | 1.60 | 533 | 402 | 1500 |

## One fact changed again and again: which of its values is the answer?

Percent of all answers.

| access | arm | seeds | changes | last value | 1 before it | 2 before it | 3 before it | 4 before it | value in the document | none of these |
|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 2 | 76.29 | 6.47 | – | – | – | 5.36 | 11.89 |
| state | C | 3 | 3 | 85.20 | 5.93 | 1.38 | – | – | 1.31 | 6.18 |
| state | C | 3 | 5 | 92.31 | 4.20 | 0.67 | 0.22 | 0.07 | 0.16 | 2.38 |
| state | R | 3 | 2 | 68.44 | 12.20 | – | – | – | 9.02 | 10.33 |
| state | R | 3 | 3 | 69.16 | 12.47 | 5.53 | – | – | 5.04 | 7.80 |
| state | R | 3 | 5 | 80.22 | 6.78 | 3.69 | 2.09 | 1.49 | 1.80 | 3.93 |

## What the wrong answers are

Percent of all answers.

| access | arm | seeds | changes | untouched fact: right | untouched fact: value of another change | untouched fact: another value of the document | untouched fact: anything else | changed fact: right | changed fact: its old value | changed fact: value of another change | changed fact: another value of the document | changed fact: anything else |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 1 | 53.78 | 6.02 | 29.73 | 10.47 | 59.69 | 15.87 | 0.00 | 15.07 | 9.38 |
| state | C | 3 | 5 | 38.36 | 31.56 | 17.44 | 12.64 | 53.42 | 9.98 | 18.11 | 8.67 | 9.82 |
| state | R | 3 | 1 | 70.27 | 4.69 | 22.60 | 2.44 | 61.40 | 21.84 | 0.00 | 13.64 | 3.11 |
| state | R | 3 | 5 | 54.09 | 25.42 | 16.33 | 4.16 | 58.11 | 16.18 | 12.27 | 9.53 | 3.91 |

## Weights of one rule run with another

The trained weights stay, only the carry changes at test time.

| access | arm | seeds | run with the rule of | both right, changes: 1 | both right, changes: 2 | both right, changes: 3 | both right, changes: 5 | kept, changes: 5 | changed, changes: 5 | old value, changes: 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 3 | R | 1.93 | 2.07 | 2.00 | 1.93 | 62.47 | 2.98 | 58.58 |
| state | R | 3 | C | 0.04 | 0.02 | 0.02 | 0.02 | 0.16 | 15.33 | 0.13 |

## One update that knows nothing about the document

A test-time intervention with five changes. The update of one transition is replaced by its mean over the documents of the batch. If an update writes only its own change, only that fact is lost and its old value comes back.

| access | arm | seeds | mean update used | its fact: new value | its fact: old value | other changed facts right | untouched fact right |
|---|---|---|---|---|---|---|---|
| state | C | 3 | nowhere, as trained | 54.87 | 9.87 | 54.87 | 38.36 |
| state | C | 3 | at transition 1 | 0.31 | 0.16 | 62.83 | 0.29 |
| state | C | 3 | at transition 2 | 0.33 | 0.33 | 54.41 | 0.31 |
| state | C | 3 | at transition 3 | 0.20 | 0.38 | 41.49 | 0.40 |
| state | C | 3 | at transition 4 | 0.31 | 0.33 | 23.54 | 0.49 |
| state | C | 3 | at transition 5 | 0.51 | 0.38 | 0.37 | 0.58 |
| state | R | 3 | nowhere, as trained | 58.16 | 16.04 | 58.16 | 54.09 |
| state | R | 3 | at transition 1 | 0.00 | 47.58 | 76.91 | 46.49 |
| state | R | 3 | at transition 2 | 0.04 | 58.42 | 62.92 | 56.82 |
| state | R | 3 | at transition 3 | 0.02 | 59.40 | 60.46 | 56.58 |
| state | R | 3 | at transition 4 | 0.02 | 57.91 | 59.96 | 57.71 |
| state | R | 3 | at transition 5 | 0.02 | 61.07 | 55.60 | 59.73 |

## What do the transitions do to the part of the state that is special to the document?

That part is the difference from the mean over the batch. The cosine compares it with the one in slot 1. The size of the update is relative to the part that is already in the state: near 0 it leaves the memory alone. For C the update is the whole next state. Medians over documents, K=6.

| changes | access | arm | seeds | cosine with slot 1, at slots 2 to 6 | size of the update, after slots 1 to 5 |
|---|---|---|---|---|---|
| 5 | state | C | 3 | 0.68 / 0.62 / 0.55 / 0.49 / 0.44 | 2.18 / 0.96 / 1.03 / 1.03 / 1.02 |
| 5 | state | R | 3 | 0.91 / 0.85 / 0.80 / 0.75 / 0.69 | 0.60 / 0.38 / 0.38 / 0.37 / 0.45 |
| 1 | state | C | 3 | 0.72 / 0.68 / 0.64 / 0.60 / 0.56 | 2.34 / 0.96 / 1.03 / 1.07 / 1.07 |
| 1 | state | R | 3 | 0.94 / 0.91 / 0.87 / 0.85 / 0.81 | 0.52 / 0.12 / 0.14 / 0.14 / 0.23 |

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
