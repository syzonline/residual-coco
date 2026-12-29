# Several facts changed in a row: validation set

10 of 10 planned runs are scored, on 1,500 documents. Built by `python -m recall.analyze --study series --split val` from saved predictions. Intervals are 95% bootstrap intervals over documents within each load. They do not include the spread between seeds, which is listed separately.

![figure](figure.png)

## Rates by the number of changes

Always 6 slots, so five transitions. Every change hits a fact of its own at a transition of its own, and with five changes no transition is quiet. Mean over the loads 6, 8, 16. Kept: a fact that never changes is right. Changed: one changed fact has its new value. These two facts and this change are the same in every row. Old value: the changed fact is answered as before. All facts: the share of the whole document that is right.

| access | arm | seeds | changes | kept | changed | old value | both right | all facts | both right, per seed | both right with the memory of another document |
|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 0, not trained | 57.4 [56.1, 58.8] | – | – | – | 57.2 [56.7, 57.7] | – | – |
| state | C | 3 | 1 | 54.7 [53.3, 56.0] | 63.0 [61.6, 64.3] | 14.4 [13.4, 15.4] | 37.1 [35.8, 38.4] | 55.4 [54.8, 55.9] | 37.9 / 40.7 / 32.8 | – |
| state | C | 3 | 2 | 50.7 [49.4, 52.1] | 62.2 [60.8, 63.6] | 12.7 [11.7, 13.6] | 34.0 [32.6, 35.3] | 53.2 [52.7, 53.8] | 33.9 / 37.0 / 31.0 | – |
| state | C | 3 | 3 | 46.4 [45.1, 47.8] | 61.3 [59.9, 62.7] | 11.5 [10.6, 12.4] | 30.1 [28.8, 31.4] | 51.7 [51.1, 52.2] | 29.1 / 32.1 / 29.3 | – |
| state | C | 3 | 5 | 35.8 [34.4, 37.1] | 57.5 [56.1, 59.0] | 8.2 [7.5, 9.1] | 20.9 [19.7, 22.1] | 49.3 [48.6, 50.0] | 21.7 / 21.0 / 19.9 | 0.00 |
| state | R | 3 | 0, not trained | 74.1 [73.0, 75.2] | – | – | – | 73.9 [73.5, 74.3] | – | – |
| state | R | 3 | 1 | 71.4 [70.2, 72.6] | 67.2 [65.9, 68.5] | 16.9 [15.8, 18.0] | 51.0 [49.7, 52.3] | 71.0 [70.5, 71.4] | 47.9 / 52.7 / 52.5 | – |
| state | R | 3 | 2 | 68.1 [66.9, 69.3] | 67.0 [65.7, 68.3] | 15.5 [14.4, 16.6] | 48.4 [47.0, 49.7] | 68.3 [67.8, 68.8] | 45.3 / 49.1 / 50.7 | – |
| state | R | 3 | 3 | 65.0 [63.7, 66.3] | 66.8 [65.5, 68.1] | 14.8 [13.7, 15.8] | 45.8 [44.5, 47.1] | 65.5 [64.9, 66.0] | 43.1 / 46.6 / 47.7 | – |
| state | R | 3 | 5 | 56.1 [54.7, 57.5] | 63.0 [61.7, 64.4] | 13.4 [12.3, 14.4] | 36.8 [35.5, 38.1] | 61.0 [60.3, 61.7] | 34.3 / 37.9 / 38.1 | 0.00 |
| state | StepDecay | 3 | 0, not trained | 63.1 [61.8, 64.4] | – | – | – | 64.1 [63.6, 64.6] | – | – |
| state | StepDecay | 3 | 1 | 59.6 [58.3, 61.0] | 66.4 [65.1, 67.7] | 14.6 [13.6, 15.6] | 42.8 [41.4, 44.2] | 61.4 [60.9, 61.9] | 42.5 / 43.8 / 42.1 | – |
| state | StepDecay | 3 | 2 | 55.8 [54.5, 57.2] | 65.5 [64.2, 66.9] | 13.8 [12.8, 14.9] | 39.4 [38.0, 40.7] | 58.7 [58.1, 59.2] | 40.1 / 39.0 / 39.0 | – |
| state | StepDecay | 3 | 3 | 51.5 [50.1, 53.0] | 64.6 [63.2, 66.0] | 12.0 [11.0, 13.0] | 35.8 [34.4, 37.2] | 56.1 [55.6, 56.7] | 36.5 / 34.2 / 36.7 | – |
| state | StepDecay | 3 | 5 | 41.4 [40.0, 42.8] | 59.6 [58.1, 61.0] | 10.0 [9.2, 10.9] | 26.1 [24.8, 27.4] | 52.4 [51.7, 53.1] | 27.1 / 24.3 / 26.9 | 0.00 |
| full | Direct | 1 | 0, not trained | 98.1 [97.4, 98.8] | – | – | – | 98.4 [98.2, 98.7] | – | – |
| full | Direct | 1 | 1 | 98.5 [97.9, 99.1] | 99.1 [98.5, 99.5] | 0.9 [0.4, 1.3] | 97.7 [96.9, 98.4] | 98.7 [98.5, 99.0] | 97.7 | – |
| full | Direct | 1 | 2 | 98.5 [97.9, 99.1] | 99.3 [98.8, 99.7] | 0.6 [0.3, 1.0] | 97.8 [97.0, 98.5] | 98.6 [98.3, 98.9] | 97.8 | – |
| full | Direct | 1 | 3 | 98.4 [97.7, 99.0] | 99.1 [98.5, 99.5] | 0.8 [0.4, 1.3] | 97.5 [96.7, 98.3] | 98.5 [98.2, 98.8] | 97.5 | – |
| full | Direct | 1 | 5 | 97.7 [96.9, 98.4] | 98.4 [97.7, 99.0] | 1.2 [0.7, 1.8] | 96.1 [95.1, 97.1] | 98.2 [97.7, 98.6] | 96.1 | – |

## Paired differences

| access | difference | rate | changes | seeds | points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | kept | 1 | 3 | 16.73 | [15.0, 18.4] | +15.9 / +17.9 / +16.4 | 1.07 | 746 | 208 | 1500 |
| state | R − C | kept | 2 | 3 | 17.40 | [15.7, 19.0] | +17.1 / +17.1 / +18.0 | 0.52 | 785 | 210 | 1500 |
| state | R − C | kept | 3 | 3 | 18.53 | [16.8, 20.2] | +19.1 / +19.7 / +16.8 | 1.54 | 809 | 211 | 1500 |
| state | R − C | kept | 5 | 3 | 20.31 | [18.6, 22.0] | +19.1 / +22.6 / +19.3 | 1.98 | 794 | 187 | 1500 |
| state | R − C | kept | from 1 to 5 | 3 | 3.58 | [1.8, 5.4] | +3.2 / +4.7 / +2.9 | 0.96 | 529 | 421 | 1500 |
| state | R − C | changed | 1 | 3 | 4.24 | [2.6, 5.9] | -0.7 / -0.4 / +13.9 | 8.33 | 502 | 368 | 1500 |
| state | R − C | changed | 2 | 3 | 4.82 | [3.2, 6.4] | +0.8 / +0.6 / +13.1 | 7.14 | 525 | 350 | 1500 |
| state | R − C | changed | 3 | 3 | 5.51 | [3.8, 7.2] | +2.1 / +2.1 / +12.3 | 5.91 | 525 | 347 | 1500 |
| state | R − C | changed | 5 | 3 | 5.49 | [3.8, 7.2] | +0.2 / +5.9 / +10.4 | 5.11 | 530 | 371 | 1500 |
| state | R − C | changed | from 1 to 5 | 3 | 1.24 | [-0.6, 3.1] | +0.9 / +6.3 / -3.5 | 4.87 | 491 | 453 | 1500 |
| state | R − C | old value | 1 | 3 | 2.42 | [1.1, 3.8] | +5.1 / +4.3 / -2.1 | 3.97 | 381 | 305 | 1500 |
| state | R − C | old value | 2 | 3 | 2.82 | [1.6, 4.1] | +5.8 / +4.5 / -1.8 | 4.06 | 370 | 272 | 1500 |
| state | R − C | old value | 3 | 3 | 3.29 | [2.0, 4.6] | +6.4 / +4.3 / -0.9 | 3.74 | 367 | 266 | 1500 |
| state | R − C | old value | 5 | 3 | 5.11 | [3.9, 6.3] | +8.0 / +5.7 / +1.6 | 3.25 | 383 | 191 | 1500 |
| state | R − C | old value | from 1 to 5 | 3 | 2.69 | [1.3, 4.1] | +2.9 / +1.5 / +3.7 | 1.14 | 380 | 292 | 1500 |
| state | R − C | both right | 1 | 3 | 13.87 | [12.2, 15.6] | +10.0 / +11.9 / +19.7 | 5.12 | 674 | 264 | 1500 |
| state | R − C | both right | 2 | 3 | 14.42 | [12.7, 16.1] | +11.5 / +12.1 / +19.7 | 4.55 | 691 | 233 | 1500 |
| state | R − C | both right | 3 | 3 | 15.67 | [14.0, 17.4] | +14.1 / +14.5 / +18.4 | 2.38 | 706 | 225 | 1500 |
| state | R − C | both right | 5 | 3 | 15.91 | [14.3, 17.6] | +12.6 / +16.9 / +18.2 | 2.94 | 690 | 205 | 1500 |
| state | R − C | both right | from 1 to 5 | 3 | 2.04 | [0.2, 3.9] | +2.6 / +5.0 / -1.5 | 3.27 | 484 | 419 | 1500 |
| state | R − C | all facts | 1 | 3 | 15.60 | [15.0, 16.2] | +14.7 / +15.5 / +16.6 | 0.98 | 1298 | 126 | 1500 |
| state | R − C | all facts | 2 | 3 | 15.05 | [14.4, 15.7] | +14.2 / +14.3 / +16.6 | 1.31 | 1265 | 140 | 1500 |
| state | R − C | all facts | 3 | 3 | 13.78 | [13.1, 14.5] | +12.7 / +14.0 / +14.7 | 1.04 | 1251 | 172 | 1500 |
| state | R − C | all facts | 5 | 3 | 11.72 | [10.8, 12.6] | +8.2 / +12.7 / +14.2 | 3.12 | 1096 | 279 | 1500 |
| state | R − C | all facts | from 1 to 5 | 3 | -3.88 | [-4.8, -3.0] | -6.4 / -2.8 / -2.4 | 2.22 | 577 | 822 | 1500 |
| state | StepDecay − C | kept | 1 | 3 | 4.96 | [3.3, 6.6] | +6.2 / +4.3 / +4.3 | 1.08 | 527 | 372 | 1500 |
| state | StepDecay − C | kept | 2 | 3 | 5.11 | [3.5, 6.7] | +7.6 / +3.2 / +4.5 | 2.26 | 529 | 353 | 1500 |
| state | StepDecay − C | kept | 3 | 3 | 5.11 | [3.5, 6.7] | +8.4 / +5.0 / +1.9 | 3.23 | 527 | 365 | 1500 |
| state | StepDecay − C | kept | 5 | 3 | 5.64 | [4.0, 7.3] | +8.5 / +5.7 / +2.7 | 2.87 | 521 | 344 | 1500 |
| state | StepDecay − C | kept | from 1 to 5 | 3 | 0.69 | [-1.1, 2.5] | +2.3 / +1.4 / -1.6 | 2.03 | 473 | 459 | 1500 |
| state | StepDecay − C | changed | 1 | 3 | 3.49 | [1.9, 5.1] | +1.0 / -2.0 / +11.5 | 7.07 | 475 | 371 | 1500 |
| state | StepDecay − C | changed | 2 | 3 | 3.36 | [1.8, 4.9] | +1.1 / -1.7 / +10.7 | 6.48 | 466 | 357 | 1500 |
| state | StepDecay − C | changed | 3 | 3 | 3.29 | [1.7, 4.9] | +1.3 / -2.5 / +11.1 | 6.99 | 464 | 367 | 1500 |
| state | StepDecay − C | changed | 5 | 3 | 2.04 | [0.5, 3.6] | -0.9 / -1.1 / +8.1 | 5.22 | 463 | 385 | 1500 |
| state | StepDecay − C | changed | from 1 to 5 | 3 | -1.44 | [-3.3, 0.4] | -1.9 / +0.9 / -3.4 | 2.20 | 433 | 485 | 1500 |
| state | StepDecay − C | old value | 1 | 3 | 0.16 | [-1.1, 1.4] | +1.9 / +1.2 / -2.7 | 2.47 | 314 | 306 | 1500 |
| state | StepDecay − C | old value | 2 | 3 | 1.16 | [-0.0, 2.4] | +2.7 / +2.9 / -2.1 | 2.85 | 311 | 271 | 1500 |
| state | StepDecay − C | old value | 3 | 3 | 0.53 | [-0.6, 1.7] | +2.7 / +2.0 / -3.1 | 3.20 | 287 | 270 | 1500 |
| state | StepDecay − C | old value | 5 | 3 | 1.80 | [0.8, 2.8] | +3.3 / +2.8 / -0.7 | 2.21 | 258 | 188 | 1500 |
| state | StepDecay − C | old value | from 1 to 5 | 3 | 1.64 | [0.3, 2.9] | +1.4 / +1.6 / +1.9 | 0.27 | 345 | 285 | 1500 |
| state | StepDecay − C | both right | 1 | 3 | 5.67 | [4.0, 7.3] | +4.7 / +3.1 / +9.3 | 3.22 | 502 | 346 | 1500 |
| state | StepDecay − C | both right | 2 | 3 | 5.42 | [3.8, 7.0] | +6.3 / +2.0 / +8.0 | 3.09 | 494 | 328 | 1500 |
| state | StepDecay − C | both right | 3 | 3 | 5.69 | [4.1, 7.3] | +7.5 / +2.1 / +7.5 | 3.08 | 504 | 324 | 1500 |
| state | StepDecay − C | both right | 5 | 3 | 5.20 | [3.7, 6.7] | +5.4 / +3.3 / +6.9 | 1.84 | 459 | 291 | 1500 |
| state | StepDecay − C | both right | from 1 to 5 | 3 | -0.47 | [-2.3, 1.4] | +0.7 / +0.2 / -2.3 | 1.64 | 433 | 444 | 1500 |
| state | StepDecay − C | all facts | 1 | 3 | 6.01 | [5.4, 6.6] | +7.6 / +4.0 / +6.4 | 1.81 | 962 | 364 | 1500 |
| state | StepDecay − C | all facts | 2 | 3 | 5.44 | [4.8, 6.1] | +7.4 / +2.8 / +6.1 | 2.34 | 920 | 436 | 1500 |
| state | StepDecay − C | all facts | 3 | 3 | 4.46 | [3.8, 5.1] | +5.7 / +2.2 / +5.4 | 1.94 | 890 | 464 | 1500 |
| state | StepDecay − C | all facts | 5 | 3 | 3.16 | [2.3, 4.0] | +2.5 / +1.8 / +5.1 | 1.75 | 765 | 519 | 1500 |
| state | StepDecay − C | all facts | from 1 to 5 | 3 | -2.86 | [-3.8, -1.9] | -5.1 / -2.2 / -1.3 | 1.99 | 601 | 808 | 1500 |
| state | StepDecay − R | kept | 1 | 3 | -11.78 | [-13.4, -10.2] | -9.7 / -13.6 / -12.1 | 1.98 | 237 | 623 | 1500 |
| state | StepDecay − R | kept | 2 | 3 | -12.29 | [-13.9, -10.7] | -9.5 / -13.9 / -13.5 | 2.46 | 235 | 645 | 1500 |
| state | StepDecay − R | kept | 3 | 3 | -13.42 | [-15.1, -11.7] | -10.7 / -14.7 / -14.9 | 2.39 | 240 | 675 | 1500 |
| state | StepDecay − R | kept | 5 | 3 | -14.67 | [-16.3, -13.0] | -10.6 / -16.9 / -16.5 | 3.53 | 231 | 709 | 1500 |
| state | StepDecay − R | kept | from 1 to 5 | 3 | -2.89 | [-4.6, -1.2] | -0.9 / -3.3 / -4.5 | 1.80 | 400 | 497 | 1500 |
| state | StepDecay − R | changed | 1 | 3 | -0.76 | [-2.5, 0.9] | +1.7 / -1.6 / -2.4 | 2.19 | 416 | 440 | 1500 |
| state | StepDecay − R | changed | 2 | 3 | -1.47 | [-3.2, 0.2] | +0.3 / -2.3 / -2.4 | 1.50 | 396 | 437 | 1500 |
| state | StepDecay − R | changed | 3 | 3 | -2.22 | [-4.0, -0.5] | -0.9 / -4.5 / -1.3 | 2.01 | 397 | 465 | 1500 |
| state | StepDecay − R | changed | 5 | 3 | -3.44 | [-5.2, -1.8] | -1.1 / -6.9 / -2.3 | 3.09 | 382 | 482 | 1500 |
| state | StepDecay − R | changed | from 1 to 5 | 3 | -2.69 | [-4.6, -0.9] | -2.8 / -5.3 / +0.1 | 2.70 | 402 | 492 | 1500 |
| state | StepDecay − R | old value | 1 | 3 | -2.27 | [-3.6, -0.8] | -3.2 / -3.1 / -0.5 | 1.50 | 319 | 392 | 1500 |
| state | StepDecay − R | old value | 2 | 3 | -1.67 | [-3.0, -0.3] | -3.1 / -1.5 / -0.3 | 1.40 | 310 | 365 | 1500 |
| state | StepDecay − R | old value | 3 | 3 | -2.76 | [-4.1, -1.4] | -3.7 / -2.3 / -2.3 | 0.79 | 263 | 360 | 1500 |
| state | StepDecay − R | old value | 5 | 3 | -3.31 | [-4.5, -2.1] | -4.7 / -2.9 / -2.3 | 1.21 | 238 | 364 | 1500 |
| state | StepDecay − R | old value | from 1 to 5 | 3 | -1.04 | [-2.4, 0.3] | -1.5 / +0.1 / -1.8 | 1.03 | 313 | 344 | 1500 |
| state | StepDecay − R | both right | 1 | 3 | -8.20 | [-9.9, -6.5] | -5.3 / -8.9 / -10.4 | 2.60 | 307 | 572 | 1500 |
| state | StepDecay − R | both right | 2 | 3 | -9.00 | [-10.7, -7.4] | -5.2 / -10.1 / -11.7 | 3.38 | 283 | 577 | 1500 |
| state | StepDecay − R | both right | 3 | 3 | -9.98 | [-11.6, -8.3] | -6.6 / -12.4 / -10.9 | 3.02 | 285 | 606 | 1500 |
| state | StepDecay − R | both right | 5 | 3 | -10.71 | [-12.3, -9.1] | -7.2 / -13.7 / -11.3 | 3.27 | 258 | 599 | 1500 |
| state | StepDecay − R | both right | from 1 to 5 | 3 | -2.51 | [-4.3, -0.7] | -1.9 / -4.8 / -0.9 | 2.04 | 412 | 492 | 1500 |
| state | StepDecay − R | all facts | 1 | 3 | -9.59 | [-10.2, -9.0] | -7.1 / -11.5 / -10.2 | 2.28 | 250 | 1113 | 1500 |
| state | StepDecay − R | all facts | 2 | 3 | -9.61 | [-10.3, -9.0] | -6.8 / -11.5 / -10.5 | 2.45 | 254 | 1102 | 1500 |
| state | StepDecay − R | all facts | 3 | 3 | -9.32 | [-10.0, -8.6] | -6.9 / -11.7 / -9.3 | 2.40 | 311 | 1068 | 1500 |
| state | StepDecay − R | all facts | 5 | 3 | -8.56 | [-9.4, -7.7] | -5.7 / -10.9 / -9.1 | 2.62 | 359 | 987 | 1500 |
| state | StepDecay − R | all facts | from 1 to 5 | 3 | 1.03 | [0.1, 2.0] | +1.4 / +0.6 / +1.1 | 0.38 | 706 | 681 | 1500 |

## Five changes: right answers by the time of the change

What changed at transition 5 has passed through no further transition, what changed at transition 1 through four, and what never changed through all five. Last column: the same change alone, on the documents where it is the one that every world has.

| access | arm | seeds | changed at transition | right | old value | right, if it is the only change |
|---|---|---|---|---|---|---|
| state | C | 3 | never | 35.8 [34.4, 37.1] | – | – |
| state | C | 3 | 1 | 43.3 [41.9, 44.8] | 9.44 | 61.9 [59.0, 64.8] |
| state | C | 3 | 2 | 50.5 [49.2, 51.9] | 8.78 | 59.3 [56.6, 62.1] |
| state | C | 3 | 3 | 55.2 [53.8, 56.6] | 8.18 | 61.6 [58.6, 64.6] |
| state | C | 3 | 4 | 60.3 [58.8, 61.7] | 8.47 | 60.7 [57.7, 63.7] |
| state | C | 3 | 5 | 76.3 [75.1, 77.5] | 5.31 | 71.3 [68.4, 74.2] |
| state | R | 3 | never | 56.1 [54.7, 57.5] | – | – |
| state | R | 3 | 1 | 57.6 [56.3, 59.0] | 15.33 | 65.7 [62.7, 68.6] |
| state | R | 3 | 2 | 58.7 [57.4, 60.0] | 16.04 | 63.6 [60.6, 66.6] |
| state | R | 3 | 3 | 62.8 [61.5, 64.1] | 13.29 | 67.6 [64.7, 70.3] |
| state | R | 3 | 4 | 65.3 [64.0, 66.6] | 11.42 | 67.1 [64.2, 70.1] |
| state | R | 3 | 5 | 72.7 [71.4, 73.9] | 8.87 | 72.1 [69.2, 74.9] |
| state | StepDecay | 3 | never | 41.4 [40.0, 42.8] | – | – |
| state | StepDecay | 3 | 1 | 45.6 [44.2, 47.1] | 13.62 | 62.3 [59.3, 65.3] |
| state | StepDecay | 3 | 2 | 50.5 [49.1, 52.0] | 12.02 | 62.3 [59.4, 65.3] |
| state | StepDecay | 3 | 3 | 61.2 [59.8, 62.5] | 8.29 | 67.7 [64.9, 70.4] |
| state | StepDecay | 3 | 4 | 64.6 [63.3, 65.9] | 8.24 | 68.0 [65.0, 70.9] |
| state | StepDecay | 3 | 5 | 73.5 [72.2, 74.7] | 7.24 | 71.9 [69.0, 74.8] |
| full | Direct | 1 | never | 97.7 [96.9, 98.4] | – | – |
| full | Direct | 1 | 1 | 97.6 [96.8, 98.3] | 1.60 | 99.3 [98.3, 100.0] |
| full | Direct | 1 | 2 | 98.1 [97.3, 98.7] | 1.40 | 98.0 [96.3, 99.3] |
| full | Direct | 1 | 3 | 99.5 [99.1, 99.8] | 0.20 | 99.3 [98.3, 100.0] |
| full | Direct | 1 | 4 | 99.2 [98.7, 99.6] | 0.40 | 99.7 [99.0, 100.0] |
| full | Direct | 1 | 5 | 99.5 [99.1, 99.9] | 0.40 | 99.0 [97.7, 100.0] |

## Differences by the time of the change, five changes

| access | difference | changed at transition | seeds | points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents |
|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | never | 3 | 20.31 | [18.6, 22.0] | +19.1 / +22.6 / +19.3 | 1.98 | 794 | 187 | 1500 |
| state | R − C | 1 | 3 | 14.31 | [12.6, 16.0] | +10.5 / +16.0 / +16.4 | 3.28 | 707 | 264 | 1500 |
| state | R − C | 2 | 3 | 8.18 | [6.4, 9.9] | +2.6 / +9.9 / +12.1 | 4.95 | 584 | 329 | 1500 |
| state | R − C | 3 | 3 | 7.62 | [5.9, 9.3] | +3.8 / +6.9 / +12.2 | 4.25 | 577 | 330 | 1500 |
| state | R − C | 4 | 3 | 5.07 | [3.4, 6.8] | -0.9 / +4.0 / +12.1 | 6.53 | 525 | 367 | 1500 |
| state | R − C | 5 | 3 | -3.62 | [-5.2, -2.0] | -6.1 / -9.8 / +5.1 | 7.74 | 351 | 467 | 1500 |
| state | StepDecay − C | never | 3 | 5.64 | [4.0, 7.3] | +8.5 / +5.7 / +2.7 | 2.87 | 521 | 344 | 1500 |
| state | StepDecay − C | 1 | 3 | 2.31 | [0.7, 3.9] | +1.5 / +0.5 / +4.9 | 2.27 | 485 | 402 | 1500 |
| state | StepDecay − C | 2 | 3 | -0.04 | [-1.6, 1.5] | -4.1 / +1.4 / +2.5 | 3.53 | 436 | 421 | 1500 |
| state | StepDecay − C | 3 | 3 | 5.98 | [4.4, 7.6] | +0.6 / +5.3 / +12.0 | 5.73 | 519 | 315 | 1500 |
| state | StepDecay − C | 4 | 3 | 4.31 | [2.7, 5.9] | -0.4 / +0.3 / +13.0 | 7.53 | 467 | 335 | 1500 |
| state | StepDecay − C | 5 | 3 | -2.87 | [-4.3, -1.4] | -3.8 / -11.2 / +6.4 | 8.84 | 340 | 439 | 1500 |
| state | StepDecay − R | never | 3 | -14.67 | [-16.3, -13.0] | -10.6 / -16.9 / -16.5 | 3.53 | 231 | 709 | 1500 |
| state | StepDecay − R | 1 | 3 | -12.00 | [-13.7, -10.3] | -9.0 / -15.5 / -11.5 | 3.26 | 292 | 663 | 1500 |
| state | StepDecay − R | 2 | 3 | -8.22 | [-9.8, -6.5] | -6.7 / -8.5 / -9.5 | 1.45 | 314 | 585 | 1500 |
| state | StepDecay − R | 3 | 3 | -1.64 | [-3.3, 0.0] | -3.2 / -1.5 / -0.2 | 1.50 | 395 | 453 | 1500 |
| state | StepDecay − R | 4 | 3 | -0.76 | [-2.4, 0.9] | +0.5 / -3.7 / +0.9 | 2.53 | 414 | 447 | 1500 |
| state | StepDecay − R | 5 | 3 | 0.76 | [-0.8, 2.4] | +2.3 / -1.4 / +1.3 | 1.93 | 420 | 393 | 1500 |

## One fact changed again and again

All changes hit the same fact. Earlier value: any that it had before. Last column: the same last change, but the earlier ones hit other facts.

| access | arm | seeds | changes | last value | earlier value | kept | both right | last value, earlier changes on other facts |
|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 2 | 58.6 [57.2, 60.1] | 23.1 [21.8, 24.4] | 52.4 [51.1, 53.8] | 33.0 [31.7, 34.3] | 65.7 [64.3, 67.0] |
| state | C | 3 | 3 | 60.8 [59.4, 62.3] | 24.6 [23.4, 25.9] | 50.6 [49.2, 51.9] | 32.3 [31.1, 33.6] | 70.3 [69.0, 71.6] |
| state | C | 3 | 5 | 63.0 [61.5, 64.4] | 24.6 [23.3, 26.0] | 46.6 [45.2, 48.0] | 30.7 [29.4, 32.0] | 76.3 [75.1, 77.5] |
| state | R | 3 | 2 | 43.0 [41.5, 44.6] | 41.4 [39.8, 42.9] | 69.0 [67.8, 70.3] | 30.6 [29.2, 32.0] | 69.6 [68.4, 70.8] |
| state | R | 3 | 3 | 34.5 [33.0, 36.1] | 51.0 [49.4, 52.7] | 67.8 [66.5, 69.1] | 23.8 [22.5, 25.2] | 71.0 [69.7, 72.2] |
| state | R | 3 | 5 | 28.8 [27.3, 30.2] | 56.2 [54.7, 57.8] | 63.4 [62.1, 64.7] | 18.8 [17.6, 20.0] | 72.7 [71.4, 73.9] |
| state | StepDecay | 3 | 2 | 59.2 [57.7, 60.6] | 25.6 [24.4, 27.0] | 58.1 [56.8, 59.4] | 37.0 [35.7, 38.4] | 69.7 [68.4, 71.0] |
| state | StepDecay | 3 | 3 | 56.8 [55.3, 58.3] | 29.4 [28.0, 30.8] | 56.0 [54.6, 57.4] | 34.2 [32.9, 35.6] | 72.2 [70.9, 73.4] |
| state | StepDecay | 3 | 5 | 55.5 [54.0, 57.1] | 31.9 [30.4, 33.3] | 52.4 [51.0, 53.8] | 31.2 [29.8, 32.5] | 73.5 [72.2, 74.7] |
| full | Direct | 1 | 2 | 93.9 [92.6, 95.1] | 6.1 [4.9, 7.4] | 98.5 [97.8, 99.1] | 92.4 [91.1, 93.7] | 99.6 [99.3, 99.9] |
| full | Direct | 1 | 3 | 90.9 [89.5, 92.3] | 9.1 [7.7, 10.5] | 98.3 [97.7, 98.9] | 89.3 [87.7, 90.8] | 99.5 [99.1, 99.8] |
| full | Direct | 1 | 5 | 96.0 [95.0, 96.9] | 3.9 [2.9, 4.9] | 98.2 [97.5, 98.8] | 94.3 [93.1, 95.4] | 99.5 [99.1, 99.9] |

## Differences if one fact changes again and again

| access | difference | changes | rate | seeds | points | 95% CI | per seed | seed SD | documents where first is better | second is better | documents |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | R − C | 2 | last value | 3 | -15.58 | [-17.5, -13.7] | -17.3 / -21.7 / -7.8 | 7.09 | 281 | 738 | 1500 |
| state | R − C | 2 | earlier value | 3 | 18.22 | [16.4, 20.0] | +19.3 / +21.6 / +13.7 | 4.05 | 775 | 237 | 1500 |
| state | R − C | 2 | kept | 3 | 16.60 | [14.9, 18.2] | +16.7 / +15.6 / +17.5 | 0.94 | 733 | 216 | 1500 |
| state | R − C | 2 | both right | 3 | -2.40 | [-4.1, -0.7] | -2.9 / -6.0 / +1.7 | 3.89 | 406 | 482 | 1500 |
| state | R − C | 3 | last value | 3 | -26.33 | [-28.2, -24.5] | -28.1 / -32.7 / -18.2 | 7.42 | 176 | 915 | 1500 |
| state | R − C | 3 | earlier value | 3 | 26.38 | [24.6, 28.2] | +27.5 / +30.6 / +21.0 | 4.90 | 914 | 170 | 1500 |
| state | R − C | 3 | kept | 3 | 17.20 | [15.5, 18.9] | +17.9 / +17.3 / +16.5 | 0.70 | 744 | 213 | 1500 |
| state | R − C | 3 | both right | 3 | -8.51 | [-10.2, -6.8] | -9.3 / -12.1 / -4.1 | 4.03 | 304 | 579 | 1500 |
| state | R − C | 5 | last value | 3 | -34.24 | [-36.0, -32.4] | -37.2 / -40.1 / -25.5 | 7.74 | 118 | 1039 | 1500 |
| state | R − C | 5 | earlier value | 3 | 31.60 | [29.8, 33.4] | +34.2 / +35.8 / +24.8 | 5.94 | 1006 | 138 | 1500 |
| state | R − C | 5 | kept | 3 | 16.80 | [15.1, 18.5] | +15.1 / +16.2 / +19.1 | 2.03 | 726 | 216 | 1500 |
| state | R − C | 5 | both right | 3 | -11.93 | [-13.6, -10.3] | -14.8 / -14.0 / -7.0 | 4.29 | 256 | 647 | 1500 |
| state | StepDecay − C | 2 | last value | 3 | 0.56 | [-1.1, 2.2] | +0.1 / -6.0 / +7.6 | 6.81 | 440 | 423 | 1500 |
| state | StepDecay − C | 2 | earlier value | 3 | 2.51 | [1.0, 4.0] | +2.2 / +6.2 / -0.9 | 3.54 | 444 | 355 | 1500 |
| state | StepDecay − C | 2 | kept | 3 | 5.69 | [4.0, 7.3] | +8.4 / +3.8 / +4.9 | 2.41 | 551 | 353 | 1500 |
| state | StepDecay − C | 2 | both right | 3 | 4.09 | [2.4, 5.8] | +5.7 / -0.9 / +7.4 | 4.37 | 487 | 382 | 1500 |
| state | StepDecay − C | 3 | last value | 3 | -4.02 | [-5.6, -2.4] | -3.9 / -11.8 / +3.7 | 7.73 | 375 | 521 | 1500 |
| state | StepDecay − C | 3 | earlier value | 3 | 4.73 | [3.2, 6.3] | +3.1 / +9.7 / +1.3 | 4.42 | 495 | 328 | 1500 |
| state | StepDecay − C | 3 | kept | 3 | 5.44 | [3.8, 7.0] | +8.3 / +4.4 / +3.6 | 2.53 | 523 | 347 | 1500 |
| state | StepDecay − C | 3 | both right | 3 | 1.89 | [0.3, 3.5] | +3.7 / -4.1 / +6.0 | 5.28 | 447 | 383 | 1500 |
| state | StepDecay − C | 5 | last value | 3 | -7.47 | [-9.1, -5.8] | -5.9 / -17.7 / +1.1 | 9.50 | 314 | 571 | 1500 |
| state | StepDecay − C | 5 | earlier value | 3 | 7.27 | [5.7, 8.9] | +4.5 / +14.3 / +3.0 | 6.11 | 545 | 296 | 1500 |
| state | StepDecay − C | 5 | kept | 3 | 5.82 | [4.2, 7.4] | +7.7 / +4.4 / +5.4 | 1.67 | 517 | 328 | 1500 |
| state | StepDecay − C | 5 | both right | 3 | 0.51 | [-1.0, 2.1] | +2.3 / -5.1 / +4.3 | 4.99 | 385 | 383 | 1500 |
| state | StepDecay − R | 2 | last value | 3 | 16.13 | [14.3, 18.0] | +17.3 / +15.7 / +15.4 | 1.05 | 749 | 276 | 1500 |
| state | StepDecay − R | 2 | earlier value | 3 | -15.71 | [-17.5, -14.0] | -17.1 / -15.4 / -14.6 | 1.30 | 246 | 719 | 1500 |
| state | StepDecay − R | 2 | kept | 3 | -10.91 | [-12.6, -9.3] | -8.3 / -11.8 / -12.6 | 2.27 | 254 | 609 | 1500 |
| state | StepDecay − R | 2 | both right | 3 | 6.49 | [4.8, 8.2] | +8.7 / +5.1 / +5.7 | 1.90 | 541 | 345 | 1500 |
| state | StepDecay − R | 3 | last value | 3 | 22.31 | [20.5, 24.1] | +24.1 / +20.9 / +21.9 | 1.65 | 869 | 202 | 1500 |
| state | StepDecay − R | 3 | earlier value | 3 | -21.64 | [-23.4, -19.9] | -24.4 / -20.9 / -19.7 | 2.46 | 207 | 844 | 1500 |
| state | StepDecay − R | 3 | kept | 3 | -11.76 | [-13.4, -10.1] | -9.5 / -12.9 / -12.9 | 1.92 | 273 | 645 | 1500 |
| state | StepDecay − R | 3 | both right | 3 | 10.40 | [8.7, 12.1] | +13.1 / +8.0 / +10.1 | 2.54 | 612 | 286 | 1500 |
| state | StepDecay − R | 5 | last value | 3 | 26.78 | [25.0, 28.6] | +31.3 / +22.4 / +26.6 | 4.47 | 917 | 163 | 1500 |
| state | StepDecay − R | 5 | earlier value | 3 | -24.33 | [-26.2, -22.5] | -29.7 / -21.5 / -21.8 | 4.62 | 195 | 884 | 1500 |
| state | StepDecay − R | 5 | kept | 3 | -10.98 | [-12.6, -9.3] | -7.5 / -11.8 / -13.7 | 3.18 | 279 | 629 | 1500 |
| state | StepDecay − R | 5 | both right | 3 | 12.44 | [10.9, 14.0] | +17.1 / +8.9 / +11.3 | 4.24 | 607 | 214 | 1500 |

## One fact changed again and again: which of its values is the answer?

Percent of all answers.

| access | arm | seeds | changes | last value | 1 before it | 2 before it | 3 before it | 4 before it | value in the document | none of these |
|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 2 | 58.62 | 16.02 | – | – | – | 7.11 | 18.24 |
| state | C | 3 | 3 | 60.84 | 13.51 | 7.22 | – | – | 3.91 | 14.51 |
| state | C | 3 | 5 | 63.00 | 11.71 | 5.38 | 3.44 | 2.47 | 1.64 | 12.36 |
| state | R | 3 | 2 | 43.04 | 29.67 | – | – | – | 11.69 | 15.60 |
| state | R | 3 | 3 | 34.51 | 23.09 | 19.38 | – | – | 8.56 | 14.47 |
| state | R | 3 | 5 | 28.76 | 16.13 | 12.29 | 12.00 | 10.51 | 5.31 | 15.00 |
| state | StepDecay | 3 | 2 | 59.18 | 18.44 | – | – | – | 7.20 | 15.18 |
| state | StepDecay | 3 | 3 | 56.82 | 16.33 | 8.87 | – | – | 4.18 | 13.80 |
| state | StepDecay | 3 | 5 | 55.53 | 13.76 | 7.42 | 5.44 | 3.07 | 2.22 | 12.56 |
| full | Direct | 1 | 2 | 93.87 | 6.00 | – | – | – | 0.13 | 0.00 |
| full | Direct | 1 | 3 | 90.93 | 8.27 | 0.67 | – | – | 0.13 | 0.00 |
| full | Direct | 1 | 5 | 96.00 | 1.40 | 2.07 | 0.27 | 0.13 | 0.00 | 0.13 |

## What the wrong answers are

Percent of all answers.

| access | arm | seeds | changes | untouched fact: right | untouched fact: value of another change | untouched fact: another value of the document | untouched fact: anything else | changed fact: right | changed fact: its old value | changed fact: value of another change | changed fact: another value of the document | changed fact: anything else |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 3 | 1 | 54.69 | 5.40 | 30.31 | 9.60 | 62.96 | 14.44 | 0.00 | 14.76 | 7.84 |
| state | C | 3 | 5 | 35.76 | 32.11 | 17.93 | 14.20 | 57.53 | 8.24 | 14.67 | 9.60 | 9.96 |
| state | R | 3 | 1 | 71.42 | 3.89 | 22.38 | 2.31 | 67.20 | 16.87 | 0.00 | 13.36 | 2.58 |
| state | R | 3 | 5 | 56.07 | 23.09 | 16.31 | 4.53 | 63.02 | 13.36 | 9.84 | 9.93 | 3.84 |
| state | StepDecay | 3 | 1 | 59.64 | 5.56 | 27.64 | 7.16 | 66.44 | 14.60 | 0.00 | 12.71 | 6.24 |
| state | StepDecay | 3 | 5 | 41.40 | 28.89 | 18.31 | 11.40 | 59.58 | 10.04 | 13.16 | 9.67 | 7.56 |
| full | Direct | 1 | 1 | 98.53 | 0.27 | 1.20 | 0.00 | 99.07 | 0.87 | 0.00 | 0.07 | 0.00 |
| full | Direct | 1 | 5 | 97.67 | 1.20 | 1.13 | 0.00 | 98.40 | 1.20 | 0.20 | 0.20 | 0.00 |

## Weights of one rule run with another

The trained weights stay, only the carry changes at test time.

| access | arm | seeds | run with the rule of | both right, changes: 1 | both right, changes: 2 | both right, changes: 3 | both right, changes: 5 | kept, changes: 5 | changed, changes: 5 | old value, changes: 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| state | C | 3 | R | 3.49 | 3.58 | 3.42 | 3.36 | 62.13 | 5.29 | 57.84 |
| state | R | 3 | C | 0.18 | 0.11 | 0.04 | 0.00 | 0.13 | 18.76 | 0.33 |
| state | StepDecay | 3 | C | 23.58 | 19.49 | 14.82 | 7.84 | 11.53 | 69.60 | 1.38 |
| state | StepDecay | 3 | R | 12.36 | 11.80 | 11.51 | 11.11 | 59.29 | 18.13 | 45.64 |

## One update that knows nothing about the document

A test-time intervention with five changes. The update of one transition is replaced by its mean over the documents of the batch. If an update writes only its own change, only that fact is lost and its old value comes back.

| access | arm | seeds | mean update used | its fact: new value | its fact: old value | other changed facts right | untouched fact right |
|---|---|---|---|---|---|---|---|
| state | C | 3 | nowhere, as trained | 57.13 | 8.04 | 57.13 | 35.76 |
| state | C | 3 | at transition 1 | 0.18 | 0.13 | 66.29 | 0.16 |
| state | C | 3 | at transition 2 | 0.22 | 0.31 | 53.32 | 0.20 |
| state | C | 3 | at transition 3 | 0.16 | 0.33 | 37.83 | 0.24 |
| state | C | 3 | at transition 4 | 0.24 | 0.44 | 21.01 | 0.36 |
| state | C | 3 | at transition 5 | 0.58 | 0.38 | 0.45 | 0.44 |
| state | R | 3 | nowhere, as trained | 63.44 | 12.99 | 63.44 | 56.07 |
| state | R | 3 | at transition 1 | 0.04 | 54.38 | 75.98 | 54.22 |
| state | R | 3 | at transition 2 | 0.00 | 60.44 | 66.60 | 58.98 |
| state | R | 3 | at transition 3 | 0.02 | 60.16 | 66.13 | 59.31 |
| state | R | 3 | at transition 4 | 0.00 | 59.22 | 65.97 | 59.00 |
| state | R | 3 | at transition 5 | 0.00 | 58.18 | 64.54 | 60.18 |
| state | StepDecay | 3 | nowhere, as trained | 59.07 | 9.88 | 59.07 | 41.40 |
| state | StepDecay | 3 | at transition 1 | 0.07 | 34.96 | 72.86 | 34.31 |
| state | StepDecay | 3 | at transition 2 | 0.04 | 37.07 | 65.05 | 36.42 |
| state | StepDecay | 3 | at transition 3 | 0.29 | 21.69 | 54.10 | 21.44 |
| state | StepDecay | 3 | at transition 4 | 0.36 | 4.53 | 28.93 | 4.96 |
| state | StepDecay | 3 | at transition 5 | 0.42 | 1.44 | 2.29 | 1.47 |

## What do the transitions do to the part of the state that is special to the document?

That part is the difference from the mean over the batch. The cosine compares it with the one in slot 1. The size of the update is relative to the part that is already in the state: near 0 it leaves the memory alone. For C the update is the whole next state. Medians over documents, K=6.

| changes | access | arm | seeds | cosine with slot 1, at slots 2 to 6 | size of the update, after slots 1 to 5 |
|---|---|---|---|---|---|
| 5 | state | C | 3 | 0.68 / 0.60 / 0.54 / 0.49 / 0.44 | 1.96 / 0.99 / 1.03 / 1.05 / 1.03 |
| 5 | state | R | 3 | 0.91 / 0.86 / 0.81 / 0.76 / 0.71 | 0.53 / 0.38 / 0.35 / 0.34 / 0.36 |
| 5 | state | StepDecay | 3 | 0.88 / 0.76 / 0.64 / 0.55 / 0.47 | 0.84 / 0.60 / 0.66 / 0.86 / 1.03 |
| 1 | state | C | 3 | 0.72 / 0.68 / 0.64 / 0.60 / 0.56 | 2.07 / 1.00 / 1.04 / 1.09 / 1.08 |
| 1 | state | R | 3 | 0.97 / 0.93 / 0.89 / 0.87 / 0.82 | 0.31 / 0.12 / 0.13 / 0.15 / 0.27 |
| 1 | state | StepDecay | 3 | 0.94 / 0.82 / 0.71 / 0.65 / 0.59 | 0.66 / 0.49 / 0.63 / 0.88 / 1.16 |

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
