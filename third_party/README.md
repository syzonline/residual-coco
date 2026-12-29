# Code of others, unchanged

`schema_guided_dst/metrics.py` and `evaluate.py` are the official scorer of the Schema-Guided Dialogue challenge (DSTC8), from
[google-research at commit 5b09c22](https://github.com/google-research/google-research/tree/5b09c22d73a9d35eb6c5d2a99b95677a45053466/schema_guided_dst),
under the Apache License 2.0 that is named at the top of both files. They are byte-identical copies:

| File | SHA-256 |
|---|---|
| `metrics.py` | `709667d982b99d1bf1f2be48fc47418b7b7fc9a5f1c43e9fe8dd987828a51df5` |
| `evaluate.py` | `b051d61c806c038af494bf7bdd7c3393b3cedb9d0271e2fbced6ea6d57853604` |

`recall/dialogue.py` calls `metrics.py` directly. `evaluate.py` needs TensorFlow 1 for reading files, so `scripts/check_sgd_scorer.py` runs its
aggregation with a small stand-in for that and compares the result with ours. `fuzzywuzzy` runs without `python-Levenshtein`, as in the
scorer's own requirements, because the two give slightly different ratios.
