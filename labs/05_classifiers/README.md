# Lab 5: comparing classifiers

Five classifiers on red wine in three classes of quality, and on iris flowers. The settings come from the first version, but the forest has 100 trees
instead of 300.

![F1 of six models with copied wines on both sides of the split and on one side, and how often each model was the best in 100 single splits](figure.png)

## Copied rows

The wine table has 1599 rows but only 1359 different wines. The first version removed the copies it found. This shows what they would have cost.

| Model, F1 macro | copies on both sides | copies on one side | Difference |
|---|---:|---:|---|
| random forest | 0.693 | 0.599 | +0.094 |
| k-NN | 0.684 | 0.582 | +0.101 |
| SVM | 0.600 | 0.577 | within noise |
| logistic regression | 0.569 | 0.571 | within noise |
| decision tree | 0.552 | 0.522 | within noise |
| largest class | 0.212 | 0.212 | |

The models that remember single rows gain the most. On random labels the effect can be calculated. If every row has a copy, 1-NN should reach
90%, and it reaches 90.2%. With the copies kept on one side it gets 50.1%.

## One split is not enough

Five models were compared on 100 different test parts of 271 or 272 wines, each time with copies removed.

<img src="../../docs/splits.gif" alt="Animation of F1 on 100 test parts, one after another. The random forest is the best in 54 of them, k-NN in 19, SVM in 15, logistic regression in 11 and the decision tree in 1" width="100%">

- k-NN scored from 0.496 to 0.668 depending on the split. The first version got 0.654 on one test part and 0.606 in cross-validation, and it said
  that the first number was too high.
- The random forest was the best in 54 splits, k-NN in 19, SVM in 15, logistic regression in 11, the tree in 1.
- The forest is better than the tree. Its advantage over k-NN is within noise.

## Searching for parameters

For SVM, 42 combinations of `C` and `gamma` were tried in cross-validation inside every training part. The best one promised 0.594 and got 0.571 on
wines that had no part in the search. The default parameters got 0.582 on the same wines. Both differences are within noise, so the search gave
nothing here.

## Iris

SVM has the highest accuracy (96.0%) and the tree the lowest (94.4%). The difference is within noise. The largest class gives 33.3%.

## Check on a known answer

Two overlapping clouds of points have a known limit of 84.1%, which no classifier can exceed. The five models get from 80.4% to 82.8%.

## Code

[`src/mllabs/models.py`](../../src/mllabs/models.py) and [`src/mllabs/synthetic.py`](../../src/mllabs/synthetic.py), run with
`python labs/05_classifiers/run.py`. It also writes [`splits.csv`](splits.csv), the scores of the five models in every split.
[`animate.py`](animate.py) draws the animation from that file.
