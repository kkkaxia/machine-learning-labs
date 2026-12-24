"""Choosing the probability above which a rare case is reported."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import cross_val_predict

from mllabs.evaluate import make_splits


@dataclass(frozen=True)
class Decision:
    """What happens when every probability from the threshold up is reported as positive."""

    recall: float
    precision: float
    accuracy: float
    reported: float


def decide(y, probability, threshold: float = 0.5) -> Decision:
    y, answer = np.asarray(y), np.asarray(probability) >= threshold
    (_, false_alarms), (missed, found) = confusion_matrix(y, answer, labels=[0, 1])
    return Decision(
        recall=float(found / (found + missed)),
        precision=float(found / max(found + false_alarms, 1)),
        accuracy=float((answer == y).mean()),
        reported=float(answer.mean()),
    )


def unseen_probabilities(model, X, y, *, groups=None, folds: int = 5) -> np.ndarray:
    """Probability of the rare case for every row, given by a copy of the model that has not seen the row.

    With groups, the copy has not seen any other row of the same group either.
    """
    inner = make_splits(y, groups=groups, folds=folds, repeats=1)
    return cross_val_predict(model, X, y, cv=inner, method="predict_proba")[:, 1]


def threshold_for_recall(y, probability, recall: float) -> float:
    """The highest threshold that still finds the wanted share of positive cases."""
    positive = np.sort(np.asarray(probability)[np.asarray(y) == 1])[::-1]
    return float(positive[int(np.ceil(recall * len(positive))) - 1])


def threshold_for_costs(missed: float, false_alarm: float) -> float:
    """Best threshold for calibrated probabilities when both mistakes have a price."""
    return false_alarm / (false_alarm + missed)


def cost(y, probability, threshold: float, *, missed: float, false_alarm: float) -> float:
    """Mean cost per case."""
    y, answer = np.asarray(y), np.asarray(probability) >= threshold
    return float((missed * ((y == 1) & ~answer) + false_alarm * ((y == 0) & answer)).mean())


def lucky_auc(positives: int, negatives: int) -> float:
    """Standard deviation of AUC for a model that guesses at random (the Mann-Whitney formula)."""
    return float(np.sqrt((positives + negatives + 1) / (12 * positives * negatives)))
