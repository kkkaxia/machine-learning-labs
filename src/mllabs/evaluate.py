"""Repeated cross-validation and an honest answer to the question whether one score is better than another."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.stats import t as student
from sklearn.base import clone
from sklearn.metrics import get_scorer
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold

Split = tuple[np.ndarray, np.ndarray]
SEED = 42


def same_rows(X: pd.DataFrame) -> np.ndarray:
    """Number of the case for every row: identical rows get the same number."""
    return X.groupby(list(X.columns), dropna=False, sort=False).ngroup().to_numpy()


def make_splits(
    y, *, groups=None, classes: bool = True, folds: int = 5, repeats: int = 5, seed: int = SEED
) -> list[Split]:
    """Repeated k-fold splits. With groups, all rows of one group stay on the same side of every split."""
    y = np.asarray(y)
    kinds = {
        (True, False): StratifiedKFold,
        (True, True): StratifiedGroupKFold,
        (False, False): KFold,
        (False, True): GroupKFold,
    }
    kind = kinds[classes, groups is not None]
    return [
        split
        for repeat in range(repeats)
        for split in kind(folds, shuffle=True, random_state=seed + repeat).split(np.zeros((len(y), 1)), y, groups)
    ]


def _rows(X, index):
    return X.iloc[index] if hasattr(X, "iloc") else X[index]


def scores(model, X, y, splits: list[Split], metrics: str | list[str]) -> dict[str, np.ndarray]:
    """Fit a fresh copy of the model on every training part and score it on the part it has not seen."""
    metrics = [metrics] if isinstance(metrics, str) else metrics
    y, scorers = np.asarray(y), {name: get_scorer(name) for name in metrics}
    found = {name: [] for name in metrics}
    for train, test in splits:
        fitted = clone(model).fit(_rows(X, train), y[train])
        for name, scorer in scorers.items():
            found[name].append(scorer(fitted, _rows(X, test), y[test]))
    return {name: np.array(values) for name, values in found.items()}


@dataclass(frozen=True)
class Difference:
    """Mean difference of two sets of scores with half the width of its 95% interval."""

    mean: float
    margin: float

    @property
    def within_noise(self) -> bool:
        return abs(self.mean) <= self.margin

    def report(self) -> dict:
        return {**asdict(self), "verdict": "within noise" if self.within_noise else "larger than noise"}


def compare(first: np.ndarray, second: np.ndarray, *, folds: int = 5, paired: bool = True) -> Difference:
    """How much the second set of cross-validation scores is higher than the first.

    Training parts of repeated cross-validation overlap, so the usual standard error is far too small. The variance
    is therefore multiplied by 1/n + 1/(folds - 1), the correction of Nadeau and Bengio (2003). Paired means that
    both sets come from the same splits.
    """
    first, second = np.asarray(first), np.asarray(second)
    spread = (second - first).var(ddof=1) if paired else first.var(ddof=1) + second.var(ddof=1)
    error = np.sqrt(spread * (1 / len(first) + 1 / (folds - 1)))
    return Difference(float(second.mean() - first.mean()), float(error * student.ppf(0.975, len(first) - 1)))


def summary(values: np.ndarray) -> dict[str, float]:
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1))}
