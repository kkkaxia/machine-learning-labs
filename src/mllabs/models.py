"""The models of labs 5 and 6 with their settings in one place."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from mllabs.evaluate import SEED
from mllabs.prepare import pipeline

BASELINE = "largest class"
MEDIAN = "median price"
LINEAR = "linear regression"
RIDGE, RIDGE_LOG = "ridge", "ridge, log of price"
FOREST = "random forest"


def classifiers(*, neighbours: int = 15, depth: int = 6, leaf: int = 10, trees: int = 200) -> dict:
    """Five classifiers after the simplest possible answer.

    The settings come from the first version of lab 5, except for the forest: it had 300 trees there.
    """
    return {
        BASELINE: DummyClassifier(strategy="most_frequent"),
        "decision tree": DecisionTreeClassifier(
            max_depth=depth, min_samples_leaf=leaf, class_weight="balanced", random_state=SEED
        ),
        "logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)
        ),
        "SVM": svm(),
        "random forest": RandomForestClassifier(trees, class_weight="balanced", random_state=SEED, n_jobs=2),
        "k-NN": make_pipeline(StandardScaler(), KNeighborsClassifier(neighbours, weights="distance")),
    }


def svm(C: float = 1.0, gamma: float | str = "scale"):
    return make_pipeline(StandardScaler(), SVC(C=C, gamma=gamma, class_weight="balanced"))


def _log(model) -> TransformedTargetRegressor:
    return TransformedTargetRegressor(model, func=np.log, inverse_func=np.exp)


def regressors(X: pd.DataFrame, *, trees: int = 200) -> dict:
    """Models of the price. The best column and the penalty of ridge are chosen again in every training part."""
    ridge = RidgeCV(np.logspace(-2, 3, 11))
    return {
        MEDIAN: DummyRegressor(strategy="median"),
        "line, one column": pipeline(X, SelectKBest(f_regression, k=1), LinearRegression()),
        LINEAR: pipeline(X, LinearRegression()),
        RIDGE: pipeline(X, ridge),
        RIDGE_LOG: _log(pipeline(X, ridge)),
        FOREST: pipeline(X, RandomForestRegressor(trees, random_state=SEED, n_jobs=2)),
    }
