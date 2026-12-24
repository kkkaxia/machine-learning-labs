"""Filling gaps, scaling and coding. Everything is learned inside a pipeline, from the training part only."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def preparation(X: pd.DataFrame) -> ColumnTransformer:
    """Median and z-score for numbers, one column per value for words. Columns are chosen by their type."""
    numbers = list(X.select_dtypes("number"))
    words = [c for c in X if c not in numbers]
    steps = [("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers)]
    if words:
        coder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        steps.append(("words", make_pipeline(SimpleImputer(strategy="most_frequent"), coder), words))
    return ColumnTransformer(steps, verbose_feature_names_out=False)


def pipeline(X: pd.DataFrame, *steps) -> Pipeline:
    """Preparation for the columns of X, followed by the given steps."""
    return make_pipeline(preparation(X), *steps)


def outside_iqr(values: pd.Series) -> int:
    """How many values lie more than 1.5 interquartile ranges below Q1 or above Q3."""
    low, high = values.quantile([0.25, 0.75])
    reach = 1.5 * (high - low)
    return int(((values < low - reach) | (values > high + reach)).sum())


def min_max(values: pd.Series) -> np.ndarray:
    return ((values - values.min()) / (values.max() - values.min())).to_numpy()
