"""Features from numbers, sentences, pictures and time series."""

from __future__ import annotations

import re
from functools import cache

import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer
from scipy.ndimage import correlate
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.preprocessing import StandardScaler

NEGATIONS = {"no", "not", "nor", "never", "none", "cannot", "nothing", "without"}
PREWITT = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])

_stem = cache(PorterStemmer().stem)


def age_groups(age: pd.Series) -> pd.Series:
    """The four age groups of lab 3. Both ends of the first interval belong to it."""
    names = ["Child", "YoungAdult", "Adult", "Senior"]
    return pd.cut(age, [0, 17, 30, 64, 120], labels=names, include_lowest=True)


def words(text: str) -> list[str]:
    """Lower-case words; "don't" becomes "do", "not", so that a negation is always a word of its own."""
    text = re.sub(r"\bcan't\b", "can not", text.lower().replace("\u2019", "'"))
    return re.findall(r"[a-z]+", re.sub(r"\bwon't\b", "will not", text).replace("n't", " not"))


def words_without(text: str, *, stop: frozenset[str] = ENGLISH_STOP_WORDS) -> list[str]:
    return [w for w in words(text) if w not in stop]


def words_keeping_negations(text: str) -> list[str]:
    return words_without(text, stop=ENGLISH_STOP_WORDS - NEGATIONS)


def stems(text: str) -> list[str]:
    return [_stem(w) for w in words(text)]


def gradient(picture: np.ndarray, *, clipped: bool = False) -> np.ndarray:
    """Length of the brightness gradient (Prewitt).

    clipped repeats what cv2.filter2D does to an 8-bit picture: results below 0 or above 255 are cut off, so every
    edge that goes from bright to dark disappears.
    """
    across, down = (correlate(picture.astype(float), kernel, mode="nearest") for kernel in (PREWITT, PREWITT.T))
    if clipped:
        return np.clip(np.clip(across, 0, 255) + np.clip(down, 0, 255), 0, 255)
    return np.hypot(across, down)


def edge_pixels(picture: np.ndarray, *, clipped: bool = False, limit: float = 60) -> np.ndarray:
    return gradient(picture, clipped=clipped) > limit


def spectrum(values: np.ndarray, *, detrend: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Periods and amplitudes of a series. A straight line is removed first unless detrend is off."""
    values = np.asarray(values, dtype=float)
    time = np.arange(len(values))
    values = values - (np.polyval(np.polyfit(time, values, 1), time) if detrend else values.mean())
    amplitude = np.abs(np.fft.rfft(values))[1:] * 2 / len(values)
    return len(values) / np.arange(1, len(amplitude) + 1), amplitude


def main_period(values: np.ndarray, *, detrend: bool = True) -> float:
    periods, amplitude = spectrum(values, detrend=detrend)
    return float(periods[amplitude.argmax()])


def explained(X: pd.DataFrame | np.ndarray, components: int = 2) -> float:
    """Share of the variance kept by the first principal components of standardised columns."""
    fitted = PCA(components, svd_solver="full").fit(StandardScaler().fit_transform(X))
    return float(fitted.explained_variance_ratio_.sum())
