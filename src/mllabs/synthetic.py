"""Made-up data for which the right answer is known before any model sees it."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def noise(rows: int, columns: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Random numbers with random labels, half zeros and half ones. No honest model can beat 50%."""
    return rng.normal(size=(rows, columns)), rng.permutation(np.arange(rows) % 2)


def two_clouds(rows: int, distance: float, rng: np.random.Generator, columns: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Two round Gaussian clouds; the centres are `distance` standard deviations apart."""
    y = rng.permutation(np.arange(rows) % 2)
    X = rng.normal(size=(rows, columns))
    X[:, 0] += y * distance
    return X, y


def best_accuracy(distance: float) -> float:
    """The accuracy that no classifier can exceed on `two_clouds`."""
    return float(norm.cdf(distance / 2))


def with_copies(
    X: np.ndarray, y: np.ndarray, share: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Append a second copy of a share of the rows. The third array says which rows are the same case."""
    chosen = rng.choice(len(y), round(share * len(y)), replace=False)
    index = np.concatenate([np.arange(len(y)), chosen])
    return X[index], y[index], index


def noise_with_copies_accuracy(share: float, folds: int) -> float:
    """Accuracy of 1-NN on random labels when a share of the cases occurs twice and folds are random.

    A copied case has its twin in the training part with probability (folds - 1) / folds and is then answered from
    memory. Everything else is a coin toss. The twin's chance ignores the finite number of rows, a small difference.
    """
    copied_rows = 2 * share / (1 + share)
    return 0.5 + 0.5 * copied_rows * (folds - 1) / folds


def season(length: int, period: int, trend: float, height: float, scatter: float, rng: np.random.Generator):
    """A straight trend plus a sine wave of a known period plus noise."""
    time = np.arange(length)
    return trend * time + height * np.sin(2 * np.pi * time / period) + rng.normal(0, scatter, length)


def bright_square(size: int = 60, dark: int = 60, bright: int = 180) -> np.ndarray:
    """A gray picture with one bright square, so all four sides are equally strong edges."""
    picture = np.full((size, size), dark, dtype=np.uint8)
    picture[size // 4 : -size // 4, size // 4 : -size // 4] = bright
    return picture


PLANTED = {"horsepower": 90.0, "weight": 4.0, "diesel": 2000.0}


def prices(rows: int, scatter: float, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.Series]:
    """Car prices built from the PLANTED coefficients, an intercept of 1000 and noise."""
    X = pd.DataFrame(
        {
            "horsepower": rng.uniform(50, 250, rows),
            "weight": rng.uniform(1500, 4000, rows),
            "diesel": rng.integers(0, 2, rows),
        }
    )
    y = 1000 + sum(X[name] * value for name, value in PLANTED.items()) + rng.normal(0, scatter, rows)
    return X, y


def chances(rows: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Honest probabilities of a rare event and the events drawn from them."""
    p = 1 / (1 + np.exp(-rng.normal(-3, 1.5, rows)))
    return p, (rng.random(rows) < p).astype(int)
