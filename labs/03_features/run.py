"""Lab 3: features from sentences, pictures and time series, and principal components.

python labs/03_features/run.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from skimage import data as pictures
from sklearn.datasets import load_wine
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from mllabs import data, evaluate, features, report, synthetic
from mllabs import style as kz

HERE = Path(__file__).parent
WORDS = {
    "all words": features.words,
    "stems": features.stems,
    "without stop words": features.words_without,
    "without stop words, negations kept": features.words_keeping_negations,
}
SQUARE_EDGE = 60
OTHER_EDGES = (60, 100, 200, 250)  # the share of lost edges depends on the limit
EDGE = 150  # length of the gradient from which a pixel of a photo counts as an edge


def sentiment() -> dict:
    """Accuracy on review sentences for four ways of cutting them into words."""
    text, positive = data.sentences()
    splits = evaluate.make_splits(positive, groups=pd.factorize(text)[0])
    found = {}
    for name, analyzer in WORDS.items():
        model = make_pipeline(TfidfVectorizer(analyzer=analyzer), LogisticRegression(max_iter=1000))
        found[name] = evaluate.scores(model, text, positive, splits, "accuracy")["accuracy"]
    everything = found["all words"]
    return {
        "sentences": len(text),
        "largest class": float(max(positive.mean(), 1 - positive.mean())),
        "accuracy": {name: evaluate.summary(values) for name, values in found.items()},
        "against all words": {
            name: evaluate.compare(everything, values).report() for name, values in found.items() if name != "all words"
        },
        "negations returned to the text": evaluate.compare(
            found["without stop words"], found["without stop words, negations kept"]
        ).report(),
    }


def kept_edges(picture: np.ndarray, limit: float) -> float:
    """Share of the edge pixels that survive when negative differences are cut off."""
    whole, cut = (features.edge_pixels(picture, clipped=c, limit=limit) for c in (False, True))
    return float((whole & cut).sum() / whole.sum())


def monthly_co2() -> pd.Series:
    """Carbon dioxide on Mauna Loa, monthly means of whole years 1959 to 2001."""
    weekly = sm.datasets.co2.load_pandas().data["co2"]
    return weekly.resample("MS").mean().interpolate()["1959":]


def yearly_rank(values: np.ndarray, *, detrend: bool) -> int:
    """Place of the 12-month period among all periods, 1 is the strongest."""
    periods, amplitude = features.spectrum(values, detrend=detrend)
    yearly = amplitude[np.isclose(periods, 12)][0]
    return int((amplitude > yearly).sum()) + 1


def seasons(co2: np.ndarray) -> dict:
    planted = synthetic.season(240, 12, trend=1.5, height=20, scatter=8, rng=np.random.default_rng(3))
    return {
        "planted period": 12,
        "found in the made-up series, trend removed": features.main_period(planted),
        "found in the made-up series, trend left in": features.main_period(planted, detrend=False),
        "months of CO2": len(co2),
        "strongest period of CO2, trend removed": features.main_period(co2),
        "strongest period of CO2, trend left in": features.main_period(co2, detrend=False),
        "place of the year, trend removed": yearly_rank(co2, detrend=True),
        "place of the year, trend left in": yearly_rank(co2, detrend=False),
    }


def components() -> dict:
    X, _ = data.wine()
    return {
        "wine quality, 11 measurements": features.explained(X),
        "wine quality, row number added": features.explained(X.assign(row=np.arange(len(X)))),
        "the other wine table, 13 measurements": features.explained(load_wine().data),
    }


def main() -> None:
    kz.use()
    text = sentiment()
    square, co2 = synthetic.bright_square(), monthly_co2()
    camera = pictures.camera()
    edges = {
        "square": kept_edges(square, SQUARE_EDGE),
        "photo of a cameraman": kept_edges(camera, EDGE),
        "photo of coins": kept_edges(pictures.coins(), EDGE),
        "photo of a cameraman, other limits": {str(limit): kept_edges(camera, limit) for limit in OTHER_EDGES},
    }

    fig = plt.figure(figsize=(12.5, 7.2))
    top = fig.add_gridspec(1, 2, left=0.24, right=0.97, top=0.86, bottom=0.55, width_ratios=[1, 1.02], wspace=0.24)
    ax = fig.add_subplot(top[0])
    order = sorted(WORDS, key=lambda name: -text["accuracy"][name]["mean"])
    values = [text["accuracy"][name]["mean"] * 100 for name in order]
    kz.hbar(ax, order, values, highlight=["without stop words"], fmt="{:.1f}%")
    kz.tag(ax, "sentiment of sentences, a guess gives 50%")

    pair = top[1].subgridspec(1, 2, wspace=0.06)
    for i, (name, cut) in enumerate((("signed gradient", False), ("cut to 0..255", True))):
        ax = fig.add_subplot(pair[i])
        crop = pictures.camera()[60:310, 130:380]
        kz.picture(ax, features.gradient(crop, clipped=cut), name, dark=not cut, vmin=0, vmax=400, cmap="gray_r")
        ax.set_anchor("N")

    ax = fig.add_axes((0.075, 0.09, 0.895, 0.36))
    for detrend, color, label in (
        (False, kz.QUIET, "trend left in"),
        (True, kz.SERIES[0], "trend removed"),
    ):
        periods, amplitude = features.spectrum(co2.to_numpy(), detrend=detrend)
        ax.plot(periods, amplitude, color=color, label=label)
    ax.annotate("one year", (12, amplitude[np.isclose(periods, 12)][0]), xytext=(8, 2), textcoords="offset points")
    ax.set(
        xscale="log",
        xlim=(550, 2),
        ylim=(0, 20),
        yticks=range(0, 21, 5),
        xlabel="period, months",
        ylabel="amplitude, ppm",
    )
    ax.set_xticks([500, 200, 100, 50, 24, 12, 6, 3], ["500", "200", "100", "50", "24", "12", "6", "3"])
    ax.minorticks_off()
    ax.grid(axis="y")
    ax.legend(loc="upper right", labelcolor=kz.INK)
    kz.tag(ax, "carbon dioxide on mauna loa, 1959 to 2001")
    kz.heading(
        fig,
        "Three small habits that throw information away",
        "Removing every stop word, cutting negative differences to zero, a Fourier transform with the trend left in.",
        x=0.02,
        y=0.94,
    )
    kz.save(fig, HERE / "figure.png")

    report.save(
        HERE,
        {
            "sentiment": text,
            "share of edges kept after clipping": edges,
            "seasons": seasons(co2.to_numpy()),
            "variance kept by two components": components(),
        },
    )


if __name__ == "__main__":
    main()
