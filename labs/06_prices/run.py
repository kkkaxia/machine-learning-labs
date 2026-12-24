"""Lab 6: car prices. The error in dollars, next to the median price, for known makes and for a make never seen.

python labs/06_prices/run.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression

from mllabs import data, evaluate, models, report, synthetic
from mllabs import style as kz

HERE = Path(__file__).parent
TREES = 100
ERROR = "neg_mean_absolute_error"
RANDOM, NEW_MAKE = "random split", "make never seen"


def errors(X, price) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Mean absolute error and R2 of every model, once per test part."""
    kinds = {
        RANDOM: evaluate.make_splits(price, classes=False),
        NEW_MAKE: evaluate.make_splits(price, groups=X["make"], classes=False),
    }
    return {
        kind: {
            name: evaluate.scores(model, X, price, splits, [ERROR, "r2"])
            for name, model in models.regressors(X, trees=TREES).items()
        }
        for kind, splits in kinds.items()
    }


def describe(found: dict) -> dict:
    """Errors in dollars and the share of the median's error that a model removes."""
    baseline = -found[models.MEDIAN][ERROR].mean()
    return {
        name: {
            "error, $": evaluate.summary(-values[ERROR]),
            "error of the median removed": 1 + values[ERROR].mean() / baseline,
            "R2": evaluate.summary(values["r2"]),
        }
        for name, values in found.items()
    }


def planted() -> dict:
    """Prices built from known coefficients: does the regression give them back?"""
    X, price = synthetic.prices(1000, 1500, np.random.default_rng(6))
    fitted = LinearRegression().fit(X, price)
    return {
        "planted": synthetic.PLANTED,
        "found": dict(zip(X.columns, fitted.coef_, strict=True)),
        "scatter put in, $": 1500,
        "scatter found, $": (price - fitted.predict(X)).std(ddof=4),
    }


def draw(results: dict) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.2))
    names = list(results[RANDOM])
    for kind, shift, color in ((RANDOM, -0.17, kz.SERIES[0]), (NEW_MAKE, 0.17, kz.SERIES[1])):
        values = [results[kind][name]["error, $"]["mean"] for name in names]
        rows = np.arange(len(names)) + shift
        ax.barh(rows, values, height=0.3, color=color, label=kind)
        for row, value in zip(rows, values, strict=True):
            ax.text(
                value + 60, row, f"{value:,.0f}".replace(",", " "), va="center_baseline", family=kz.MONO, fontsize=10
            )
    ax.set_yticks(range(len(names)), names, color=kz.INK, va="center_baseline")
    ax.invert_yaxis()
    ax.set_xticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower right", labelcolor=kz.INK)
    kz.title(
        ax,
        "For a make it has never seen, linear regression errs twice as much",
        "Mean error in dollars, 201 cars of 1985, 22 makes. The median price needs no model at all.",
    )
    kz.save(fig, HERE / "figure.png")


def main() -> None:
    kz.use()
    X, price = data.cars()
    found = errors(X, price)
    results = {kind: describe(values) for kind, values in found.items()}
    draw(results)

    def gap(kind: str, first: str, second: str) -> dict:
        return evaluate.compare(-found[kind][first][ERROR], -found[kind][second][ERROR]).report()

    report.save(
        HERE,
        {
            "cars": len(price),
            "makes": X["make"].nunique(),
            "median price, $": price.median(),
            **results,
            "log of price against price": {
                kind: gap(kind, "linear, all columns", "linear, log of price") for kind in found
            },
            "forest against log of price": {kind: gap(kind, "linear, log of price", "random forest") for kind in found},
            "error added by a make never seen, $": {
                name: evaluate.compare(-found[RANDOM][name][ERROR], -values[ERROR], paired=False).report()
                for name, values in found[NEW_MAKE].items()
            },
            "planted coefficients": planted(),
        },
    )


if __name__ == "__main__":
    main()
