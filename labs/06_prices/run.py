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
OTHER_SEEDS = range(100, 200, 10)  # is a conclusion the same when the cars are divided in another way?


def errors(X, price, seed: int = evaluate.SEED) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Mean absolute error and R2 of every model, once per test part. Identical cars stay on one side."""
    kinds = {
        RANDOM: evaluate.make_splits(price, groups=evaluate.same_rows(X), classes=False, seed=seed),
        NEW_MAKE: evaluate.make_splits(price, groups=X["make"], classes=False, seed=seed),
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


def questions(found: dict) -> dict[str, evaluate.Difference]:
    """The comparisons this lab talks about, in dollars."""

    def error(kind: str, name: str) -> np.ndarray:
        return -found[kind][name][ERROR]

    added = {
        f"error added by a make never seen, {name}": evaluate.compare(
            error(RANDOM, name), error(NEW_MAKE, name), paired=False
        )
        for name in found[RANDOM]
    }
    pairs = ((models.LINEAR, models.RIDGE), (models.RIDGE, models.RIDGE_LOG), (models.RIDGE_LOG, models.FOREST))
    return added | {
        f"{second} against {first}, {kind}": evaluate.compare(error(kind, first), error(kind, second))
        for first, second in pairs
        for kind in found
    }


def other_seeds(X, price) -> dict:
    """The same questions on ten other ways of dividing the cars."""
    rounds = [errors(X, price, seed) for seed in OTHER_SEEDS]
    answers = [questions(found) for found in rounds]
    return {
        "ways of dividing the cars": len(rounds),
        "error, lowest and highest": {
            kind: {name: _ends([-found[kind][name][ERROR].mean() for found in rounds]) for name in rounds[0][kind]}
            for kind in rounds[0]
        },
        "answers": {
            question: {
                "lowest and highest": _ends([answer[question].mean for answer in answers]),
                "times larger than noise": sum(not answer[question].within_noise for answer in answers),
            }
            for question in answers[0]
        },
    }


def _ends(values: list[float]) -> list[float]:
    return [min(values), max(values)]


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
    fig, ax = plt.subplots(figsize=(11, 6))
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
        "For a make it has never seen, linear regression errs more than twice as much",
        "Mean error in dollars, 201 cars of 1985, 22 makes. The median price needs no model at all.",
    )
    kz.save(fig, HERE / "figure.png")


def main() -> None:
    kz.use()
    X, price = data.cars()
    found = errors(X, price)
    results = {kind: describe(values) for kind, values in found.items()}
    draw(results)

    report.save(
        HERE,
        {
            "cars": len(price),
            "makes": X["make"].nunique(),
            "median price, $": price.median(),
            **results,
            "differences, $": {question: answer.report() for question, answer in questions(found).items()},
            "divided in other ways, $": other_seeds(X, price),
            "planted coefficients": planted(),
        },
    )


if __name__ == "__main__":
    main()
