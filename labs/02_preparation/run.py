"""Lab 2: gaps, scaling, coding and choosing columns, before the split and after it.

python labs/02_preparation/run.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from mllabs import data, evaluate, prepare, report, synthetic
from mllabs import style as kz

HERE = Path(__file__).parent
KEPT = 5  # columns left by SelectKBest, as in the first version
COLUMNS = [10, 30, 100, 300, 1000, 3000, 10000]
TABLES = 30  # random tables for every number of columns


def chooser(kept: int = KEPT):
    return SelectKBest(f_classif, k=kept)


def noise_accuracy(columns: int, kept: int = KEPT) -> dict[str, dict[str, float]]:
    """Accuracy on random labels over all tables. The variants differ only in when the columns are chosen."""
    found = {"before the split": [], "inside the pipeline": []}
    for table in range(TABLES):
        X, y = synthetic.noise(100, columns, np.random.default_rng(table))
        splits = evaluate.make_splits(y, repeats=1, seed=table)
        chosen = chooser(kept).fit_transform(X, y)
        early = evaluate.scores(LogisticRegression(), chosen, y, splits, "accuracy")
        late = evaluate.scores(make_pipeline(chooser(kept), LogisticRegression()), X, y, splits, "accuracy")
        found["before the split"].append(early["accuracy"].mean())
        found["inside the pipeline"].append(late["accuracy"].mean())
    return {name: evaluate.summary(values) for name, values in found.items()}


def patients() -> dict:
    """The same question on real patients: few columns and many rows leave little to overfit."""
    X, y = data.thyroid()
    splits = evaluate.make_splits(y, groups=evaluate.same_rows(X))
    steps = VarianceThreshold(), chooser()
    model = LogisticRegression(max_iter=5000)
    ready = make_pipeline(prepare.preparation(X), *steps).fit_transform(X, y)
    early = evaluate.scores(model, ready, y, splits, "roc_auc")["roc_auc"]
    late = evaluate.scores(prepare.pipeline(X, *steps, model), X, y, splits, "roc_auc")["roc_auc"]
    return {
        "rows": len(y),
        "columns": X.shape[1],
        "before the split": evaluate.summary(early),
        "inside the pipeline": evaluate.summary(late),
        "gain from the leak": evaluate.compare(late, early).report(),
    }


def one_wrong_age() -> dict:
    """What a single impossible age does to min-max scaling and to the median."""
    raw, _ = data.thyroid(clean=False)
    clean, _ = data.thyroid()
    others = raw["age"] < data.OLDEST
    return {
        "largest age": raw["age"].max(),
        "largest possible age": clean["age"].max(),
        "largest scaled value of the others": prepare.min_max(raw["age"])[others].max(),
        "median with the error": raw["age"].median(),
        "median without it": clean["age"].median(),
    }


def filling_and_outliers() -> dict:
    """Filling many gaps with one number narrows the quartiles, so ordinary values start to count as outliers."""
    table, _ = data.thyroid()
    t3 = table["T3"]
    return {
        "missing": int(t3.isna().sum()),
        "outliers before filling": prepare.outside_iqr(t3.dropna()),
        "outliers after filling": prepare.outside_iqr(t3.fillna(t3.median())),
    }


def main() -> None:
    kz.use()
    noise = {columns: noise_accuracy(columns) for columns in COLUMNS}
    real = patients()

    fig, ax = plt.subplots(figsize=(10, 5.4))
    for name, color in (("before the split", kz.SERIES[1]), ("inside the pipeline", kz.SERIES[0])):
        values = [noise[c][name]["mean"] * 100 for c in COLUMNS]
        ax.plot(COLUMNS, values, color=color, marker="o")
        ax.annotate(
            f"{name}\n{values[-1]:.0f}%",
            (COLUMNS[-1], values[-1]),
            xytext=(16, 0),
            textcoords="offset points",
            va="center",
            color=kz.INK,
        )
    ax.plot([COLUMNS[0], COLUMNS[-1]], [50, 50], color=kz.MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate("a coin toss, the right answer", (10, 46), color=kz.MUTED)
    ax.set(
        xscale="log",
        xlabel="columns of random numbers, 100 rows",
        ylabel="accuracy, %",
        xlim=(8.5, 11500),
        ylim=(40, 85),
    )
    ax.set_xticks(COLUMNS, [f"{c:,}".replace(",", " ") for c in COLUMNS])
    ax.minorticks_off()
    ax.grid(axis="y")
    kz.title(
        ax,
        "Choosing columns before the split finds patterns in pure noise",
        f"The {KEPT} best columns by F test, logistic regression, 5-fold cross-validation, {TABLES} random tables.",
    )
    kz.save(fig, HERE / "figure.png")

    report.save(
        HERE,
        {
            "noise": noise,
            "noise, 20 columns kept of 10000": noise_accuracy(10000, kept=20),
            "patients": real,
            "one wrong age": one_wrong_age(),
            "filling T3": filling_and_outliers(),
        },
    )


if __name__ == "__main__":
    main()
