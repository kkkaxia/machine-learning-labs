"""Lab 4: logistic regression on rare cases, where accuracy says little, and choosing the threshold.

python labs/04_logistic/run.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_auc_score

from mllabs import data, evaluate, features, prepare, report, synthetic, thresholds
from mllabs import style as kz

HERE = Path(__file__).parent
TABLES = {
    "thyroid tests, sick": data.thyroid,
    "phone company, left": data.churn,
    "tumours, malignant": data.tumours,
}
METRICS = ["accuracy", "recall", "precision", "roc_auc"]
WANTED = 0.9  # share of rare cases that has to be found
MISSED, FALSE_ALARM = 9, 1  # made-up prices of both mistakes


def model(X, *, balanced: bool = False):
    return prepare.pipeline(X, LogisticRegression(class_weight="balanced" if balanced else None, max_iter=5000))


def threshold_from_training_part(X, y, cases, splits) -> dict:
    """Choose the threshold without the test part, then see what it does there."""
    chosen, found = [], []
    for train, test in splits:
        X_train, y_train = X.iloc[train], y.iloc[train]
        inner = thresholds.unseen_probabilities(model(X), X_train, y_train, groups=cases[train])
        chosen.append(thresholds.threshold_for_recall(y_train, inner, WANTED))
        probability = model(X).fit(X_train, y_train).predict_proba(X.iloc[test])[:, 1]
        found.append(thresholds.decide(y.iloc[test], probability, chosen[-1]))
    names = ("recall", "precision", "accuracy", "reported")
    return {
        "threshold": evaluate.summary(chosen),
        **{name: evaluate.summary([getattr(decision, name) for decision in found]) for name in names},
    }


def study(X, y) -> dict:
    cases = evaluate.same_rows(X)
    splits = evaluate.make_splits(y, groups=cases)
    plain = evaluate.scores(model(X), X, y, splits, METRICS)
    balanced = evaluate.scores(model(X, balanced=True), X, y, splits, METRICS)
    return {
        "rows": len(y),
        "share of rare cases": y.mean(),
        "accuracy of always answering no": 1 - y.mean(),
        "threshold 0.5": {name: evaluate.summary(values) for name, values in plain.items()},
        "balanced weights": {name: evaluate.summary(values) for name, values in balanced.items()},
        "AUC gained by balanced weights": evaluate.compare(plain["roc_auc"], balanced["roc_auc"]).report(),
        f"threshold for {WANTED:.0%} recall": threshold_from_training_part(X, y, cases, splits),
    }


def age_groups() -> dict:
    """The question of the first version: do age groups help a model that already knows the age?"""
    X, y = data.thyroid()
    grouped = X.assign(age_group=features.age_groups(X["age"]).astype(object))
    splits = evaluate.make_splits(y, groups=evaluate.same_rows(X))
    before, after = (evaluate.scores(model(t), t, y, splits, "roc_auc")["roc_auc"] for t in (X, grouped))
    return {
        "without": evaluate.summary(before),
        "with": evaluate.summary(after),
        "gain": evaluate.compare(before, after).report(),
    }


def random_model(positives: int, negatives: int, draws: int = 4000) -> dict:
    """AUC of a model that knows nothing, by formula and by drawing random answers."""
    rng = np.random.default_rng(4)
    y = np.repeat([1, 0], [positives, negatives])
    drawn = [roc_auc_score(y, rng.random(len(y))) for _ in range(draws)]
    return {"sd by formula": thresholds.lucky_auc(positives, negatives), "sd of random answers": np.std(drawn, ddof=1)}


def known_costs() -> dict:
    """With honest probabilities the cheapest threshold is known: false alarm / (false alarm + missed)."""
    p, y = synthetic.chances(200_000, np.random.default_rng(4))
    price = {"missed": MISSED, "false_alarm": FALSE_ALARM}
    grid = np.arange(0.01, 0.6, 0.01)
    costs = [thresholds.cost(y, p, t, **price) for t in grid]
    theory = thresholds.threshold_for_costs(**price)
    return {
        "best threshold by formula": theory,
        "best threshold found": grid[int(np.argmin(costs))],
        "cost at the formula": thresholds.cost(y, p, theory, **price),
        "cost at 0.5": thresholds.cost(y, p, 0.5, **price),
    }


def draw(results: dict, curves: dict) -> None:
    fig = plt.figure(figsize=(12.5, 5.4))
    left, right = fig.add_axes((0.15, 0.13, 0.36, 0.64)), fig.add_axes((0.6, 0.13, 0.37, 0.64))
    for row, table in enumerate(results.values()):
        low = min(table["threshold 0.5"]["recall"]["mean"], table["accuracy of always answering no"]) * 100
        left.plot([low, table["threshold 0.5"]["accuracy"]["mean"] * 100], [row, row], color=kz.GRID, linewidth=5)
        for value, color, name in (
            (table["accuracy of always answering no"], kz.QUIET, 'accuracy of always "no"'),
            (table["threshold 0.5"]["accuracy"]["mean"], kz.INK, "accuracy of the model"),
            (table["threshold 0.5"]["recall"]["mean"], kz.ACCENT, "rare cases found"),
        ):
            left.plot(value * 100, row, "o", color=color, markersize=11, label=name if row == 0 else None)
    left.set_yticks(range(len(results)), [n.replace(", ", "\n") for n in results], color=kz.INK)
    left.set(xlim=(40, 101), ylim=(2.5, -0.5), xlabel="%")
    left.grid(axis="x")
    left.spines["left"].set_visible(False)
    left.legend(
        loc="lower left", bbox_to_anchor=(-0.36, 1.0), ncol=3, labelcolor=kz.INK, columnspacing=1, handletextpad=0.1
    )

    for (name, (y, p)), color in zip(curves.items(), kz.SERIES, strict=False):
        precision, recall, _ = precision_recall_curve(y, p)
        right.plot(recall * 100, precision * 100, color=color, label=name.split(",")[0])
        decision = thresholds.decide(y, p)
        right.plot(decision.recall * 100, decision.precision * 100, "o", color=color, markersize=9)
    right.set(xlim=(0, 101), ylim=(0, 102), xlabel="rare cases found, %", ylabel="reports that are right, %")
    right.grid(axis="y")
    right.legend(loc="lower left", labelcolor=kz.INK)
    kz.tag(right, "every threshold, dot at 0.5")
    kz.heading(
        fig,
        "97% accuracy, and four sick patients in ten are missed",
        "Logistic regression on three open tables, 5-fold cross-validation repeated five times.",
        x=0.03,
        y=0.89,
    )
    kz.save(fig, HERE / "figure.png")


def main() -> None:
    kz.use()
    results, curves = {}, {}
    for name, load in TABLES.items():
        X, y = load()
        results[name] = study(X, y)
        curves[name] = y, thresholds.unseen_probabilities(model(X), X, y, groups=evaluate.same_rows(X))
    draw(results, curves)
    report.save(
        HERE,
        {
            "tables": results,
            "age groups added to age": age_groups(),
            "random model, 256 good and 400 bad samples": random_model(256, 400),
            "known costs": known_costs(),
        },
    )


if __name__ == "__main__":
    main()
