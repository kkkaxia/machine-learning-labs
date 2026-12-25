"""Lab 5: five classifiers on wine and iris, repeated rows, a single split and the search for parameters.

python labs/05_classifiers/run.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from mllabs import data, evaluate, models, report, synthetic
from mllabs import style as kz

HERE = Path(__file__).parent
F1 = "f1_macro"
TREES = 100
SINGLE_SPLITS = 100  # one test part of 20% each, as in the first version
GRID = {"svc__C": [0.1, 0.5, 1, 2, 5, 10, 50], "svc__gamma": ["scale", 0.01, 0.05, 0.1, 0.3, 1]}


def repeated_rows() -> dict:
    """240 rows of the wine table are copies. Random folds put a wine and its copy on both sides of the split."""
    X, y = data.wine()
    wines = evaluate.same_rows(X)
    everywhere = evaluate.make_splits(y)
    apart = evaluate.make_splits(y, groups=wines)
    found = {}
    for name, model in models.classifiers(trees=TREES).items():
        loose, strict = (evaluate.scores(model, X, y, splits, F1)[F1] for splits in (everywhere, apart))
        found[name] = {
            "copies on both sides": evaluate.summary(loose),
            "copies on one side": evaluate.summary(strict),
            "gain from copies": evaluate.compare(strict, loose, paired=False).report(),
        }
    return {"rows": len(y), "different wines": int(wines.max()) + 1, "models": found}


def different_wines():
    X, y = data.wine()
    keep = ~X.duplicated()
    return X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)


def single_splits() -> dict:
    """How far one test part may lie from the average, and how often it points at another best model.

    The scores of every split go to splits.csv, from which animate.py draws them. Four digits are not enough
    there: in one split they make the two best models equal.
    """
    X, y = different_wines()
    splits = evaluate.make_splits(y, repeats=SINGLE_SPLITS // 5)
    chosen = {n: m for n, m in models.classifiers(trees=TREES).items() if n != models.BASELINE}
    found = {name: evaluate.scores(model, X, y, splits, F1)[F1] for name, model in chosen.items()}
    pd.DataFrame(found).to_csv(HERE / "splits.csv", index=False, float_format="%.6f", lineterminator="\n")
    table = np.array(list(found.values()))
    winners = [list(found)[i] for i in table.argmax(axis=0)]
    k = found["k-NN"]
    return {
        "splits": len(splits),
        "wines in a test part": len(splits[0][1]),
        "F1": {name: evaluate.summary(values) for name, values in found.items()},
        "k-NN, lowest and highest": [k.min(), k.max()],
        "times the best model": {name: winners.count(name) for name in found},
        "forest against k-NN": evaluate.compare(k, found["random forest"]).report(),
        "forest against tree": evaluate.compare(found["decision tree"], found["random forest"]).report(),
    }


def parameter_search() -> dict:
    """The best of many cross-validation scores is too good. Unseen wines say by how much."""
    X, y = different_wines()
    inner = StratifiedKFold(5, shuffle=True, random_state=evaluate.SEED)
    search = GridSearchCV(models.svm(), GRID, scoring=F1, cv=inner, n_jobs=-1)
    promised, start, tuned = [], [], []
    for train, test in evaluate.make_splits(y, repeats=2):
        fitted = search.fit(X.iloc[train], y.iloc[train])
        promised.append(fitted.best_score_)
        part = [(train, test)]
        start.append(evaluate.scores(models.svm(), X, y, part, F1)[F1][0])
        tuned.append(evaluate.scores(fitted.best_estimator_, X, y, part, F1)[F1][0])
    return {
        "combinations": len(GRID["svc__C"]) * len(GRID["svc__gamma"]),
        "score promised by the search": evaluate.summary(promised),
        "the same model on unseen wines": evaluate.summary(tuned),
        "default parameters on unseen wines": evaluate.summary(start),
        "promised too much": evaluate.compare(np.array(tuned), np.array(promised)).report(),
        "gain from tuning": evaluate.compare(np.array(start), np.array(tuned)).report(),
    }


def flowers() -> dict:
    X, y = data.iris()
    splits = evaluate.make_splits(y, groups=evaluate.same_rows(X))
    chosen = models.classifiers(neighbours=5, depth=3, leaf=1, trees=TREES)
    found = {name: evaluate.scores(model, X, y, splits, "accuracy")["accuracy"] for name, model in chosen.items()}
    ranked = sorted((n for n in found if n != models.BASELINE), key=lambda n: -found[n].mean())
    return {
        "accuracy": {name: evaluate.summary(values) for name, values in found.items()},
        "first against last": evaluate.compare(found[ranked[-1]], found[ranked[0]]).report(),
    }


def known_answers() -> dict:
    """Two clouds have a known best accuracy, and copies of random labels have a known false one."""
    rng = np.random.default_rng(5)
    X, y = synthetic.two_clouds(2000, 2.0, rng)
    splits = evaluate.make_splits(y, repeats=1)
    chosen = models.classifiers(trees=TREES)
    clouds = {name: evaluate.scores(m, X, y, splits, "accuracy")["accuracy"].mean() for name, m in chosen.items()}
    copies = {}
    for share in (0.0, 0.25, 0.5, 1.0):
        noise, labels = synthetic.noise(1000, 5, rng)
        rows, answers, case = synthetic.with_copies(noise, labels, share, rng)
        nearest = KNeighborsClassifier(1)
        loose = evaluate.scores(nearest, rows, answers, evaluate.make_splits(answers), "accuracy")
        strict = evaluate.scores(nearest, rows, answers, evaluate.make_splits(answers, groups=case), "accuracy")
        copies[f"{share:.0%} copied"] = {
            "by formula": synthetic.noise_with_copies_accuracy(share, 5),
            "copies on both sides": loose["accuracy"].mean(),
            "copies on one side": strict["accuracy"].mean(),
        }
    return {"two clouds, best possible": synthetic.best_accuracy(2.0), "two clouds": clouds, "random labels": copies}


def draw(copies: dict, single: dict) -> None:
    fig = plt.figure(figsize=(12.5, 5.6))
    left, right = fig.add_axes((0.17, 0.13, 0.36, 0.62)), fig.add_axes((0.62, 0.13, 0.35, 0.62))
    order = sorted(copies["models"], key=lambda n: copies["models"][n]["copies on one side"]["mean"])
    for row, name in enumerate(order):
        loose, strict = (
            copies["models"][name][k]["mean"] * 100 for k in ("copies on both sides", "copies on one side")
        )
        left.plot([strict, loose], [row, row], color=kz.GRID, linewidth=5)
        for value, color, label in (
            (loose, kz.SERIES[1], "copies on both sides"),
            (strict, kz.SERIES[0], "copies on one side"),
        ):
            left.plot(value, row, "o", color=color, markersize=11, label=label if row == 0 else None)
    left.set_yticks(range(len(order)), order, color=kz.INK)
    left.set(xlim=(15, 75), xlabel="F1 macro, %")
    left.grid(axis="x")
    left.spines["left"].set_visible(False)
    left.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, labelcolor=kz.INK, handletextpad=0.1)

    wins = single["times the best model"]
    ranked = sorted(wins, key=wins.get, reverse=True)
    kz.hbar(right, ranked, [wins[n] for n in ranked], highlight=ranked[:1])
    kz.tag(right, "times the best of five in 100 single splits")
    kz.heading(
        fig,
        "Copied rows lift the forest and k-NN, and one split cannot name the best model",
        "Three classes of red wine. Left: 1599 rows with 240 copies. Right: 1359 different wines, test part of 20%.",
        x=0.03,
        y=0.88,
    )
    kz.save(fig, HERE / "figure.png")


def main() -> None:
    kz.use()
    copies, single = repeated_rows(), single_splits()
    draw(copies, single)
    report.save(
        HERE,
        {
            "wine, repeated rows": copies,
            "wine, single splits": single,
            "wine, search for SVM parameters": parameter_search(),
            "iris": flowers(),
            "known answers": known_answers(),
        },
    )


if __name__ == "__main__":
    main()
