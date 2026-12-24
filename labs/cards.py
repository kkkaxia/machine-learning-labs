"""Draws the pictures for the table in the main README, all of the same size.

python labs/cards.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import summary
from skimage import data as pictures
from sklearn.model_selection import cross_val_predict

from mllabs import data, evaluate, features, models, report
from mllabs import style as kz

LABS = Path(__file__).parent
OUT = LABS.parent / "docs" / "cards"
WIDTH, HEIGHT, DPI = 900, 600, 150


def card(name: str, draw, box: tuple[float, float, float, float]) -> None:
    """One picture; box is the place of the axes in fractions of the card."""
    fig = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI))
    draw(fig.add_axes(box))
    fig.savefig(OUT / f"{name}.png", dpi=DPI)
    plt.close(fig)


def noise_lines(ax, *, size: float = 26, width: float = 4) -> None:
    noise = report.load(LABS / "02_preparation")["noise"]
    columns = [int(c) for c in noise]
    for name, color in (("before the split", kz.SERIES[1]), ("inside the pipeline", kz.SERIES[0])):
        values = [noise[str(c)][name]["mean"] * 100 for c in columns]
        ax.plot(columns, values, color=color, marker="o", linewidth=width, markersize=width * 2.4)
        ax.annotate(f"{values[-1]:.0f}%", (columns[-1], values[-1]), xytext=(size / 2, 0), textcoords="offset points",
                    va="center_baseline", fontsize=size, fontweight="semibold", color=color)  # fmt: skip
    ax.set(xscale="log", ylim=(42, 84), xticks=[], yticks=[])
    ax.minorticks_off()
    for spine in ax.spines.values():
        spine.set_visible(False)


def random_columns(ax) -> None:
    noise_lines(ax)
    ax.text(0, 1.02, "accuracy on random numbers", transform=ax.transAxes, fontsize=15, color=kz.INK)
    ax.text(0, 0.06, "10 columns", transform=ax.transAxes, fontsize=13, color=kz.MUTED)
    ax.text(1, 0.06, "10 000", transform=ax.transAxes, fontsize=13, color=kz.MUTED, ha="right")


def lost_edges(ax) -> None:
    """Left half with the whole gradient, right half as an 8-bit filter gives it."""
    picture = pictures.camera()[40:340, 60:510]
    whole, cut = (features.gradient(picture, clipped=c) for c in (False, True))
    middle = picture.shape[1] // 2
    ax.imshow(np.hstack([whole[:, :middle], cut[:, middle:]]), cmap="gray_r", vmin=0, vmax=350, aspect="auto")
    ax.axvline(middle, color=kz.ACCENT, linewidth=2.5)
    ax.set_axis_off()


def rare_cases(ax) -> None:
    found = report.load(LABS / "04_logistic")["tables"]["thyroid tests, sick"]["threshold 0.5"]
    bars = (("accuracy", "right answers", kz.SERIES[0]), ("recall", "sick patients found", kz.SERIES[1]))
    for y, (measure, name, color) in enumerate(bars):
        value = found[measure]["mean"]
        ax.barh(y, 100, height=0.42, color=kz.GRID)
        ax.barh(y, value * 100, height=0.42, color=color)
        ax.text(0, y - 0.3, name, fontsize=17, color=kz.INK)
        ax.text(100, y - 0.3, f"{value:.0%}", fontsize=26, fontweight="semibold", color=color, ha="right")
    ax.set(xlim=(0, 100), ylim=(1.25, -0.65))
    ax.set_axis_off()


def copied_rows(ax) -> None:
    found = report.load(LABS / "05_classifiers")["wine, repeated rows"]["models"]
    for y, name in enumerate(("random forest", "k-NN", "SVM", "logistic regression")):
        one, both = (found[name][k]["mean"] * 100 for k in ("copies on one side", "copies on both sides"))
        ax.plot([one, both], [y, y], color=kz.QUIET, linewidth=8)
        ax.plot(both, y, "o", color=kz.SERIES[1], markersize=19)
        ax.plot(one, y, "o", color=kz.SERIES[0], markersize=19)
        ax.text(54.5, y, name, fontsize=17, ha="right", va="center_baseline")
    ax.text(both, -0.75, "honest", fontsize=15, color=kz.SERIES[0], ha="left")
    ax.text(70.5, -0.75, "with copies", fontsize=15, color=kz.SERIES[1], ha="right")
    ax.set(xlim=(42, 71), ylim=(3.5, -1.1))
    ax.set_axis_off()


def new_makes(ax) -> None:
    """Every car priced by a model that has not seen its make."""
    X, price = data.cars()
    splits = evaluate.make_splits(price, groups=X["make"], classes=False, repeats=1)
    guess = cross_val_predict(models.regressors(X)["linear, log of price"], X, price, cv=splits)
    ax.plot([5, 46], [5, 46], color=kz.QUIET, linewidth=3)
    ax.plot(price / 1000, guess / 1000, "o", color=kz.SERIES[0], alpha=0.65, markersize=8, markeredgewidth=0)
    ax.set(xlim=(4, 47), ylim=(3, 47), xticks=[10, 20, 30, 40], yticks=[10, 20, 30, 40])
    ax.tick_params(labelsize=14)
    ax.set_xlabel("price, thousand $", fontsize=15)
    ax.set_ylabel("predicted", fontsize=15)


def all_mistakes(ax) -> None:
    rows = summary.mistakes()
    summary.draw(ax, rows, size=19, notes=False)
    for y, row in enumerate(rows):
        gain = row["note"].split(" ")[0]
        ax.annotate(gain if gain.startswith("+") else "noise", (row["with"], y), xytext=(16, 0),
                    textcoords="offset points", va="center_baseline", fontsize=18, color=kz.INK)  # fmt: skip
    ax.set(xlim=(41, 113), yticks=[], xticks=[50, 70, 90])
    ax.tick_params(labelsize=14)
    ax.spines["bottom"].set_visible(False)


def main() -> None:
    kz.use()
    OUT.mkdir(parents=True, exist_ok=True)
    card("02_preparation", random_columns, (0.07, 0.05, 0.73, 0.82))
    card("03_features", lost_edges, (0, 0, 1, 1))
    card("04_logistic", rare_cases, (0.08, 0.08, 0.84, 0.84))
    card("05_classifiers", copied_rows, (0.02, 0.05, 0.96, 0.9))
    card("06_prices", new_makes, (0.14, 0.19, 0.82, 0.77))
    card("07_mistakes", all_mistakes, (0.05, 0.12, 0.9, 0.84))


if __name__ == "__main__":
    main()
