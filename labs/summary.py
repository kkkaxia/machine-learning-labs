"""One chart of what every evaluation mistake adds to a score. It reads the saved numbers and trains nothing.

python labs/summary.py
"""

from pathlib import Path

import matplotlib.pyplot as plt

from mllabs import report
from mllabs import style as kz

LABS = Path(__file__).parent
OUT = LABS.parent / "docs" / "mistakes.png"


def mistakes() -> list[dict]:
    """Every mistake with the score without it and with it, in percent."""
    preparation, wine, cars = (report.load(LABS / n) for n in ("02_preparation", "05_classifiers", "06_prices"))
    noise, patients = preparation["noise"]["10000"], preparation["patients"]
    copies, search = wine["wine, repeated rows"]["models"], wine["wine, search for SVM parameters"]
    honest, early = "inside the pipeline", "before the split"

    def row(name: str, measure: str, without: float, mistaken: float, verdict: str = "") -> dict:
        gain = verdict if verdict == "within noise" else f"+{(mistaken - without) * 100:.0f} points"
        return {"name": name, "without": without * 100, "with": mistaken * 100, "note": f"{gain}, {measure}"}

    def copied(model: str) -> dict:
        found = copies[model]
        one, both = found["copies on one side"]["mean"], found["copies on both sides"]["mean"]
        return row(f"copied wines on both sides,\n{model}", "F1", one, both, found["gain from copies"]["verdict"])

    known, new = (
        cars[k]["linear, all columns"]["error of the median removed"] for k in ("random split", "make never seen")
    )
    return [
        row(
            "columns chosen before the split,\n10 000 random columns",
            "accuracy",
            noise[honest]["mean"],
            noise[early]["mean"],
        ),
        row("makes already known to the model,\nlinear regression of the price", "error removed", new, known),
        copied("k-NN"),
        copied("random forest"),
        row(
            "best score of a parameter search,\nSVM",
            "F1",
            search["the same model on unseen wines"]["mean"],
            search["score promised by the search"]["mean"],
            search["promised too much"]["verdict"],
        ),
        row(
            "columns chosen before the split,\n22 columns, 3772 patients",
            "AUC",
            patients[honest]["mean"],
            patients[early]["mean"],
            patients["gain from the leak"]["verdict"],
        ),
    ]


def draw(ax, rows: list[dict], *, size: float = 11, notes: bool = True) -> None:
    for y, row in enumerate(rows):
        ax.plot([row["without"], row["with"]], [y, y], color=kz.GRID, linewidth=size / 2)
        for key, color, label in (("with", kz.SERIES[1], "with the mistake"), ("without", kz.SERIES[0], "without it")):
            ax.plot(row[key], y, "o", color=color, markersize=size, label=None if y else label)
        if notes:
            ax.annotate(
                row["note"], (row["with"], y), xytext=(size, 0), textcoords="offset points", va="center_baseline"
            )
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)


def main() -> None:
    kz.use()
    rows = mistakes()
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    draw(ax, rows)
    ax.set_yticks(range(len(rows)), [row["name"] for row in rows], color=kz.INK)
    ax.set(xlim=(40, 112), xlabel="score, %")
    ax.set_xticks(range(40, 101, 10))
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 0.98), ncol=2, labelcolor=kz.INK, handletextpad=0.1)
    x = ax.get_position().x0 - 0.27
    kz.heading(fig, "The same mistake can add 29 points or nothing", "Every pair is one model scored twice. "
               "Only the way of testing differs.", x=x, y=0.95)  # fmt: skip
    kz.save(fig, OUT)
    for row in rows:
        print(f"{' '.join(row['name'].split())}: {row['without']:.1f} -> {row['with']:.1f}, {row['note']}")


if __name__ == "__main__":
    main()
