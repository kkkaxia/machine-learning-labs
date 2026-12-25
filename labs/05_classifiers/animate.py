"""Draws docs/splits.gif: five models on 100 test parts, one after another. It reads splits.csv and trains nothing.

python labs/05_classifiers/animate.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from mllabs import style as kz

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "docs" / "splits.gif"
ORDER = ["random forest", "k-NN", "SVM", "logistic regression", "decision tree"]
WIDTH, HEIGHT, DPI = 900, 600, 100
FIRST, LAST = 900, 2600  # how long frames stay, in milliseconds
PACE = ((8, 420), (20, 140), (100, 40))  # up to this split, time of one frame
SLOW = 20  # up to this split the name and the bar of the winner change colour, later that would only flicker


def read() -> pd.DataFrame:
    """F1 of every model, one row per split, in the order in which run.py makes them."""
    return pd.read_csv(HERE / "splits.csv")[ORDER]


def wins(table: pd.DataFrame) -> dict[str, int]:
    best = table.idxmax(axis=1)
    return {name: int((best == name).sum()) for name in ORDER}


def frame(table: pd.DataFrame, number: int, *, end: bool = False) -> Image.Image:
    """Scores in one split and wins so far. Thin lines are the scores of earlier splits. The end marks no split."""
    done, now = table.iloc[:number], table.iloc[number - 1]
    count, best = wins(done), now.idxmax()
    fig = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI)
    fig.text(0.03, 0.895, "One split cannot name the best model", fontsize=28, fontweight="semibold")
    fig.text(0.03, 0.785, f"split {number} of {len(table)}", fontsize=20, fontweight="semibold")
    fig.text(0.335, 0.785, "F1 on test wines", fontsize=20, color=kz.MUTED)
    fig.text(0.685, 0.785, "times the best", fontsize=20, color=kz.MUTED)
    scores, bars = fig.add_axes((0.335, 0.19, 0.32, 0.56)), fig.add_axes((0.685, 0.19, 0.29, 0.56))
    for y, name in enumerate(ORDER):
        first = name == (ORDER[0] if end else best)
        marked = first and (end or number <= SLOW)
        scores.text(-0.04, y, name, transform=scores.get_yaxis_transform(), fontsize=20, ha="right",
                    va="center_baseline", color=kz.SERIES[1] if marked else kz.INK)  # fmt: skip
        scores.vlines(done[name], y - 0.3, y + 0.3, color=kz.QUIET, linewidth=1.2)
        if not end:
            scores.plot(now[name], y, "o", color=kz.SERIES[int(first)], markersize=19 if first else 14)
        bars.barh(y, count[name], height=0.6, color=kz.SERIES[int(marked)])
        bars.text(count[name] + 1.5, y, count[name], fontsize=22, fontweight="semibold", va="center_baseline")
    scores.set(xlim=(0.42, 0.7), ylim=(4.5, -0.5), yticks=[], xticks=[0.5, 0.6])
    scores.tick_params(labelsize=18)
    scores.grid(axis="x")
    scores.spines["left"].set_visible(False)
    bars.set(xlim=(0, 66), ylim=(4.5, -0.5))
    bars.set_axis_off()
    if end:
        others = len(table) - count[ORDER[0]]
        fig.text(0.03, 0.035, f"In {others} of {len(table)} splits another model beat the forest.", fontsize=22)
    fig.canvas.draw()
    picture = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
    plt.close(fig)
    return picture


def draw(path: Path = OUT) -> list[int]:
    """Save the animation and return how long its frames stay, in milliseconds."""
    table = read()
    end = frame(table, len(table), end=True)
    pictures, times = [end], [FIRST]  # some readers show only the first frame, so it has the result
    for number in range(1, len(table) + 1):
        pictures.append(frame(table, number))
        times.append(next(time for last, time in PACE if number <= last))
    pictures.append(end)
    times.append(LAST)
    colors = Image.new("RGB", (WIDTH, 2 * HEIGHT))
    colors.paste(end, (0, 0))
    colors.paste(pictures[-2], (0, HEIGHT))
    palette = colors.quantize(64, method=Image.Quantize.MAXCOVERAGE, dither=Image.Dither.NONE)  # keeps the paper exact
    frames = [picture.quantize(palette=palette, dither=Image.Dither.NONE) for picture in pictures]
    comment = json.dumps(wins(table))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=times, loop=0, comment=comment)
    return times


def main() -> None:
    plt.switch_backend("agg")  # a window on a dense screen would double the size
    kz.use()
    times = draw()
    print(f"{OUT.name}: {len(times)} frames, {sum(times) / 1000:.1f} s, {OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
