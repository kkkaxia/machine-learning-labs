"""The numbers in docs/splits.gif, in its description and in results.json must be the same."""

import json
import re
import runpy
from pathlib import Path

import pytest
from PIL import Image

from mllabs import report

ROOT = Path(__file__).parents[1]
LAB = ROOT / "labs" / "05_classifiers"
SAVED = report.load(LAB)["wine, single splits"]


@pytest.fixture(scope="module")
def animate() -> dict:
    return runpy.run_path(str(LAB / "animate.py"))


def test_wins_counted_from_the_saved_scores_are_the_saved_wins(animate):
    table = animate["read"]()
    assert len(table) == SAVED["splits"]
    assert animate["wins"](table) == SAVED["times the best model"]
    for name, found in SAVED["F1"].items():
        assert table[name].mean() == pytest.approx(found["mean"], abs=0.0001)


def test_a_small_table_with_an_obvious_winner_in_every_split(animate):
    table = animate["read"]().iloc[:3].copy()
    table[:] = 0.5
    table.loc[0, "SVM"] = table.loc[1, "SVM"] = table.loc[2, "k-NN"] = 0.6
    assert animate["wins"](table) == {
        "random forest": 0, "k-NN": 1, "SVM": 2, "logistic regression": 0, "decision tree": 0
    }  # fmt: skip


def test_the_file_was_drawn_from_the_same_scores():
    with Image.open(ROOT / "docs" / "splits.gif") as picture:
        assert json.loads(picture.info["comment"]) == SAVED["times the best model"]
        assert picture.size == (900, 600)


@pytest.mark.parametrize("page", ["README.md", "README.pl.md", "labs/05_classifiers/README.md"])
def test_the_description_of_the_animation_has_the_saved_wins(page):
    text = (ROOT / page).read_text(encoding="utf-8")
    description = re.search(r'splits\.gif" alt="([^"]+)"', text)[1]
    wins = sorted(SAVED["times the best model"].values(), reverse=True)
    assert [int(n) for n in re.findall(r"\d+", description)][-len(wins) :] == wins
