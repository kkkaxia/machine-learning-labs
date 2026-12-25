"""The numbers in results.json, and therefore on the lab pages, must follow from the code."""

import runpy
from pathlib import Path

import pandas as pd
import pytest

from mllabs import report

LABS = Path(__file__).parents[1] / "labs"
RELATIVE, ABSOLUTE = 0.002, 0.001
# Random forests differ a little between macOS and Linux, everything else gives the same four digits.
FOREST, FOREST_DOLLARS, FOREST_WINS = 0.005, 3, 3


@pytest.mark.parametrize("lab", ["02_preparation", "03_features", "04_logistic", "05_classifiers", "06_prices"])
def test_running_a_lab_again_gives_the_saved_numbers(lab, tmp_path):
    copy = tmp_path / "run.py"
    copy.write_text((LABS / lab / "run.py").read_text(encoding="utf-8"), encoding="utf-8")
    runpy.run_path(str(copy), run_name="__main__")
    assert (tmp_path / "figure.png").stat().st_size > 10_000
    found, saved = _numbers(tmp_path), _numbers(LABS / lab)
    assert found.keys() == saved.keys()
    different = {name: (saved[name], found[name]) for name in saved if not _close(name, saved[name], found[name])}
    assert not different


def _close(name: str, saved, found) -> bool:
    if isinstance(saved, str):
        return True  # the verdict follows from the mean and the margin, which are compared
    if "times the best model" in name:  # one of the five models is a forest
        return abs(found - saved) <= FOREST_WINS
    if isinstance(saved, int):
        return found == saved
    if "forest" in name:
        return found == pytest.approx(saved, rel=RELATIVE, abs=FOREST_DOLLARS if "$" in name else FOREST)
    return found == pytest.approx(saved, rel=RELATIVE, abs=ABSOLUTE)


def _numbers(folder: Path) -> dict:
    """Everything in results.json and, for lab 5, the scores in every split of the models without trees.

    In a single split the trees differ between macOS and Linux by up to 0.03, so only their averages are compared.
    """
    splits = folder / "splits.csv"
    scores = pd.read_csv(splits)[["logistic regression", "SVM", "k-NN"]].to_dict("list") if splits.exists() else {}
    return _flat(report.load(folder)) | _flat(scores, "splits")


def _flat(value, name=""):
    if isinstance(value, dict):
        return {k: v for key, item in value.items() for k, v in _flat(item, f"{name}/{key}").items()}
    if isinstance(value, list):
        return {k: v for i, item in enumerate(value) for k, v in _flat(item, f"{name}/{i}").items()}
    return {name: value}
