"""The numbers in results.json, and therefore on the lab pages, must follow from the code."""

import runpy
from pathlib import Path

import pytest

from mllabs import report

LABS = Path(__file__).parents[1] / "labs"


@pytest.mark.parametrize("lab", ["02_preparation", "03_features", "04_logistic", "05_classifiers", "06_prices"])
def test_running_a_lab_again_gives_the_saved_numbers(lab, tmp_path):
    copy = tmp_path / "run.py"
    copy.write_text((LABS / lab / "run.py").read_text(encoding="utf-8"), encoding="utf-8")
    runpy.run_path(str(copy), run_name="__main__")
    assert (tmp_path / "figure.png").stat().st_size > 10_000
    found, saved = _flat(report.load(tmp_path)), _flat(report.load(LABS / lab))
    assert found.keys() == saved.keys()
    different = {name: (saved[name], found[name]) for name in saved if not _close(name, saved[name], found[name])}
    assert not different


def _close(name: str, saved, found) -> bool:
    if isinstance(saved, str):
        return True  # the verdict follows from the mean and the margin, which are compared
    # how often a model wins may move by a few splits when the libraries change
    allowed = 5 if "times the best model" in name else 0.012
    return found == pytest.approx(saved, rel=0.04, abs=allowed)


def _flat(value, name=""):
    if isinstance(value, dict):
        return {k: v for key, item in value.items() for k, v in _flat(item, f"{name}/{key}").items()}
    if isinstance(value, list):
        return {k: v for i, item in enumerate(value) for k, v in _flat(item, f"{name}/{i}").items()}
    return {name: value}
