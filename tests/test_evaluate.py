import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier

from mllabs import evaluate, synthetic, thresholds


class Witness(ClassifierMixin, BaseEstimator):
    """Remembers the number of every row it was trained on. The first column holds the row number."""

    seen: set[int] = set()

    def __init__(self, setting: int = 0):
        self.setting = setting

    def fit(self, X, y):
        Witness.seen |= set(X[:, 0].astype(int))
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=int)

    def predict_proba(self, X):
        return np.tile([0.7, 0.3], (len(X), 1))


@pytest.fixture
def numbered():
    return np.arange(60.0).reshape(-1, 1), np.arange(60) % 2


def test_the_choice_of_parameters_never_sees_the_test_part(numbered):
    X, y = numbered
    search = GridSearchCV(Witness(), {"setting": [1, 2, 3]}, cv=3)
    for train, test in evaluate.make_splits(y, repeats=1):
        Witness.seen = set()
        evaluate.scores(search, X, y, [(train, test)], "accuracy")
        assert Witness.seen == set(train)
        assert not Witness.seen & set(test)


def test_the_choice_of_a_threshold_uses_only_rows_it_was_given(numbered):
    X, y = numbered
    train, test = evaluate.make_splits(y, repeats=1)[0]
    Witness.seen = set()
    thresholds.unseen_probabilities(Witness(), X[train], y[train])
    assert not Witness.seen & set(test)


def test_the_choice_of_a_threshold_keeps_copies_together():
    """1-NN on random labels where every row occurs twice: with the copies apart it would answer from memory."""
    rng = np.random.default_rng(3)
    noise, labels = synthetic.noise(3000, 4, rng)
    X, y, case = synthetic.with_copies(noise, labels, 1.0, rng)
    loose, strict = (
        thresholds.decide(y, thresholds.unseen_probabilities(KNeighborsClassifier(1), X, y, groups=groups)).accuracy
        for groups in (None, case)
    )
    assert loose == pytest.approx(0.9, abs=0.03)
    assert strict == pytest.approx(0.5, abs=0.05)


def test_identical_rows_stay_on_one_side_of_every_split():
    X = pd.DataFrame({"a": [1, 1, 2, 3, 3, 4, 5, 6, 7, 8] * 3, "b": [0.5, 0.5, 1, 2, 2, 3, 4, 5, 6, None] * 3})
    groups = evaluate.same_rows(X)
    assert len(set(groups)) == 8
    for classes in (True, False):
        for train, test in evaluate.make_splits([0, 1] * 15, groups=groups, classes=classes, folds=3, repeats=2):
            assert not set(groups[train]) & set(groups[test])
            assert len(train) + len(test) == 30


def test_every_row_is_tested_once_per_repeat():
    splits = evaluate.make_splits([0, 1] * 20, repeats=3)
    counts = np.bincount(np.concatenate([test for _, test in splits]))
    assert (counts == 3).all()


def test_margin_agrees_with_a_calculation_by_hand():
    # differences 1 and 3: variance 2, times 1/2 + 1/(2 - 1), root 1.7321, times Student 12.7062
    found = evaluate.compare(np.zeros(2), np.array([1.0, 3.0]), folds=2)
    assert found.mean == 2
    assert found.margin == pytest.approx(1.7321 * 12.7062, rel=1e-4)
    assert found.within_noise


def test_equal_models_are_within_noise_and_a_clear_gain_is_not():
    rng = np.random.default_rng(0)
    base = rng.normal(0.8, 0.02, 25)
    assert evaluate.compare(base, base + rng.normal(0, 0.005, 25)).report()["verdict"] == "within noise"
    assert evaluate.compare(base, base + 0.1 + rng.normal(0, 0.005, 25)).report()["verdict"] == "larger than noise"


def test_scores_of_the_simplest_answer_are_known():
    y = np.array([0] * 80 + [1] * 20)
    found = evaluate.scores(DummyClassifier(), np.zeros((100, 1)), y, evaluate.make_splits(y), ["accuracy", "roc_auc"])
    assert found["accuracy"] == pytest.approx(np.full(25, 0.8))
    assert found["roc_auc"] == pytest.approx(np.full(25, 0.5))


@pytest.mark.parametrize("share", [0.25, 1.0])
def test_copied_rows_raise_the_score_on_random_labels_as_much_as_the_formula_says(share):
    rng = np.random.default_rng(1)
    noise, labels = synthetic.noise(2000, 4, rng)
    X, y, case = synthetic.with_copies(noise, labels, share, rng)
    model = KNeighborsClassifier(1)
    loose = evaluate.scores(model, X, y, evaluate.make_splits(y), "accuracy")["accuracy"].mean()
    strict = evaluate.scores(model, X, y, evaluate.make_splits(y, groups=case), "accuracy")["accuracy"].mean()
    assert loose == pytest.approx(synthetic.noise_with_copies_accuracy(share, 5), abs=0.03)
    assert strict == pytest.approx(0.5, abs=0.04)
