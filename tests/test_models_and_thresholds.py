import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score

from mllabs import data, evaluate, models, synthetic, thresholds

Y = np.array([0, 0, 0, 0, 1, 1, 1, 0, 1, 0])
P = np.array([0.1, 0.2, 0.3, 0.4, 0.35, 0.6, 0.8, 0.7, 0.9, 0.05])


def test_decision_agrees_with_counting_by_hand():
    # reported at 0.5: 0.6, 0.8, 0.7, 0.9, three of them right, one rare case (0.35) missed
    found = thresholds.decide(Y, P)
    assert (found.recall, found.precision, found.accuracy, found.reported) == (0.75, 0.75, 0.8, 0.4)


def test_threshold_is_the_highest_one_that_finds_enough():
    assert thresholds.threshold_for_recall(Y, P, 0.75) == 0.6
    assert thresholds.threshold_for_recall(Y, P, 1.0) == 0.35
    assert thresholds.decide(Y, P, 0.35).recall == 1


def test_costs_of_both_mistakes_add_up():
    # at 0.5: one missed (9) and one false alarm (1) in ten cases
    assert thresholds.cost(Y, P, 0.5, missed=9, false_alarm=1) == pytest.approx(1.0)


def test_the_formula_gives_the_cheapest_threshold_for_honest_probabilities():
    p, y = synthetic.chances(200_000, np.random.default_rng(0))
    price = {"missed": 4, "false_alarm": 1}
    best = thresholds.threshold_for_costs(**price)
    assert best == 0.2
    for other in (0.1, 0.3, 0.5):
        assert thresholds.cost(y, p, best, **price) < thresholds.cost(y, p, other, **price)


def test_spread_of_a_random_auc():
    assert thresholds.lucky_auc(1, 1) == pytest.approx(0.5)  # AUC is 0 or 1 with equal chances
    rng = np.random.default_rng(0)
    y = np.repeat([1, 0], [30, 50])
    drawn = [roc_auc_score(y, rng.random(80)) for _ in range(3000)]
    assert np.std(drawn) == pytest.approx(thresholds.lucky_auc(30, 50), rel=0.05)


def test_no_classifier_beats_the_known_limit_and_the_linear_one_reaches_it():
    X, y = synthetic.two_clouds(3000, 2.0, np.random.default_rng(1))
    splits = evaluate.make_splits(y, repeats=1)
    limit = synthetic.best_accuracy(2.0)
    assert limit == pytest.approx(0.8413, abs=1e-4)
    found = {
        name: evaluate.scores(model, X, y, splits, "accuracy")["accuracy"].mean()
        for name, model in models.classifiers(trees=50).items()
    }
    assert found.pop(models.BASELINE) == pytest.approx(0.5)
    assert all(0.75 < value < limit + 0.02 for value in found.values())
    assert found["logistic regression"] == pytest.approx(limit, abs=0.02)


def test_regression_gives_back_the_planted_prices():
    X, price = synthetic.prices(3000, 500, np.random.default_rng(2))
    fitted = LinearRegression().fit(X, price)
    assert fitted.coef_ == pytest.approx(list(synthetic.PLANTED.values()), rel=0.03)
    assert fitted.intercept_ == pytest.approx(1000, abs=100)


def test_every_price_model_beats_the_median():
    X, price = data.cars()
    splits = evaluate.make_splits(price, classes=False, repeats=1)
    metric = "neg_mean_absolute_error"
    found = {
        name: -evaluate.scores(model, X, price, splits, metric)[metric].mean()
        for name, model in models.regressors(X, trees=30).items()
    }
    median = found.pop(models.MEDIAN)
    assert all(error < 0.7 * median for error in found.values())
