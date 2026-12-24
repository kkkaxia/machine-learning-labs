import numpy as np
import pandas as pd
import pytest

from mllabs import features, prepare, synthetic


def test_negation_survives_only_when_it_is_asked_for():
    text = "I don't like it, it won't work and can\u2019t be fixed"
    assert features.words(text).count("not") == 3
    assert "not" not in features.words_without(text)
    assert features.words_keeping_negations(text).count("not") == 3


def test_stems_join_forms_of_one_word():
    assert set(features.stems("connect connected connecting connection")) == {"connect"}


def test_age_groups_include_both_ends():
    found = features.age_groups(pd.Series([0, 17, 18, 30, 31, 64, 65]))
    assert list(found) == ["Child", "Child", "YoungAdult", "YoungAdult", "Adult", "Adult", "Senior"]


def test_cutting_negative_differences_loses_two_sides_of_a_square():
    picture = synthetic.bright_square()
    whole, cut = (features.edge_pixels(picture, clipped=c) for c in (False, True))
    for side in (np.s_[20:40, 13:17], np.s_[13:17, 20:40], np.s_[20:40, 43:47], np.s_[43:47, 20:40]):
        assert whole[side].any()
    assert cut[20:40, 13:17].any()
    assert cut[13:17, 20:40].any()
    assert not cut[20:40, 43:47].any()
    assert not cut[43:47, 20:40].any()


def test_the_planted_period_is_found_only_without_the_trend():
    values = synthetic.season(240, 12, trend=1.5, height=20, scatter=8, rng=np.random.default_rng(3))
    assert features.main_period(values) == pytest.approx(12)
    assert features.main_period(values, detrend=False) == pytest.approx(240)


def test_amplitude_of_a_pure_wave_is_its_height():
    wave = 7 * np.sin(2 * np.pi * np.arange(120) / 10)
    periods, amplitude = features.spectrum(wave, detrend=False)
    assert amplitude[np.isclose(periods, 10)][0] == pytest.approx(7)


def test_explained_variance_agrees_with_eigenvalues_of_the_correlation_matrix():
    X = np.random.default_rng(2).normal(size=(200, 6))
    X[:, 1] += 2 * X[:, 0]
    values = np.sort(np.linalg.eigvalsh(np.corrcoef(X.T)))[::-1]
    assert features.explained(X, 2) == pytest.approx(values[:2].sum() / 6)


def test_preparation_learns_only_from_the_rows_it_was_fitted_on():
    train = pd.DataFrame({"size": [1.0, 2.0, 3.0, None], "colour": ["red", "blue", "red", None]})
    test = pd.DataFrame({"size": [None, 1000.0], "colour": ["green", "red"]})
    fitted = prepare.preparation(train).fit(train)
    found = fitted.transform(test)
    # median 2, mean 2, deviation sqrt(0.5); green was never seen, so both colour columns are 0
    assert found[0] == pytest.approx([0, 0, 0])
    assert found[1] == pytest.approx([998 / np.sqrt(0.5), 0, 1])


def test_filling_many_gaps_makes_ordinary_values_look_like_outliers():
    values = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9.0])
    filled = pd.concat([values, pd.Series([5.0] * 30)])
    assert prepare.outside_iqr(values) == 0
    assert prepare.outside_iqr(filled) == 8


def test_one_wrong_value_squeezes_the_others():
    assert prepare.min_max(pd.Series([0, 50, 100])) == pytest.approx([0, 0.5, 1])
    assert prepare.min_max(pd.Series([0, 50, 1000])) == pytest.approx([0, 0.05, 1])
