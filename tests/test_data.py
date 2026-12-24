import pytest

from mllabs import data


def test_a_changed_file_is_refused(tmp_path, monkeypatch):
    original = (data.FOLDER / "automobile.csv").read_bytes()
    (tmp_path / "automobile.csv").write_bytes(original.replace(b"13495", b"13496"))
    monkeypatch.setattr(data, "FOLDER", tmp_path)
    with pytest.raises(ValueError, match="differs"):
        data.cars()


def test_sizes_agree_with_the_descriptions_of_the_datasets():
    assert data.wine()[0].shape == (1599, 11)
    assert data.wine()[0].duplicated().sum() == 240
    assert data.thyroid()[0].shape == (3772, 22)
    assert data.churn(copies=True)[0].shape == (3150, 13)
    assert data.churn()[0].shape == (2850, 13)
    assert len(data.cars()[1]) == 201
    text, positive = data.sentences()
    assert len(text) == 3000
    assert positive.sum() == 1500


def test_an_impossible_age_becomes_a_missing_value():
    assert data.thyroid(clean=False)[0]["age"].max() == 455
    assert data.thyroid()[0]["age"].max() == 94


def test_columns_that_come_from_the_price_are_not_among_the_features():
    X, _ = data.cars()
    assert not {"price", "symboling", "normalized losses"} & set(X)
