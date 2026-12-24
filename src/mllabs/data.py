"""Loads the open datasets stored in data/. Sources and licences are listed in data/README.md."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris

# The package is installed in editable mode, so data/ lies two folders above it.
FOLDER = Path(os.environ.get("MLLABS_DATA", Path(__file__).parents[2] / "data"))

SHA256 = {
    "automobile.csv": "125db8bd36a84801f7223faf54071d15f85f26c13a9a7aee63375ac46098fb7f",
    "customer_churn.csv": "90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1",
    "sentences_amazon_cells.txt": "47003fc0a0d4840b00e96e715b6189bad09e7443a3da41c4cbe12ffc79f86ae3",
    "sentences_imdb.txt": "aef2e49e3da25714d61175e3a6e68eeef74a20a2f914318dc3be9947ea86512d",
    "sentences_yelp.txt": "c76468b7b5c6e56a0804d728345c5f84aa2142ddb214420f61cc9cfd4c00d2ea",
    "thyroid_sick.csv": "1fd706f56f85f02eab1246b0bc5734e4d4070d2004a96fcd4915724c58f1ece9",
    "winequality-red.csv": "4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e",
}

_THYROID = [
    "age", "sex", "on thyroxine", "query on thyroxine", "on antithyroid medication", "sick", "pregnant",
    "thyroid surgery", "I131 treatment", "query hypothyroid", "query hyperthyroid", "lithium", "goitre", "tumor",
    "hypopituitary", "psych", "TSH measured", "TSH", "T3 measured", "T3", "TT4 measured", "TT4", "T4U measured",
    "T4U", "FTI measured", "FTI", "TBG measured", "TBG", "referral source", "diagnosis",
]  # fmt: skip
_CARS = [
    "symboling", "normalized losses", "make", "fuel", "aspiration", "doors", "body", "drive wheels",
    "engine location", "wheel base", "length", "width", "height", "curb weight", "engine type", "cylinders",
    "engine size", "fuel system", "bore", "stroke", "compression", "horsepower", "peak rpm", "city mpg",
    "highway mpg", "price",
]  # fmt: skip
LABORATORY = ["TSH", "T3", "TT4", "T4U", "FTI"]
OLDEST = 120  # years; the thyroid table holds one patient aged 455


def file(name: str) -> Path:
    """Path of a stored file, after a check that nobody has changed it."""
    path = FOLDER / name
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != SHA256[name]:
        raise ValueError(f"{name} differs from the published file (sha256 {found})")
    return path


def wine() -> tuple[pd.DataFrame, pd.Series]:
    """Eleven measurements of 1599 red wines and three classes of quality, as in lab 5: up to 5, 6, 7 and more."""
    table = pd.read_csv(file("winequality-red.csv"), sep=";")
    quality = table.pop("quality")
    return table, pd.cut(quality, [0, 5, 6, 10], labels=[0, 1, 2]).astype(int).rename("class")


def thyroid(*, clean: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    """Patients sent for thyroid tests; the target is the rare diagnosis "sick"."""
    table = pd.read_csv(file("thyroid_sick.csv"), header=None, names=_THYROID, na_values="?")
    target = table.pop("diagnosis").str.startswith("sick").astype(int).rename("sick")
    # TBG was never measured, and the "measured" columns repeat what the missing values already say
    table = table.drop(columns=["TBG", *[c for c in table if c.endswith("measured")]])
    flags = [c for c in table if set(table[c].dropna()) <= {"t", "f"}]
    table[flags] = (table[flags] == "t").astype(int)
    if clean:
        table["age"] = table["age"].where(table["age"] <= OLDEST)
    return table, target


def churn(*, copies: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """Customers of a phone company; the target says who left. Identical rows are dropped unless copies is set."""
    table = pd.read_csv(file("customer_churn.csv"))
    table.columns = [" ".join(c.split()) for c in table.columns]
    if not copies:
        table = table.drop_duplicates(ignore_index=True)
    target = table.pop("Churn")
    return table, target


def tumours() -> tuple[pd.DataFrame, pd.Series]:
    """Wisconsin breast cancer table from scikit-learn; here 1 means malignant."""
    table, benign = load_breast_cancer(return_X_y=True, as_frame=True)
    return table, (1 - benign).rename("malignant")


def iris() -> tuple[pd.DataFrame, pd.Series]:
    return load_iris(return_X_y=True, as_frame=True)


def cars() -> tuple[pd.DataFrame, pd.Series]:
    """Cars imported to the USA in 1985 with their price in dollars; four rows without a price are left out."""
    table = pd.read_csv(file("automobile.csv"), header=None, names=_CARS, na_values="?").dropna(subset="price")
    # The insurance symbol is assigned from the price itself, and losses are known only after years on the market
    table = table.drop(columns=["symboling", "normalized losses"]).reset_index(drop=True)
    return table, table.pop("price")


def sentences() -> tuple[pd.Series, pd.Series]:
    """Three thousand sentences from reviews, half of them positive (1) and half negative (0)."""
    rows = []
    for source in ("amazon_cells", "imdb", "yelp"):
        # split on newlines only: the IMDb file contains other line separators inside sentences
        for line in file(f"sentences_{source}.txt").read_text(encoding="utf-8").strip("\n").split("\n"):
            text, label = line.rsplit("\t", 1)
            rows.append((text.strip(), int(label)))
    table = pd.DataFrame(rows, columns=["text", "positive"])
    return table["text"], table["positive"]
