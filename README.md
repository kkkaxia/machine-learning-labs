<a id="readme-top"></a>

<p align="right"><b>English</b> | <a href="README.pl.md">Polski</a></p>

<img src="docs/banner.png" alt="Banner with the title and a chart: accuracy on random numbers grows to 78% with a mistake and stays at 49% without it" width="100%">

[![CI](https://img.shields.io/github/actions/workflow/status/kkkaxia/machine-learning-labs/ci.yml?style=for-the-badge&label=tests&color=1e2648)](https://github.com/kkkaxia/machine-learning-labs/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11+-1e2648?style=for-the-badge)
[![License: MIT](https://img.shields.io/badge/license-MIT-b5470f?style=for-the-badge)](LICENSE)

# Machine learning labs

Five labs on small tables, with scikit-learn. Every model is scored next to the simplest possible guess, and every evaluation mistake is measured.
One of them makes a model look 78% accurate on random numbers, where the right answer is 50%.

[Labs](#labs) | [Evaluation mistakes](#what-an-evaluation-mistake-adds) | [Mistakes found](#mistakes-found-while-rewriting) | [Run it](#run-it) | [Structure](#structure)

## Labs

<table>
<tr>
<td width="50%"><a href="labs/02_preparation/README.md"><img src="docs/cards/02_preparation.png" alt="Two lines: accuracy on random numbers reaches 78% with the mistake, 49% without it" width="100%"></a><br><b><a href="labs/02_preparation/README.md">2. Preparing data</a></b><br>Gaps, scaling, choice of columns. Done before the split, the choice finds patterns in pure noise.</td>
<td width="50%"><a href="labs/03_features/README.md"><img src="docs/cards/03_features.png" alt="Edges of a photo, right half with negative differences cut off" width="100%"></a><br><b><a href="labs/03_features/README.md">3. Features</a></b><br>Sentences, pictures, time series. An 8-bit filter loses half of the edge pixels of a photo.</td>
</tr>
<tr>
<td><a href="labs/04_logistic/README.md"><img src="docs/cards/04_logistic.png" alt="Two bars: 97% right answers, 61% of the sick patients found" width="100%"></a><br><b><a href="labs/04_logistic/README.md">4. Logistic regression</a></b><br>97% accuracy, and 39% of the sick patients are missed. A lower threshold finds 89% of them, but only 30% of its reports are right.</td>
<td><a href="labs/05_classifiers/README.md"><img src="docs/splits.gif" alt="Animation of F1 on 100 test parts, one after another. The random forest is the best in 54 of them, k-NN in 19, SVM in 15, logistic regression in 11 and the decision tree in 1" width="100%"></a><br><b><a href="labs/05_classifiers/README.md">5. Comparing classifiers</a></b><br>In 100 single splits every one of five models was the best at least once.</td>
</tr>
<tr>
<td><a href="labs/06_prices/README.md"><img src="docs/cards/06_prices.png" alt="Predicted price against the real price of 201 cars, every make predicted without seeing it before" width="100%"></a><br><b><a href="labs/06_prices/README.md">6. Prices of cars</a></b><br>Linear regression errs by 1795 dollars on average, and by 4027 for makes it has never seen (chart). The median price errs by 5496.</td>
<td><a href="#what-an-evaluation-mistake-adds"><img src="docs/cards/07_mistakes.png" alt="Six pairs of scores with and without an evaluation mistake" width="100%"></a><br><b><a href="#what-an-evaluation-mistake-adds">All mistakes in one chart</a></b><br>From nothing to 33 points. Step by step in the <a href="notebooks/tour.ipynb">notebook</a>.</td>
</tr>
</table>

Lab 1 is not in this repository.

## What an evaluation mistake adds

The same model is scored twice, with a mistake in the evaluation and without it.

<img src="docs/mistakes.png" alt="Six pairs of scores: columns chosen before the split add 29 points on random numbers and nothing on 3772 patients, copied wines add 9 to 10 points" width="100%">

- **Choosing columns before the split** adds 29 points on 10 000 random columns. On 3772 patients with 22 columns it adds nothing that can be measured.
- **Copied rows on both sides of the split** add 10 points of F1 to k-NN and 9 to the random forest. For the other models the gain is within noise.
- **Makes known from training** let linear regression remove 67% of the baseline error. For new makes it removes 34%. This is a mistake only if the
  model is going to be used on new makes.
- **The best score of a parameter search** was 2 points too high here, which is within noise.

"Within noise" means that the difference is smaller than half the width of its 95% interval, with a correction for the overlapping training parts of
cross-validation.

## Mistakes found while rewriting

The first versions are notebooks. The later ones already used pipelines and cross-validation, so most of the mistakes are in labs 2 to 4.

| Lab | Mistake | Effect | Now |
|---|---|---|---|
| 2 | medians and the choice of columns before the split | none on real patients, 29 points on random columns | everything learned in a pipeline |
| 3 | result of another wine table in the text, row number among the columns | 55% written, 43% calculated | 46% on the right columns |
| 3 | 8-bit output of the Prewitt and Roberts filters | half of the edge pixels lost | signed differences |
| 3 | every stop word removed, "not" as well | 80.2% on sentiment, 83.4% with negations | negations are kept |
| 4 | two models compared by AUC on 50 rare cases, ranking opposite to the output | 0.8436 and 0.8493 are not a difference | 25 test parts and an interval |

## Run it

```bash
git clone https://github.com/kkkaxia/machine-learning-labs.git
cd machine-learning-labs
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python labs/02_preparation/run.py
```

Every lab has its own `run.py`, which writes `figure.png` and `results.json` next to itself. The data is in the repository, so nothing is downloaded.
The slowest lab is number 6, about a minute.

Tests: `pytest`. They run all labs again and compare the numbers with the saved ones. The notebook is checked with `pytest --nbmake notebooks`.

## Structure

```text
labs/            one folder per lab: page, script, figure, numbers
notebooks/       one notebook, the main result step by step
src/mllabs/
  data.py        open tables, checked by checksum
  synthetic.py   made-up data with a known answer
  evaluate.py    repeated cross-validation, comparison of two models
  prepare.py, features.py
  models.py      classifiers and price models with their settings
  thresholds.py  choice of the threshold, cost of mistakes
data/            seven files from UCI, sources and licences
tests/           small examples with answers calculated by hand
```

## Limitations

- The tables are small and old. The scores say how to evaluate a model, not how good one could be on current data.
- Most tables from class could not be published. They are replaced with open ones for the same task, so the numbers differ from the first notebooks.
- Only simple models are compared, and parameters were searched only for SVM and ridge.

## About

Coursework from Machine Learning at Lublin University of Technology, autumn 2026. The first notebooks are in the
[history](https://github.com/kkkaxia/machine-learning-labs/commits/main), the code was rewritten in December 2026.
Datasets and their licences are listed in [`data/README.md`](data/README.md).

Contact: [mail@kkkaxia.com](mailto:mail@kkkaxia.com), [LinkedIn](https://www.linkedin.com/in/kateryna-zinchuk-951a0134a)

<p align="right">(<a href="#readme-top">back to top</a>)</p>
