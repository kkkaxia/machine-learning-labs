# Lab 2: preparing data

Filling gaps, scaling, coding words as numbers and choosing columns. The question is what happens when these steps see the test rows.

![Accuracy on random numbers for 10 to 10 000 columns: up to 78% when columns are chosen before the split, about 50% inside the pipeline](figure.png)

## What came out

The labels in this experiment are random, so the right accuracy is 50%.

| Random columns, 100 rows | columns chosen before the split | chosen in the pipeline |
|---:|---:|---:|
| 10 | 55.2% | 48.7% |
| 100 | 66.3% | 49.5% |
| 1000 | 72.9% | 49.3% |
| 10 000 | **77.9%** | 49.1% |

- With 20 columns kept instead of 5, the false accuracy reaches 89.9%.
- The first version of this lab filled gaps with medians and chose the five best columns before splitting the data. On 3772 patients with 22 columns
  the same order of steps changes nothing: AUC is 0.947 either way, within noise.
- One patient in the table is 455 years old. After min-max scaling this value squeezes all other ages into the range from 0 to 0.20. The median age
  stays at 54 with the error and without it.
- Filling 769 gaps in T3 with the median narrows the quartiles, and the number of outliers grows from 189 to 456. The new outliers are ordinary
  values. The first version noticed the same effect in the water quality table.

"Within noise" has the same meaning on all pages: the difference is smaller than half the width of its 95% interval. The interval includes the
correction of Nadeau and Bengio, needed because the training parts of cross-validation overlap.

## Changes from the first version

The stroke table is replaced with an open table of thyroid tests, where the diagnosis "sick" is similarly rare (6.1% of patients).

## Code

[`src/mllabs/prepare.py`](../../src/mllabs/prepare.py) and [`src/mllabs/evaluate.py`](../../src/mllabs/evaluate.py), run with
`python labs/02_preparation/run.py`. The same experiment step by step: [`notebooks/tour.ipynb`](../../notebooks/tour.ipynb).
