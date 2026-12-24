# Lab 4: logistic regression

Predicting rare cases, where accuracy says little, and choosing the threshold above which a case is reported.

![Accuracy and share of rare cases found on three tables, and precision-recall curves with a dot at the threshold 0.5](figure.png)

## What came out

Threshold 0.5, 5-fold cross-validation repeated five times.

| Table | Rare cases | Always "no" | Accuracy | Rare cases found | AUC |
|---|---:|---:|---:|---:|---:|
| thyroid tests, sick | 6.1% | 93.9% | 96.7% | 60.5% | 0.950 |
| phone company, left | 15.7% | 84.4% | 89.7% | 46.2% | 0.933 |
| tumours, malignant | 37.3% | 62.7% | 97.5% | 95.2% | 0.994 |

- `class_weight="balanced"` finds 87.3% of the sick patients, and AUC stays the same on all three tables, within noise. The weights act like a lower
  threshold.
- The threshold can be chosen directly. To find 90% of the sick patients it has to be 0.041, chosen on the training part. On new patients it finds
  89.5%. The price is that 19.2% of all patients are reported and 29.3% of the reports are right.
- For the phone company the same goal gives an accuracy of 82.3%. This is less than always answering "no", and still more useful.
- When both mistakes have a price, the best threshold follows from a formula. On made-up cases where a missed one costs 9 and a false alarm 1, the
  formula gives 0.1 and the search finds 0.1. The cost per case is 0.44, against 0.76 at the threshold 0.5.

## Two results of the first version

- Two models of stroke risk had AUC 0.8436 and 0.8493 on one test part with 50 rare cases. The text called
  them very close, but gave the first a slightly better AUC and the second a better accuracy and F1. The output showed the opposite, and the
  differences are too small for such a test part anyway. The same question asked on thyroid tests, whether age groups help a model that already
  knows the age, gives a difference within noise.
- For water quality AUC was 0.5475. A model that guesses at random has a standard deviation of 0.023 on a test part of this size, so the result is
  about two deviations above a guess. The first version also called it close to random and blamed nonlinear dependences, but did not test a nonlinear
  model. No open replacement was found for this table, so the experiment is not repeated.

## Code

[`src/mllabs/thresholds.py`](../../src/mllabs/thresholds.py), run with `python labs/04_logistic/run.py`.
