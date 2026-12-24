# Lab 6: prices of cars

Linear regression and a random forest, with the error in dollars next to the error of the median price.

![Mean error of five models in dollars, for a random split and for makes that the model has never seen](figure.png)

## What came out

201 cars from 1985, median price 10 295 dollars.

| Mean error, $ | random split | make never seen |
|---|---:|---:|
| median price | 5499 | 6132 |
| line, one column | 2848 | 3454 |
| linear, all columns | 1653 | 3408 |
| linear, log of price | 1438 | 2833 |
| random forest | 1519 | 2604 |

- In a random split almost every test car has a relative of the same make in the training part. When whole makes are held out, the error of the
  linear model doubles. It removes 44% of the median's error then, and 70% in the random split.
- For the other models the increase is within noise. There are only 22 makes, and the error depends strongly on which of them are held out.
- The first version suggested the logarithm of the price as an improvement. It lowers the error by 575 dollars for new makes. In the random split
  the gain of 215 dollars is within noise.
- The forest and the logarithmic model cannot be told apart in either split.

Which column of the table matters depends on the use. A dealer pricing makes from the training data can expect the first one.

## Check on a known answer

Prices built from known coefficients were given to the same regression. It found 90.0 dollars per horsepower (planted 90), 4.03 per pound
(planted 4) and 1959 for a diesel engine (planted 2000).

## Changes from the first version

The table of used cars is replaced with an open one. Two columns of the new table are left out: the insurance risk symbol, because according to its
description it is first assigned from the price, and past insurance losses, which are not known for a new model.

## Code

[`src/mllabs/models.py`](../../src/mllabs/models.py), run with `python labs/06_prices/run.py`.
